import ctypes
import gc
import os

os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")

from pathlib import Path
import re
import subprocess
import time
import cv2
import numpy as np
import onnxruntime as ort
import psutil
import sentencepiece as spm

ARTIFACTS_DIR = Path("artifacts")


def get_ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def trim_memory() -> None:
    """Collects Python garbage and forces glibc on Linux to return free heap pages to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def has_audio_stream(video_path: str) -> bool:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path,
        ],
        capture_output=True, text=True,
    )
    return bool(proc.stdout.strip())


def focused_center_crop(bgr_frame: np.ndarray, scale: float = 0.70, size: int = 224) -> np.ndarray:
    """Crops the central region at native aspect ratio so foreground subjects fill more pixels."""
    h, w = bgr_frame.shape[:2]
    crop_h = max(1, int(round(h * scale)))
    crop_w = max(1, int(round(w * scale)))
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return cv2.resize(bgr_frame[y0 : y0 + crop_h, x0 : x0 + crop_w], (size, size), interpolation=cv2.INTER_LINEAR)


def frame_histogram(bgr_frame: np.ndarray) -> np.ndarray:
    """Computes a tiny normalized HSV histogram for camera-cut boundary detection."""
    small = cv2.resize(bgr_frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def safe_hist_corr(h1: np.ndarray, h2: np.ndarray) -> float:
    """Safe histogram correlation immune to solid-black/fade zero-variance frames."""
    if np.std(h1) < 1e-6 and np.std(h2) < 1e-6:
        return 1.0
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return float(np.nan_to_num(corr, nan=1.0))


class LowRamSigLIPClipper:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(artifacts_dir / "spiece.model"))

        params = np.load(artifacts_dir / "siglip_head_params.npz")
        self.logit_scale = float(params["logit_scale"])
        self.logit_bias = float(params["logit_bias"])

        self.sess_opts = ort.SessionOptions()
        self.sess_opts.intra_op_num_threads = 1
        self.sess_opts.enable_cpu_mem_arena = False
        self.sess_opts.enable_mem_pattern = False

        self.txt_model_path = str(artifacts_dir / "siglip_text_int8.onnx")
        self.vis_sess = ort.InferenceSession(
            str(artifacts_dir / "siglip_vision_int8.onnx"),
            sess_options=self.sess_opts,
            providers=["CPUExecutionProvider"],
        )
        trim_memory()

    def _encode_prompt(self, txt_sess: ort.InferenceSession, prompt: str) -> np.ndarray:
        ids = self.sp.encode(prompt, out_type=int)[:63] + [1]
        padded = ids + [1] * (64 - len(ids))
        emb = txt_sess.run(None, {"input_ids": np.array([padded], dtype=np.int64)})[0]
        return emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-12)

    def encode_query(self, query: str) -> np.ndarray:
        """Loads text encoder temporarily, computes query vector, and frees ~130 MB RSS immediately."""
        clean = re.sub(r"\s+", " ", query.strip().lower()).rstrip(".")
        if clean.startswith("this is"):
            prompts = [f"{clean}."]
        else:
            prompts = [
                f"this is a photo of {clean}.",
                f"{clean}.",
            ]

        txt_sess = ort.InferenceSession(
            self.txt_model_path,
            sess_options=self.sess_opts,
            providers=["CPUExecutionProvider"],
        )
        try:
            embs = [self._encode_prompt(txt_sess, p) for p in prompts]
        finally:
            del txt_sess
            trim_memory()

        avg = np.mean(embs, axis=0)
        return avg / np.maximum(np.linalg.norm(avg, axis=-1, keepdims=True), 1e-12)

    def _to_tensor(self, bgr_224: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_224, cv2.COLOR_BGR2RGB)
        norm = (rgb.astype(np.float32) / 127.5) - 1.0
        return np.expand_dims(np.transpose(norm, (2, 0, 1)), axis=0)

    def _run_view_logit(self, bgr_224: np.ndarray, pos_emb: np.ndarray) -> float:
        vis_emb = self.vis_sess.run(None, {"pixel_values": self._to_tensor(bgr_224)})[0]
        vis_emb = vis_emb / np.maximum(np.linalg.norm(vis_emb, axis=-1, keepdims=True), 1e-12)
        return float((vis_emb @ pos_emb.T).squeeze()) * self.logit_scale + self.logit_bias

    def score_frame_logit(self, bgr_frame: np.ndarray, pos_emb: np.ndarray) -> float:
        """Scores full frame and runs 70% center crop only on strong candidate frames (logit > -7.2)."""
        full_view = cv2.resize(bgr_frame, (224, 224), interpolation=cv2.INTER_LINEAR)
        best_logit = self._run_view_logit(full_view, pos_emb)

        if best_logit > -7.2:
            center_view = focused_center_crop(bgr_frame, scale=0.70, size=224)
            center_logit = self._run_view_logit(center_view, pos_emb)
            if center_logit > best_logit:
                best_logit = center_logit

        return best_logit

    def _extract_clip_ffmpeg(
        self, video_path: str, clip_file: Path, s_sec: float, clip_dur: float, video_has_audio: bool
    ) -> bool:
        """Uses zero-encode stream copy (<15 MB RAM) first; falls back to 1-thread x264 if needed."""
        copy_cmd = [
            "ffmpeg", "-y", "-ss", f"{s_sec:.3f}", "-i", video_path,
            "-t", f"{clip_dur:.3f}", "-c", "copy",
            "-avoid_negative_ts", "make_zero", "-movflags", "+faststart",
            str(clip_file),
        ]
        proc = subprocess.run(copy_cmd, capture_output=True, text=True)
        if proc.returncode == 0 and clip_file.exists() and clip_file.stat().st_size > 0:
            return True

        encode_cmd = [
            "ffmpeg", "-y", "-ss", f"{s_sec:.3f}", "-i", video_path,
            "-t", f"{clip_dur:.3f}", "-c:v", "libx264", "-preset", "ultrafast",
            "-threads", "1", "-rc-lookahead", "0", "-refs", "1",
            "-crf", "24", "-pix_fmt", "yuv420p",
        ]
        if video_has_audio:
            encode_cmd.extend(["-c:a", "aac", "-b:a", "96k"])
        else:
            encode_cmd.append("-an")
        encode_cmd.extend(["-movflags", "+faststart", str(clip_file)])

        proc = subprocess.run(encode_cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not clip_file.exists() or clip_file.stat().st_size == 0:
            print(f"FFmpeg error:\n{proc.stderr}", flush=True)
            return False
        return True

    def snip_video(
        self,
        video_path: str,
        query: str,
        output_dir: str = "snipped_output",
        threshold: float = 0.55,
        adaptive_filtering: bool = False,
        top_k: int | None = 5,
        step_sec: float = 0.5,
        min_clip_sec: float = 0.5,
        cut_corr_threshold: float = 0.50,
    ) -> list[dict]:
        t0 = time.perf_counter()
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        pos_emb = self.encode_query(query)

        cap = cv2.VideoCapture(video_path)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if 0.0 < raw_fps <= 240.0 else 30.0
        est_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        est_duration = (est_frames / fps) if est_frames > 0 else 0.0

        effective_step = 1.0 if est_duration > 25.0 else step_sec
        stride = max(1, int(round(fps * effective_step)))

        print(f"Starting video scan (sampling every {effective_step:.2f}s)...", flush=True)
        scored: list[tuple[float, float]] = []
        hists: list[np.ndarray] = []
        frame_idx = 0
        last_sec = 0.0

        while True:
            if frame_idx % stride == 0:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                sec = round(frame_idx / fps, 2)
                last_sec = sec
                logit = self.score_frame_logit(frame, pos_emb)
                scored.append((sec, logit))
                hists.append(frame_histogram(frame))
                print(f"Scored t={sec:5.2f}s | logit={logit:+.2f}", flush=True)
            else:
                if not cap.grab():
                    break
                last_sec = round(frame_idx / fps, 2)
            frame_idx += 1

        cap.release()
        trim_memory()

        duration = max(last_sec + (1.0 / fps), effective_step)
        print(
            f"Scanned {len(scored)} frames over {duration:.1f}s. "
            f"[Peak RAM] {get_ram_mb():.1f} MB",
            flush=True,
        )

        if not scored:
            return []

        logits = np.array([x[1] for x in scored], dtype=np.float32)
        max_logit = float(np.max(logits))
        logit_floor = -8.5
        min_peak_logit = -6.5

        print(f"Peak logit: {max_logit:+.2f} (min required: {min_peak_logit:+.2f})", flush=True)
        if max_logit < min_peak_logit:
            return []

        same_shot = [False] * len(scored)
        for i in range(1, len(scored)):
            same_shot[i] = safe_hist_corr(hists[i - 1], hists[i]) >= cut_corr_threshold

        denom = max(max_logit - logit_floor, 1e-6)
        norm_scores = [float(np.clip((logit - logit_floor) / denom, 0.0, 1.0)) for _, logit in scored]

        presence_floor = min(0.15, threshold * 0.5)
        active = [s >= threshold for s in norm_scores]

        for i in range(1, len(active)):
            if same_shot[i] and active[i - 1] and norm_scores[i] >= presence_floor:
                active[i] = True
        for i in range(len(active) - 2, -1, -1):
            if same_shot[i + 1] and active[i + 1] and norm_scores[i] >= presence_floor:
                active[i] = True

        for (sec, logit), norm, is_active in zip(scored, norm_scores, active):
            if is_active:
                print(f"Matched t={sec:5.2f}s | score={norm:.3f} | logit={logit:+.2f}", flush=True)

        matches: list[tuple[float, float, float]] = []
        i = 0
        while i < len(scored):
            if active[i]:
                j = i
                while j + 1 < len(scored) and active[j + 1] and same_shot[j + 1]:
                    j += 1
                s_sec = max(0.0, round(scored[i][0] - 0.5 * effective_step, 2))
                e_sec = min(round(duration, 2), round(scored[j][0] + 0.5 * effective_step, 2))
                if round(e_sec - s_sec, 2) >= min_clip_sec:
                    peak_score = float(np.max(norm_scores[i : j + 1]))
                    matches.append((s_sec, e_sec, peak_score))
                i = j + 1
            else:
                i += 1

        del hists, scored, norm_scores
        trim_memory()

        if top_k is not None and top_k > 0 and len(matches) > top_k:
            matches = sorted(matches, key=lambda x: x[2], reverse=True)[:top_k]
            matches = sorted(matches, key=lambda x: x[0])

        video_has_audio = has_audio_stream(video_path)
        results = []
        for idx, (s_sec, e_sec, score) in enumerate(matches, start=1):
            clip_dur = round(e_sec - s_sec, 3)
            if clip_dur <= 0.1:
                continue
            clip_file = out_path / f"clip_{idx:02d}_{s_sec:.1f}s-{e_sec:.1f}s.mp4"
            if not self._extract_clip_ffmpeg(video_path, clip_file, s_sec, clip_dur, video_has_audio):
                continue

            results.append({
                "file": str(clip_file),
                "start_sec": s_sec,
                "end_sec": e_sec,
                "score": round(score, 3),
            })

        print(f"Done in {time.perf_counter() - t0:.2f}s! Extracted {len(results)} clip(s).", flush=True)
        return results