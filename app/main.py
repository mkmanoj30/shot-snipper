import asyncio
from contextlib import asynccontextmanager
import gc
from pathlib import Path
import shutil
import tempfile
import uuid
import zipfile
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from app.snipper import LowRamSigLIPClipper, get_ram_mb

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"
TEMP_ROOT = Path(tempfile.gettempdir()) / "visual_video_snipper_jobs"

MAX_UPLOAD_MB = 100
clipper: LowRamSigLIPClipper | None = None
inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global clipper
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    clipper = LowRamSigLIPClipper(artifacts_dir=ARTIFACTS_DIR)
    gc.collect()
    print(f"Loaded ONNX SigLIP clipper. Startup RSS: {get_ram_mb():.1f} MB", flush=True)
    yield
    clipper = None
    shutil.rmtree(TEMP_ROOT, ignore_errors=True)


app = FastAPI(title="Shot Snipper", lifespan=lifespan)


def cleanup_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
    gc.collect()


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": clipper is not None,
        "rss_mb": round(get_ram_mb(), 1),
        "ram_limit_mb": 512,
    }


@app.post("/api/snip")
async def snip_endpoint(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    query: str = Form(...),
    threshold: float = Form(0.55),
    top_k: int = Form(5),
):
    if clipper is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    clean_query = query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Scene description cannot be empty.")

    job_id = uuid.uuid4().hex
    work_dir = TEMP_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[{job_id[:8]}] Starting request for {video.filename or 'uploaded video'} "
        f"(query: {clean_query!r})",
        flush=True,
    )

    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    input_path = work_dir / f"input{suffix}"

    bytes_written = 0
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    try:
        with input_path.open("wb") as f:
            while chunk := await video.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > max_bytes:
                    cleanup_dir(work_dir)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds {MAX_UPLOAD_MB} MB limit for 512 MB server.",
                    )
                f.write(chunk)
        print(
            f"[{job_id[:8]}] Upload received ({bytes_written / (1024 * 1024):.1f} MB).",
            flush=True,
        )
    except HTTPException:
        raise
    except Exception as exc:
        cleanup_dir(work_dir)
        print(f"[{job_id[:8]}] Upload failed: {exc}", flush=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")

    try:
        out_dir = work_dir / "clips"
        async with inference_lock:
            clips = await asyncio.to_thread(
                clipper.snip_video,
                video_path=str(input_path),
                query=clean_query,
                output_dir=str(out_dir),
                threshold=threshold,
                adaptive_filtering=False,
                top_k=top_k if top_k > 0 else None,
            )
            gc.collect()

        if not clips:
            cleanup_dir(work_dir)
            print(f"[{job_id[:8]}] No matching clips found.", flush=True)
            raise HTTPException(
                status_code=404,
                detail="No scenes matched your description. Try lowering the threshold.",
            )

        zip_path = work_dir / "matched_clips.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for item in clips:
                clip_file = Path(item["file"])
                zf.write(clip_file, arcname=clip_file.name)

        input_path.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)

        background_tasks.add_task(cleanup_dir, work_dir)
        print(f"[{job_id[:8]}] Finished: {len(clips)} clip(s) ready.", flush=True)
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="matched_clips.zip",
            headers={
                "X-Clips-Count": str(len(clips)),
                "X-Peak-RSS-MB": str(round(get_ram_mb(), 1)),
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        cleanup_dir(work_dir)
        print(f"[{job_id[:8]}] Processing failed: {exc}", flush=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}")