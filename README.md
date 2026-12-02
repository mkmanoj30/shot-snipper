# shot-snipper

Zero-shot semantic video clipper powered by **INT8-quantized SigLIP (ONNX Runtime)**, **FastAPI**, **OpenCV**, and **FFmpeg**—engineered to extract natural-language scene matches strictly within a **512 MB RAM** container limit.

---

## Key Engineering Highlights

* **Sub-350 MB Peak RSS Footprint:** Eliminates PyTorch, Hugging Face `transformers`, and heavy scene-detection libraries in favor of INT8 ONNX models (`CPUExecutionProvider`), a standalone SentencePiece tokenizer, and sequential frame streaming (`246–340 MB` verified peak RSS).
* **Domain-Agnostic Two-Stage Scoring:** Evaluates full `224x224` frames first using SigLIP's calibrated logit head (`sim * logit_scale + logit_bias`) and triggers a `70%` aspect-preserving center crop only when a frame clears the `-8.5` noise floor—cutting scan time roughly in half.
* **HSV Cut-Bounded Intra-Shot Expansion:** Seeds matches above `threshold` (default `0.55`) in normalized logit space and expands outward down to a `0.15` presence floor **strictly within the same camera shot** (`HSV histogram correlation >= 0.50`), preserving full entry and exit motion without bleeding across hard camera cuts.
* **Concurrency & Disk-Safe API:** Serializes ONNX inference behind an `asyncio.Lock()`, enforces a `100 MB` upload cap, bundles matched MP4s into `matched_clips.zip`, and purges temporary job directories immediately after response delivery.

---

## Memory & Artifact Profile

| Component | Artifact / Config | Footprint / Limit |
| :--- | :--- | :--- |
| Vision Encoder | `artifacts/siglip_vision_int8.onnx` | ~90 MB (disk, Git LFS) |
| Text Encoder | `artifacts/siglip_text_int8.onnx` | ~106 MB (disk, Git LFS) |
| Tokenizer & Head | `spiece.model` + `siglip_head_params.npz` | < 1 MB (disk) |
| ONNX Session Arena | `enable_cpu_mem_arena=False`, `threads=2` | Prevents arena pre-allocation |
| Uvicorn & Math Libs | `--workers 1`, `OMP_NUM_THREADS=2` | **246–340 MB peak RSS** (< 512 MB cap) |

---

## Project Structure

```text
shot-snipper/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI routes (/, /health, /api/snip), inference lock & ZIP cleanup
│   ├── snipper.py               # LowRamSigLIPClipper: INT8 ONNX scoring, HSV cut-bounded expansion & FFmpeg slicing
│   └── static/
│       └── index.html           # Single-page UI with live server RSS RAM monitor & ZIP download
├── artifacts/
│   ├── siglip_vision_int8.onnx  # Quantized SigLIP vision backbone (tracked via Git LFS)
│   ├── siglip_text_int8.onnx    # Quantized SigLIP text backbone (tracked via Git LFS)
│   ├── siglip_head_params.npz   # Calibrated logit_scale and logit_bias
│   └── spiece.model             # SentencePiece vocabulary model
├── Dockerfile                   # python:3.11-slim + ffmpeg + single-worker Uvicorn runtime
├── .gitattributes               # Git LFS tracking rules for artifacts/*.onnx
├── .dockerignore
├── .gitignore
├── LICENSE                      # MIT License
├── requirements.runtime.txt
└── README.md
```

---

## How Detection Works

1. **Sequential Sampling (`0.5s` stride):** Advances through the input video with `cap.grab()` and decodes frames only at `0.5s` intervals (`cap.read()`), keeping a single frame buffer in memory.
2. **Calibrated Logit Scoring:** Computes cosine similarity between normalized frame and query prompt embeddings, then applies SigLIP's `logit_scale` and `logit_bias`. Candidate frames (`logit > -8.5`) are re-scored on a `70%` center crop to capture smaller foreground subjects.
3. **Logit-Space Normalization:** Scales frame logits between the `-8.5` noise ceiling and the video's peak logit (requiring a minimum peak of `-6.5` so non-matching videos return zero false positives).
4. **Shot-Isolated Boundary Expansion:** Frames clearing `threshold` (`0.55`) expand forward and backward to neighboring frames scoring `>= 0.15` until hitting a camera cut (`HSV correlation < 0.50`, with zero-variance guards for solid-black fades).
5. **FFmpeg Slicing:** Merges contiguous active windows (`>= 0.5s`), selects the top `k` clips by peak score, and encodes H.264 (`libx264 -preset ultrafast -crf 23`, `-movflags +faststart`) with AAC audio when an audio stream is present.

---

## Local Setup

### Prerequisites
* Python 3.11+
* `ffmpeg` and `ffprobe` available on system `PATH`
* Git LFS (for pulling `artifacts/*.onnx`)

### Run Locally

```bash
git lfs install
git clone [https://github.com/](https://github.com/)<your-username>/shot-snipper.git
cd shot-snipper

pip install -r requirements.runtime.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000` in your browser.

---

## Docker & Render Deployment (512 MB RAM)

### Build & Run with Docker

```bash
docker build -t shot-snipper .
docker run -p 8000:8000 --memory="512m" shot-snipper
```

### Deploy on Render (Free Web Service)
1. Push this repository to GitHub with `artifacts/*.onnx` tracked via **Git LFS**.
2. In Render, create a **New Web Service** connected to the `shot-snipper` repository.
3. Select **Docker** as the runtime and choose the **Free (512 MB RAM)** instance type.
4. Set the health check path to `/health` and deploy.

---

## API Reference

### `GET /health`
Returns model readiness and live process RSS memory usage:
```json
{
  "status": "ok",
  "model_loaded": true,
  "rss_mb": 268.4,
  "ram_limit_mb": 512
}
```

### `POST /api/snip`
Extracts matching scenes and returns `matched_clips.zip` (with `X-Clips-Count` response header).

| Form Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `video` | `File` | Required | Input video file (max `100 MB`) |
| `query` | `string` | Required | Natural-language visual description (e.g., `"a basketball player"`, `"aerial view of ocean waves"`) |
| `threshold` | `float` | `0.55` | Normalized logit sensitivity (`0.10` – `0.95`; higher = stricter) |
| `top_k` | `int` | `5` | Maximum number of top-scoring clips to return (`0` = unlimited) |

```bash
curl -X POST [http://127.0.0.1:8000/api/snip](http://127.0.0.1:8000/api/snip) \
  -F "video=@sample.mp4" \
  -F "query=a runner on a track" \
  -F "threshold=0.55" \
  -F "top_k=5" \
  --output matched_clips.zip
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
