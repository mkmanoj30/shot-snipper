# Visual Video Snipper

A local web app that finds video moments matching a natural-language visual
description. It uses INT8-quantized SigLIP ONNX models for frame scoring,
OpenCV for video sampling and shot-boundary checks, and FFmpeg to export clips.
Inference runs on CPU.

## Requirements

- Python 3.11
- FFmpeg and `ffprobe` available on `PATH`
- The runtime model/tokenizer files in `artifacts/`

The application runtime dependencies are listed in
[`requirements.runtime.txt`](requirements.runtime.txt). PyTorch and Transformers
are only needed to regenerate model artifacts with
[`scripts/01_export_and_quantize.py`](scripts/01_export_and_quantize.py).

## Run locally

Install the runtime dependencies:

```powershell
python -m pip install -r requirements.runtime.txt
```

Start the app from the project root:

```powershell
python -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info
```

Open <http://127.0.0.1:8000>. The API health check is at
<http://127.0.0.1:8000/health>.

The console prints upload and processing status, then a line for every sampled
frame as it is scored. Video sampling defaults to one frame every 0.5 seconds.

## Run with Docker

Build and run from the project root:

```powershell
docker build -t visual-video-snipper .
docker run --rm -p 8000:8000 visual-video-snipper
```

The image installs FFmpeg, installs the runtime dependencies, and copies the
app and runtime artifacts. `.dockerignore` excludes the large FP32 ONNX
intermediate data files. The container runs a single Uvicorn worker so model
sessions are loaded once; set `PORT` to override the default port 8000.

## Use the app

1. Select a video (maximum upload size: 100 MB).
2. Enter a description of the scene to find.
3. Optionally adjust the score threshold and maximum number of clips.
4. Submit the form to download `matched_clips.zip`.

The `POST /api/snip` endpoint accepts multipart fields:

| Field | Default | Description |
| --- | --- | --- |
| `video` | required | Video file |
| `query` | required | Natural-language scene description |
| `threshold` | `0.55` | Normalized matching-score threshold |
| `top_k` | `5` | Maximum number of returned clips; non-positive values disable the limit |

The threshold is a normalized, video-relative SigLIP score, not a cosine
similarity or probability. A request returns a ZIP of H.264 clips, preserving
audio when the source has an audio stream. It returns HTTP 404 when no scenes
match.

## Memory and deployment

The app loads the ONNX models once at startup and serializes inference requests
to limit concurrent memory use. The health endpoint reports process RSS and
whether the model is loaded. The Docker image is configured for one worker and
the app has been measured below a 512 MB process RAM limit locally; actual
memory depends on the runtime environment and uploaded video.

For a Docker-based hosting service, use the repository root as the build
context. The container listens on `0.0.0.0` and uses the hosting platform's
`PORT` environment variable when provided. Configure `/health` as the health
check path if the platform supports it.

## Model artifacts and Git LFS

The runtime needs these files under `artifacts/`:

- `siglip_vision_int8.onnx`
- `siglip_text_int8.onnx`
- `siglip_head_params.npz`
- `spiece.model`

The ONNX files are configured for Git LFS in `.gitattributes`. Install Git LFS
before adding the model files so Git stores their contents in LFS rather than
trying to commit large binaries directly. The FP32 export intermediates are
ignored because they are not required by the runtime.
