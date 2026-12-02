FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# Install FFmpeg (includes ffprobe) and minimal OpenCV runtime shared libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install runtime dependencies first for Docker layer caching
COPY requirements.runtime.txt .
RUN pip install --no-cache-dir -r requirements.runtime.txt

# Copy FastAPI app and quantized ONNX artifacts
COPY app ./app
COPY artifacts ./artifacts

EXPOSE 8000

# Single Uvicorn worker keeps ONNX sessions loaded once (~250-340 MB RSS, safely under 512 MB)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]