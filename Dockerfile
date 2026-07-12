# Build context is this directory (atcr-system/).
# From repo root:
#   az acr build --registry <acr> --image atcr-api:latest -f Dockerfile ./atcr-system

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_DEVICE=0 \
    YOLO_MODEL_PATH=./models/yolo_coach.pt \
    UPLOAD_DIR=./uploads \
    OUTPUT_DIR=./outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

WORKDIR /app

COPY requirements-l1.txt /app/requirements-l1.txt

RUN pip3 install --upgrade pip \
    && pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121 \
    && pip3 install -r requirements-l1.txt

COPY app /app/app
COPY cfg /app/cfg

RUN mkdir -p /app/models /app/uploads /app/outputs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
