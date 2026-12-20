# syntax=docker/dockerfile:1
# Multi-target Dockerfile for Open-Vocabulary Grounding & 3D VLA Waypoint Bridge
#
# Build lightweight CPU image (CI, unit tests, mock smoke ablation, MLflow UI):
#   docker build --target cpu -t ovg:cpu .
#
# Build CUDA GPU image (Grounding DINO + SAM 2.1 + Depth Anything V2 + MuJoCo EGL):
#   docker build --target gpu -t ovg:gpu .

ARG GPU_BASE_IMAGE=pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime

# ---------------------------------------------------------------------------
# Target 1: CPU / CI / MLflow Server
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./

# Install CPU-only PyTorch wheel first so the CPU image stays small and fast in CI
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt \
    && pip install "mlflow>=2.16" "wandb>=0.18"

COPY src ./src
COPY scripts ./scripts
COPY app ./app
COPY tests ./tests

RUN pip install --no-deps -e .

CMD ["python", "scripts/run_benchmark.py", "--backend", "mock", "--ablation-compare", "--tracker", "mlflow", "--output-dir", "outputs/docker_smoke"]

# ---------------------------------------------------------------------------
# Target 2: CUDA GPU (Grounding DINO + SAM 2.1 + Depth Anything V2 + MuJoCo)
# ---------------------------------------------------------------------------
FROM ${GPU_BASE_IMAGE} AS gpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MUJOCO_GL=egl \
    HF_HOME=/cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md requirements-colab.txt ./

# Keep the CUDA-matched torch/torchvision baked into the base image; install VLM, MuJoCo & tracking deps
RUN pip install --upgrade pip \
    && pip install \
        "numpy>=1.26" \
        "pillow>=10.0" \
        "scipy>=1.11" \
        "matplotlib>=3.8" \
        "opencv-python-headless>=4.8" \
        "transformers>=4.51" \
        "accelerate>=0.34" \
        "timm>=1.0" \
        "datasets>=2.20" \
        "gradio>=5.0" \
        "mujoco>=3.2" \
        "mlflow>=2.16" \
        "wandb>=0.18"

COPY src ./src
COPY scripts ./scripts
COPY app ./app
COPY tests ./tests

RUN pip install --no-deps -e .

VOLUME ["/cache/huggingface", "/app/outputs"]

CMD ["python", "scripts/run_benchmark.py", "--help"]
