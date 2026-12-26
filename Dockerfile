# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.12
# Opt-in only: nvdiffrast uses the NVIDIA Source Code License (Non-Commercial).
# Pass --build-arg INSTALL_NVDIFFRAST=1 only for non-commercial mesh video rendering.
ARG INSTALL_NVDIFFRAST=0
ARG SAPIENS2_COMMIT=7e5bae88456ac418ff0e58e74106c9fe192055d4
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0+PTX"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MHR_MOCAP_CACHE_DIR=/cache \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    SAM_3D_BODY_ROOT=/opt/sam-3d-body \
    PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

# System dependencies: ffmpeg, OpenCV/OpenGL/EGL libs, build tools, and uv
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        libegl1 \
        libgl1 \
        libgles2 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        ninja-build \
        build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

# Create isolated Python 3.12 virtual environment with CUDA 12.8 PyTorch
RUN uv venv --python ${PYTHON_VERSION} /opt/venv \
    && uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.8.0 torchvision==0.23.0

# Install upstream Sapiens2 pose models and clone SAM 3D Body inference code
RUN uv pip install --python /opt/venv/bin/python \
        "git+https://github.com/facebookresearch/sapiens2.git@${SAPIENS2_COMMIT}" \
    && git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /opt/sam-3d-body

# Optional GPU mesh renderer (nvdiffrast)
RUN if [ "${INSTALL_NVDIFFRAST}" = "1" ]; then \
        uv pip install --python /opt/venv/bin/python --no-build-isolation \
            "git+https://github.com/NVlabs/nvdiffrast.git"; \
    fi

WORKDIR /app
COPY pyproject.toml LICENSE THIRD_PARTY_LICENSES.md README.md ./
COPY src ./src
COPY tools ./tools

RUN uv pip install --python /opt/venv/bin/python --no-deps -e . \
    && uv pip install --python /opt/venv/bin/python ".[server,render]"

# Non-root runtime user with writable /cache and /data volumes
RUN useradd -m -u 1000 mocap \
    && mkdir -p /cache /data/jobs \
    && chown -R mocap:mocap /cache /data /app

USER mocap
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["mhr-mocap"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080", "--work-dir", "/data/jobs"]
