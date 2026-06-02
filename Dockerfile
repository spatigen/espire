ARG CUDA_VERSION="12.8.1"
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu22.04

ARG TORCH_CUDA_ARCH_LIST="8.6;8.9"
ARG PYTORCH_CUDA_INDEX_URL="https://download.pytorch.org/whl/cu128"
ARG CUROBO_REF="ebb71702f3f70e767f40fd8e050674af0288abe8"
ARG CUROBO_WARP_SPEC="warp-lang==1.12.0"
ARG USER
ARG UID=1000
ARG GID=1000

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=0 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    locales \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8

ENV HOME="/home/${USER}" \
    PROJECT_ROOT="/home/${USER}/espire" \
    PATH="/home/${USER}/.local/bin:${PATH}" \
    PROJECT_VENV="/home/${USER}/.venv" \
    CUROBO_VENV="/home/${USER}/.venv-curobo"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    build-essential \
    ca-certificates \
    curl \
    git \
    ninja-build \
    pkg-config \
    sudo \
    libasound2 \
    libegl1 \
    libfontconfig1 \
    libgl1 \
    libglib2.0-0 \
    libglu1-mesa \
    libgtk-3-0 \
    libnss3 \
    libsm6 \
    libvulkan1 \
    vulkan-tools \
    libx11-xcb1 \
    libxcomposite1 \
    libxcursor1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxi6 \
    libxinerama1 \
    libxkbcommon0 \
    libxrandr2 \
    libxrender1 \
    libxt6 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r -g "$GID" "$USER" \
    && useradd -o -r -l -u "$UID" -g "$GID" --create-home --shell /bin/bash "$USER"

RUN usermod -aG sudo "$USER"

RUN printf '%s ALL=(ALL) NOPASSWD:ALL\n' "$USER" > "/etc/sudoers.d/$USER" \
    && chmod 0440 "/etc/sudoers.d/$USER"

USER ${USER}

RUN mkdir -p \
      "$PROJECT_ROOT" \
      "$PROJECT_ROOT/build" \
      "$HOME/.local/bin" \
      "$HOME/.nv/ComputeCache" \
      "$HOME/.nvidia-omniverse/logs" \
      "$HOME/.local/share/ov/data" \
      "$HOME/Documents"

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh

WORKDIR ${PROJECT_ROOT}/build

COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/home/${USER}/.cache/uv,uid=${UID},gid=${GID} \
    uv venv --python 3.10 "$PROJECT_VENV" \
    && uv pip install --python "$PROJECT_VENV/bin/python" \
         --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
         --only-binary=:all: \
         "numpy==1.26.4" \
         "scipy==1.15.3" \
         "numba==0.62.1" \
         "torch==2.7.1+cu128" \
    && VIRTUAL_ENV="$PROJECT_VENV" PATH="$PROJECT_VENV/bin:$PATH" \
       uv sync --active --locked --no-build-package torch --no-build-package isaacsim --no-install-project

RUN --mount=type=cache,target=/home/${USER}/.cache/uv,uid=${UID},gid=${GID} \
    uv venv --python 3.10 "$CUROBO_VENV" \
    && uv pip install --python "$CUROBO_VENV/bin/python" --upgrade pip setuptools wheel

RUN --mount=type=cache,target=/home/${USER}/.cache/uv,uid=${UID},gid=${GID} \
    uv pip install --python "$CUROBO_VENV/bin/python" \
         --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
         --only-binary=:all: \
         "numpy==1.26.4" \
         "scipy==1.15.3" \
         "torch==2.7.1+cu128" \
         "$CUROBO_WARP_SPEC"

RUN --mount=type=cache,target=/home/${USER}/.cache/uv,uid=${UID},gid=${GID} \
    env TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" PIP_EXTRA_INDEX_URL="$PYTORCH_CUDA_INDEX_URL" \
      uv pip install --python "$CUROBO_VENV/bin/python" --no-build-isolation \
        "https://github.com/NVlabs/curobo/archive/${CUROBO_REF}.tar.gz"

RUN --mount=type=cache,target=/home/${USER}/.cache/uv,uid=${UID},gid=${GID} \
    uv pip install --python "$CUROBO_VENV/bin/python" \
         --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
         --only-binary=:all: \
         "numpy==1.26.4" \
         "scipy==1.15.3" \
         "$CUROBO_WARP_SPEC" \
    && uv pip install --python "$CUROBO_VENV/bin/python" --only-binary=:all: "pyzmq>=27.0.1" \
    && uv run --no-project --python "$CUROBO_VENV/bin/python" python -c 'import curobo, zmq, warp as wp; assert hasattr(wp, "torch"); assert hasattr(wp.torch, "device_from_torch")' \
    && rm -rf /tmp/* /var/tmp/* "${PROJECT_ROOT}/build"

WORKDIR ${PROJECT_ROOT}

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

CMD ["bash"]
