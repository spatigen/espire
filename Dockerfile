ARG CUDA_BASE_IMAGE="nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04"
FROM ${CUDA_BASE_IMAGE}

ARG TORCH_CUDA_ARCH_LIST="8.9"
ARG PYTORCH_CU128_INDEX_URL="https://download.pytorch.org/whl/cu128"
ARG CUROBO_REF="ebb71702f3f70e767f40fd8e050674af0288abe8"
ARG CUROBO_SOURCE_URL="https://github.com/NVlabs/curobo/archive/${CUROBO_REF}.tar.gz"

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    HOME="/home/espire" \
    PATH="/root/.local/bin:${PATH}" \
    PIP_NO_CACHE_DIR=0 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONUNBUFFERED=1 \
    UV_CACHE_DIR="/home/espire/.cache/uv" \
    UV_HTTP_RETRIES=5 \
    PIP_CACHE_DIR="/home/espire/.cache/pip" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PROJECT_VENV="/home/espire/.venv" \
    CUROBO_VENV="/home/espire/.venv-curobo" \
    WORKSPACE_ROOT="/home/espire"

ARG CUROBO_INSTALL_CMD=""

SHELL ["/bin/bash", "-o", "pipefail", "-lc"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build-time toolchain
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    build-essential \
    ca-certificates \
    curl \
    git \
    ninja-build \
    pkg-config \
    \
    # Runtime libraries
    libasound2 \
    libegl1 \
    libfontconfig1 \
    libgl1 \
    libglib2.0-0 \
    libglu1-mesa \
    libglvnd0 \
    libglx0 \
    libgtk-3-0 \
    libnss3 \
    libopengl0 \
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

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

RUN groupadd --system espire \
    && useradd --system --create-home --gid espire --home-dir /home/espire --shell /bin/bash espire

WORKDIR /home/espire/build

COPY pyproject.toml ./

RUN sed '/^readme = "README.md"$/d' pyproject.toml > pyproject.docker.toml \
    && mv pyproject.docker.toml pyproject.toml

RUN --mount=type=cache,target=/home/espire/.cache/uv \
    uv venv --python 3.10 "$PROJECT_VENV" \
    && VIRTUAL_ENV="$PROJECT_VENV" PATH="$PROJECT_VENV/bin:$PATH" \
      uv sync --active --no-install-project

RUN --mount=type=cache,target=/home/espire/.cache/pip \
    python3.10 -m venv "$CUROBO_VENV" \
    && "$CUROBO_VENV/bin/python" -m pip install --upgrade pip setuptools wheel \
    && "$CUROBO_VENV/bin/python" -m pip install \
         --extra-index-url "$PYTORCH_CU128_INDEX_URL" \
         "torch==2.7.1+cu128" \
    && if [[ -n "$CUROBO_INSTALL_CMD" ]]; then \
         env CUROBO_PYTHON="$CUROBO_VENV/bin/python" TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" PYTORCH_CU128_INDEX_URL="$PYTORCH_CU128_INDEX_URL" bash -lc "$CUROBO_INSTALL_CMD"; \
       else \
         env TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" PIP_EXTRA_INDEX_URL="$PYTORCH_CU128_INDEX_URL" "$CUROBO_VENV/bin/python" -m pip install --no-build-isolation \
           "$CUROBO_SOURCE_URL"; \
       fi \
    && "$CUROBO_VENV/bin/python" -m pip install "pyzmq>=27.0.1"

RUN mkdir -p \
      "$WORKSPACE_ROOT" \
      "$WORKSPACE_ROOT/.cache" \
      "$WORKSPACE_ROOT/.nv/ComputeCache" \
      "$WORKSPACE_ROOT/.nvidia-omniverse/logs" \
      "$WORKSPACE_ROOT/.local/share/ov/data" \
      "$WORKSPACE_ROOT/Documents"

WORKDIR /home/espire

USER espire

CMD ["bash"]
