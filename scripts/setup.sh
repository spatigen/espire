#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_VENV="${PROJECT_VENV:-$ROOT_DIR/.venv}"
CUROBO_VENV="${CUROBO_VENV:-$ROOT_DIR/.venv-curobo}"
ENV_FILE="${ENV_FILE:-$ROOT_DIR/.env.local}"
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}"
PYTORCH_CUDA_INDEX_URL="${PYTORCH_CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
CUROBO_REF="${CUROBO_REF:-ebb71702f3f70e767f40fd8e050674af0288abe8}"
CUROBO_SOURCE_URL="${CUROBO_SOURCE_URL:-https://github.com/NVlabs/curobo/archive/${CUROBO_REF}.tar.gz}"
CUROBO_WARP_SPEC="${CUROBO_WARP_SPEC:-warp-lang==1.12.0}"

log() {
  echo "[setup] $*"
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[setup] missing required command: $1" >&2
    exit 1
  fi
}

require_cmd "$PYTHON_BIN"
require_cmd curl
require_cmd git

if ! command -v uv >/dev/null 2>&1; then
  log "uv not found; installing with pip --user"
  "$PYTHON_BIN" -m pip install --user uv
  export PATH="$HOME/.local/bin:$PATH"
fi

require_cmd uv

cd "$ROOT_DIR"

uv_run_curobo() {
  uv run --no-project --python "$CUROBO_VENV/bin/python" python "$@"
}

log "creating project environment at $PROJECT_VENV"
uv venv --python "$PYTHON_BIN" "$PROJECT_VENV"
uv pip install --python "$PROJECT_VENV/bin/python" \
  --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
  --only-binary=:all: \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "numba==0.62.1" \
  "torch==2.7.1+cu128"
VIRTUAL_ENV="$PROJECT_VENV" PATH="$PROJECT_VENV/bin:$PATH" uv sync --active --locked --no-build-package torch --no-build-package isaacsim

log "creating cuRobo environment at $CUROBO_VENV"
uv venv --python "$PYTHON_BIN" "$CUROBO_VENV"
uv pip install --python "$CUROBO_VENV/bin/python" --upgrade pip setuptools wheel
uv pip install --python "$CUROBO_VENV/bin/python" \
  --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
  --only-binary=:all: \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "torch==2.7.1+cu128" \
  "$CUROBO_WARP_SPEC"
env TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" \
  PIP_EXTRA_INDEX_URL="$PYTORCH_CUDA_INDEX_URL" \
  uv pip install --python "$CUROBO_VENV/bin/python" --no-build-isolation \
  "$CUROBO_SOURCE_URL"
uv pip install --python "$CUROBO_VENV/bin/python" \
  --extra-index-url "$PYTORCH_CUDA_INDEX_URL" \
  --only-binary=:all: \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "$CUROBO_WARP_SPEC"
uv pip install --python "$CUROBO_VENV/bin/python" --only-binary=:all: "pyzmq>=27.0.1"

CUROBO_PATH="$(uv_run_curobo -c 'import inspect; import pathlib; import curobo; print(pathlib.Path(inspect.getfile(curobo)).resolve().parent.parent)')"

{
  printf 'PROJECT_PYTHON=%q\n' "$PROJECT_VENV/bin/python"
  printf 'CUROBO_PYTHON=%q\n' "$CUROBO_VENV/bin/python"
  printf 'PROJECT_VENV=%q\n' "$PROJECT_VENV"
  printf 'CUROBO_VENV=%q\n' "$CUROBO_VENV"
  printf 'CUROBO_PATH=%q\n' "$CUROBO_PATH"
  printf 'TORCH_CUDA_ARCH_LIST=%q\n' "$TORCH_CUDA_ARCH_LIST"
} > "$ENV_FILE"

log "wrote $ENV_FILE"
log "next steps:"
log "  source scripts/env.sh"
log "  export OMNI_KIT_ACCEPT_EULA=yes"
log "  bash scripts/synthesize.sh"
