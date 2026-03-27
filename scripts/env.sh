#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT_DIR/.env.local"
DEFAULT_IMAGE_PROJECT_PYTHON="/home/espire/.venv/bin/python"
DEFAULT_IMAGE_CUROBO_PYTHON="/home/espire/.venv-curobo/bin/python"
IMAGE_PROJECT_PYTHON="${PROJECT_PYTHON:-${PROJECT_VENV:-/home/espire/.venv}/bin/python}"
IMAGE_CUROBO_PYTHON="${CUROBO_PYTHON:-${CUROBO_VENV:-/home/espire/.venv-curobo}/bin/python}"

if [[ -n "${PROJECT_VENV:-}" ]]; then
  DEFAULT_IMAGE_PROJECT_PYTHON="$PROJECT_VENV/bin/python"
fi

if [[ -n "${CUROBO_VENV:-}" ]]; then
  DEFAULT_IMAGE_CUROBO_PYTHON="$CUROBO_VENV/bin/python"
fi

IMAGE_PROJECT_PYTHON="${PROJECT_PYTHON:-$DEFAULT_IMAGE_PROJECT_PYTHON}"
IMAGE_CUROBO_PYTHON="${CUROBO_PYTHON:-$DEFAULT_IMAGE_CUROBO_PYTHON}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  source "$ENV_FILE"
  set +a
elif [[ -f "/.dockerenv" && -x "$IMAGE_PROJECT_PYTHON" && -x "$IMAGE_CUROBO_PYTHON" ]]; then
  PROJECT_PYTHON="$IMAGE_PROJECT_PYTHON"
  CUROBO_PYTHON="$IMAGE_CUROBO_PYTHON"
  echo "[env] using fixed image interpreters" >&2
else
  echo "[env] missing $ENV_FILE" >&2
  echo "[env] run: bash scripts/setup.sh" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -z "${PROJECT_PYTHON:-}" || ! -x "${PROJECT_PYTHON:-}" ]]; then
  echo "[env] PROJECT_PYTHON is missing or not executable." >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -z "${CUROBO_PYTHON:-}" || ! -x "${CUROBO_PYTHON:-}" ]]; then
  echo "[env] CUROBO_PYTHON is missing or not executable." >&2
  return 1 2>/dev/null || exit 1
fi

cd "$ROOT_DIR"
export PROJECT_ROOT="$ROOT_DIR"
export PROJECT_PYTHON
export CUROBO_PYTHON
export PYTHONPATH=.
