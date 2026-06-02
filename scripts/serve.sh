#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/env.sh"
OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-yes}"

if [[ ! -x "$PROJECT_PYTHON" ]]; then
  echo "[run_services] PROJECT_PYTHON is not executable: $PROJECT_PYTHON" >&2
  exit 1
fi

if [[ ! -x "$CUROBO_PYTHON" ]]; then
  echo "[run_services] CUROBO_PYTHON is not executable: $CUROBO_PYTHON" >&2
  exit 1
fi

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
ESPIRE_SCENE_ROOT="${ESPIRE_SCENE_ROOT:-scenes}"
ESPIRE_TASK_ROOT="${ESPIRE_TASK_ROOT:-tasks}"
export LOG_DIR
export OMNI_KIT_ACCEPT_EULA
export ESPIRE_SCENE_ROOT
export ESPIRE_TASK_ROOT
espire_enable_sudo_for_writes "$LOG_DIR"
espire_run mkdir -p "$LOG_DIR"

cleanup() {
  local code=$?
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ -n "${CUROBO_PID:-}" ]]; then
    kill "$CUROBO_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  exit "$code"
}
trap cleanup INT TERM EXIT

echo "[run_services] starting server with $PROJECT_PYTHON"
espire_run bash -c 'env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. RENDER=1 "$PROJECT_PYTHON" scripts/service/server.py >> "$LOG_DIR/server.log" 2>&1' &
SERVER_PID=$!

echo "[run_services] starting curobo with $CUROBO_PYTHON"
espire_run bash -c 'env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. "$CUROBO_PYTHON" scripts/service/curobo.py >> "$LOG_DIR/curobo.log" 2>&1' &
CUROBO_PID=$!

echo "[run_services] server pid=$SERVER_PID"
echo "[run_services] curobo pid=$CUROBO_PID"

wait -n "$SERVER_PID" "$CUROBO_PID"
