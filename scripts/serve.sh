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

run_server_with_stdout_summary() {
  set -o pipefail
  env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONUNBUFFERED=1 PYTHONPATH=. RENDER=1 \
    stdbuf -oL -eL \
    "$PROJECT_PYTHON" -u scripts/service/server.py 2>&1 \
    | tee -a "$LOG_DIR/server.log" \
    | while IFS= read -r line; do
        echo "$line" | awk '
            /\[EnvServer\] Binding at:/ { print; fflush(); next }
            /^[[:space:]]+(PULL|PUB)=tcp:\/\// { print; fflush(); next }
            /EnvServer listening PULL/ { print; fflush(); next }
            /\[EnvServer\] Started serving loop/ { print; fflush(); next }
            /\[REQ [^]]+\] Received type=/ { print; fflush(); next }
            /\[REQ [^]]+\] Executing handler/ { print; fflush(); next }
            /\[REQ [^]]+\] Done cmd=/ { print; fflush(); next }
            /(WARNING|ERROR|CRITICAL|Traceback|Exception|Failed|Cannot unpack|INVALID)/ { print; fflush(); next }
          '
    done
}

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
espire_run bash -c "$(declare -f run_server_with_stdout_summary); run_server_with_stdout_summary" &
SERVER_PID=$!

echo "[run_services] starting curobo with $CUROBO_PYTHON"
espire_run bash -c 'env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. "$CUROBO_PYTHON" scripts/service/curobo.py >> "$LOG_DIR/curobo.log" 2>&1' &
CUROBO_PID=$!

echo "[run_services] server pid=$SERVER_PID"
echo "[run_services] curobo pid=$CUROBO_PID"

wait -n "$SERVER_PID" "$CUROBO_PID"
