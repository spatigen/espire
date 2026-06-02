#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
source "$ROOT_DIR/scripts/env.sh"
OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-yes}"

if [[ ! -x "$PROJECT_PYTHON" ]]; then
  echo "[run_synthesis] PROJECT_PYTHON is not executable: $PROJECT_PYTHON" >&2
  exit 1
fi

if [[ ! -x "$CUROBO_PYTHON" ]]; then
  echo "[run_synthesis] CUROBO_PYTHON is not executable: $CUROBO_PYTHON" >&2
  exit 1
fi

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
export LOG_DIR
export OMNI_KIT_ACCEPT_EULA

cleanup() {
  local code=$?
  if [[ -n "${CUROBO_PID:-}" ]]; then
    kill "$CUROBO_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
  exit "$code"
}
trap cleanup INT TERM EXIT

SCENE_ROOT="${SCENE_ROOT:-data/scenes}"
TASK_ROOT="${TASK_ROOT:-data/tasks}"

SCENE_COUNT="${SCENE_COUNT:-5000}"
SCENE_START_IDX="${SCENE_START_IDX:-0}"
SCENE_STAGE_ATTEMPTS="${SCENE_STAGE_ATTEMPTS:-100}"
SCENE_RETRY_DELAY="${SCENE_RETRY_DELAY:-0.0}"

PICK_NUM_PER_FAMILY="${PICK_NUM_PER_FAMILY:-1}"
PLACE_NUM_PER_FAMILY="${PLACE_NUM_PER_FAMILY:-1}"
PICK_TOTAL_TASK_LIMIT="${PICK_TOTAL_TASK_LIMIT:-}"
PLACE_TOTAL_TASK_LIMIT="${PLACE_TOTAL_TASK_LIMIT:-}"
MAX_TRIALS_PER_SCENE="${MAX_TRIALS_PER_SCENE:-1}"
PER_SCENE_TASK_LIMIT="${PER_SCENE_TASK_LIMIT:-1}"
TASK_START_INDEX="${TASK_START_INDEX:-}"
PLACE_GRASP_SETUP="${PLACE_GRASP_SETUP:-set}"
RETRY_FAILED_SCENES="${RETRY_FAILED_SCENES:-false}"

PYTHON_BIN="${PYTHON_BIN:-$PROJECT_PYTHON}"
export SCENE_ROOT
export TASK_ROOT
export PYTHON_BIN
espire_enable_sudo_for_writes "$LOG_DIR" "$SCENE_ROOT" "$TASK_ROOT"
espire_run mkdir -p "$LOG_DIR"

COMMON_TASK_ARGS=(
  --scene-root "$SCENE_ROOT"
  --task-root "$TASK_ROOT"
  --max-trials-per-scene "$MAX_TRIALS_PER_SCENE"
  --per-scene-task-limit "$PER_SCENE_TASK_LIMIT"
  --place-grasp-setup "$PLACE_GRASP_SETUP"
)

if [[ -n "$TASK_START_INDEX" ]]; then
  COMMON_TASK_ARGS+=(--start-index "$TASK_START_INDEX")
fi

if [[ "$RETRY_FAILED_SCENES" == "true" ]]; then
  COMMON_TASK_ARGS+=(--retry-failed-scenes)
fi

echo "[run_synthesis] ROOT_DIR=$ROOT_DIR"
echo "[run_synthesis] SCENE_ROOT=$SCENE_ROOT"
echo "[run_synthesis] TASK_ROOT=$TASK_ROOT"
echo "[run_synthesis] PYTHON_BIN=$PYTHON_BIN"

espire_run env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. RENDER=3 "$PYTHON_BIN" scripts/synthesize/scene.py \
  --out-dir "$SCENE_ROOT" \
  --num "$SCENE_COUNT" \
  --start-idx "$SCENE_START_IDX" \
  --stage-attempts "$SCENE_STAGE_ATTEMPTS" \
  --retry-delay "$SCENE_RETRY_DELAY"

echo "[run_synthesis] starting curobo with $CUROBO_PYTHON"
espire_run bash -c 'env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. "$CUROBO_PYTHON" scripts/service/curobo.py >> "$LOG_DIR/curobo.log" 2>&1' &
CUROBO_PID=$!

echo "[run_synthesis] curobo pid=$CUROBO_PID"

for _ in $(seq 1 150); do
  if bash -lc 'exec 3<>/dev/tcp/127.0.0.1/23458' >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

if ! bash -lc 'exec 3<>/dev/tcp/127.0.0.1/23458' >/dev/null 2>&1; then
  echo "[run_synthesis] curobo did not become ready on tcp://127.0.0.1:23458" >&2
  echo "[run_synthesis] see log: $LOG_DIR/curobo.log" >&2
  exit 1
fi

espire_run env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. RENDER=3 "$PYTHON_BIN" scripts/synthesize/annotation.py \
  --scene-root "$SCENE_ROOT"

PICK_TASK_ARGS=(
  "${COMMON_TASK_ARGS[@]}"
  --target-class pick
  --num-per-family "$PICK_NUM_PER_FAMILY"
)

if [[ -n "$PICK_TOTAL_TASK_LIMIT" ]]; then
  PICK_TASK_ARGS+=(--total-task-limit "$PICK_TOTAL_TASK_LIMIT")
fi

espire_run env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. RENDER=3 "$PYTHON_BIN" scripts/synthesize/task.py \
  "${PICK_TASK_ARGS[@]}"

PLACE_TASK_ARGS=(
  "${COMMON_TASK_ARGS[@]}"
  --target-class place
  --num-per-family "$PLACE_NUM_PER_FAMILY"
)

if [[ -n "$PLACE_TOTAL_TASK_LIMIT" ]]; then
  PLACE_TASK_ARGS+=(--total-task-limit "$PLACE_TOTAL_TASK_LIMIT")
fi

espire_run env OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" PYTHONPATH=. RENDER=3 "$PYTHON_BIN" scripts/synthesize/task.py \
  "${PLACE_TASK_ARGS[@]}"
