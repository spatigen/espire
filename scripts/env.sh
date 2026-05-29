#!/usr/bin/env bash
set -euo pipefail

ESPIRE_SUDO_ENV_KEYS=(
  PROJECT_ROOT
  PROJECT_DIR
  PROJECT_PYTHON
  CUROBO_PYTHON
  PROJECT_VENV
  CUROBO_VENV
  PYTHONPATH
  PATH
  LD_LIBRARY_PATH
  HOME
  USER
  LOG_DIR
  ESPIRE_SCENE_ROOT
  ESPIRE_TASK_ROOT
  SCENE_ROOT
  TASK_ROOT
  PYTHON_BIN
  OMNI_KIT_ACCEPT_EULA
  RENDER
  CUDA_VISIBLE_DEVICES
  NVIDIA_VISIBLE_DEVICES
  NVIDIA_DRIVER_CAPABILITIES
  DISPLAY
  XAUTHORITY
  QT_X11_NO_MITSHM
  UV_CACHE_DIR
  PIP_CACHE_DIR
  LANG
  LC_ALL
  TERM
)

espire_stat_path() {
  local path="$1"
  stat -c "[entrypoint]   %u:%g %U:%G %A %n" "$path" >&2 || true
}

espire_require_readable_path() {
  local path="$1"
  local target_label="$2"

  if [[ ! -e "$path" ]]; then
    echo "[entrypoint] required mount is missing: $path" >&2
    exit 1
  fi

  if [[ ! -r "$path" || ( -d "$path" && ! -x "$path" ) ]]; then
    echo "[entrypoint] $target_label cannot read required mount: $path" >&2
    espire_stat_path "$path"
    exit 1
  fi
}

espire_require_writable_path() {
  local path="$1"
  local target_label="$2"
  local sudo_bin

  espire_require_readable_path "$path" "$target_label"

  if [[ ! -w "$path" ]]; then
    if [[ "$(id -u)" -eq 0 ]] || ! sudo_bin="$(command -v sudo 2>/dev/null)" || [[ ! -x "$sudo_bin" ]]; then
      echo "[entrypoint] $target_label cannot write required mount: $path" >&2
      espire_stat_path "$path"
      exit 1
    fi

    if ! sudo -n test -w "$path" 2>/dev/null; then
      echo "[entrypoint] $target_label cannot write required mount, and sudo cannot write it either: $path" >&2
      espire_stat_path "$path"
      exit 1
    fi

    export ESPIRE_USE_SUDO=1
    echo "[entrypoint] $target_label cannot write required mount; later commands will run with sudo: $path" >&2
    espire_stat_path "$path"
  fi
}

espire_in_docker() {
  [[ -f /.dockerenv ]] && return 0
  grep -qaE '/docker/|/kubepods/|/containerd/' /proc/1/cgroup 2>/dev/null
}

espire_path_is_writable() {
  local path="$1"
  local parent

  if [[ -e "$path" ]]; then
    [[ -w "$path" ]]
    return
  fi

  parent="$(dirname "$path")"
  while [[ ! -e "$parent" && "$parent" != "/" ]]; do
    parent="$(dirname "$parent")"
  done

  [[ -w "$parent" ]]
}

espire_existing_parent() {
  local path="$1"
  local parent

  if [[ -e "$path" ]]; then
    if [[ -d "$path" ]]; then
      printf '%s\n' "$path"
    else
      dirname "$path"
    fi
    return
  fi

  parent="$(dirname "$path")"
  while [[ ! -e "$parent" && "$parent" != "/" ]]; do
    parent="$(dirname "$parent")"
  done

  printf '%s\n' "$parent"
}

espire_enable_sudo_for_writes() {
  local path
  local parent

  [[ "${ESPIRE_USE_SUDO:-}" == "1" ]] && return 0
  [[ "${ESPIRE_USE_SUDO:-}" == "0" ]] && return 0
  [[ "$(id -u)" -eq 0 ]] && return 0
  command -v sudo >/dev/null 2>&1 || return 0

  for path in "$@"; do
    [[ -z "$path" ]] && continue
    if ! espire_path_is_writable "$path"; then
      parent="$(espire_existing_parent "$path")"
      if sudo -n test -w "$parent" 2>/dev/null; then
        export ESPIRE_USE_SUDO=1
        echo "[env] write access is limited; later commands will run with sudo: $path" >&2
        return 0
      fi
    fi
  done
}

espire_detect_sudo_for_writes() {
  local root_dir="$1"
  local home_root="${2:-${HOME:-}}"

  espire_enable_sudo_for_writes \
    "$root_dir/data" \
    "$root_dir/logs" \
    "$home_root/.cache" \
    "${UV_CACHE_DIR:-$home_root/.cache/uv}" \
    "${PIP_CACHE_DIR:-$home_root/.cache/pip}" \
    "$home_root/.cache/warp" \
    "$home_root/.nv/ComputeCache" \
    "$home_root/.nvidia-omniverse/logs" \
    "$home_root/.local/share/ov/data"
}

espire_sudo() {
  local env_args=()
  local key

  for key in "${ESPIRE_SUDO_ENV_KEYS[@]}"; do
    if [[ -n "${!key+x}" ]]; then
      env_args+=("$key=${!key}")
    fi
  done

  sudo env "${env_args[@]}" "$@"
}

espire_run() {
  if [[ "${ESPIRE_USE_SUDO:-}" == "1" && "$(id -u)" -ne 0 ]]; then
    echo "[env] sudo: $*" >&2
    espire_sudo "$@"
  else
    "$@"
  fi
}

espire_exec() {
  local env_args=()
  local key

  if [[ "${ESPIRE_USE_SUDO:-}" == "1" && "$(id -u)" -ne 0 ]]; then
    echo "[env] sudo exec: $*" >&2
    for key in "${ESPIRE_SUDO_ENV_KEYS[@]}"; do
      if [[ -n "${!key+x}" ]]; then
        env_args+=("$key=${!key}")
      fi
    done
    exec sudo env "${env_args[@]}" "$@"
  fi

  exec "$@"
}

espire_load_env() {
  local root_dir="$1"
  local home_root="${2:-${HOME:-}}"
  local env_file="$root_dir/.env.local"

  if espire_in_docker; then
    PROJECT_PYTHON="${PROJECT_PYTHON:-${PROJECT_VENV:-$home_root/.venv}/bin/python}"
    CUROBO_PYTHON="${CUROBO_PYTHON:-${CUROBO_VENV:-$home_root/.venv-curobo}/bin/python}"
    echo "[env] docker mode: using image interpreters" >&2
  elif [[ -f "$env_file" ]]; then
    set -a
    source "$env_file"
    set +a
    echo "[env] local mode: using $env_file" >&2
  else
    echo "[env] missing $env_file" >&2
    echo "[env] run: bash scripts/setup.sh" >&2
    return 1 2>/dev/null || exit 1
  fi

  if [[ -z "${PROJECT_PYTHON:-}" || ! -x "${PROJECT_PYTHON:-}" ]]; then
    echo "[env] PROJECT_PYTHON is missing or not executable: ${PROJECT_PYTHON:-<unset>}" >&2
    return 1 2>/dev/null || exit 1
  fi

  if [[ -z "${CUROBO_PYTHON:-}" || ! -x "${CUROBO_PYTHON:-}" ]]; then
    echo "[env] CUROBO_PYTHON is missing or not executable: ${CUROBO_PYTHON:-<unset>}" >&2
    return 1 2>/dev/null || exit 1
  fi

  cd "$root_dir"

  export PROJECT_ROOT="$root_dir"
  export PROJECT_DIR="$root_dir"
  export PROJECT_PYTHON
  export CUROBO_PYTHON
  export PYTHONPATH="$root_dir:${PYTHONPATH:-}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$home_root/.cache/uv}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$home_root/.cache/pip}"
  export ESPIRE_ENV_LOADED=1

  espire_detect_sudo_for_writes "$root_dir" "$home_root"
}

espire_env_is_loaded() {
  local root_dir="$1"

  [[ "${ESPIRE_ENV_LOADED:-}" == "1" ]] \
    && [[ "${PROJECT_ROOT:-}" == "$root_dir" ]] \
    && [[ -n "${PROJECT_ROOT:-}" ]] \
    && [[ -n "${PROJECT_PYTHON:-}" ]] \
    && [[ -n "${CUROBO_PYTHON:-}" ]]
}

espire_entrypoint_main() {
  local home_root="${ESPIRE_HOME_ROOT:-${HOME:-/home/${USER:?USER must be set}}}"
  local project_root="${PROJECT_DIR:-$home_root/espire}"
  local target_label

  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    echo "[docker] NVIDIA GPU is not visible inside the container; check Docker/NVIDIA Container Toolkit setup." >&2
    exit 1
  fi

  target_label="$(id -un 2>/dev/null || id -u)"

  espire_require_readable_path "$project_root/espire" "$target_label"
  espire_require_readable_path "$project_root/scripts" "$target_label"
  espire_require_readable_path "$project_root/pyproject.toml" "$target_label"
  espire_require_writable_path "$project_root/data" "$target_label"

  for path in \
    "$home_root/.cache" \
    "$home_root/.nv/ComputeCache" \
    "$home_root/.nvidia-omniverse/logs" \
    "$home_root/.local/share/ov/data"
  do
    espire_require_writable_path "$path" "$target_label"
  done

  if [[ "$#" -eq 0 ]]; then
    set -- bash
  fi

  export HOME="$home_root"
  export PROJECT_ROOT="$project_root"
  export PROJECT_DIR="$project_root"
  export PROJECT_VENV="${PROJECT_VENV:-$home_root/.venv}"
  export CUROBO_VENV="${CUROBO_VENV:-$home_root/.venv-curobo}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$home_root/.cache/uv}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$home_root/.cache/pip}"
  export XAUTHORITY="${XAUTHORITY:-$home_root/.Xauthority}"

  espire_load_env "$project_root" "$home_root"

  espire_exec "$@"
}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  espire_entrypoint_main "$@"
else
  if ! espire_env_is_loaded "$ROOT_DIR"; then
    espire_load_env "$ROOT_DIR" "${ESPIRE_HOME_ROOT:-${HOME:-}}"
  fi
fi
