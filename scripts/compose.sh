#!/usr/bin/env bash
set -euo pipefail

export HOST_UID="${HOST_UID:-$(id -u)}"
export HOST_GID="${HOST_GID:-$(id -g)}"

detect_rootless_docker() {
  docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q 'rootless'
}

detect_cuda_version() {
  local detected major minor

  detected="$(
    nvidia-smi 2>/dev/null \
      | sed -n 's/.*CUDA Version: \([0-9][0-9.]*\).*/\1/p' \
      | head -n 1 \
      || true
  )"

  if [[ "$detected" =~ ^12\.[0-9]+(\.[0-9]+)?$ ]]; then
    major="${detected%%.*}"
    minor="${detected#*.}"
    minor="${minor%%.*}"

    if (( major > 12 || (major == 12 && minor >= 8) )); then
      echo "12.8.1"
      return
    fi

    case "${major}.${minor}" in
      12.7) echo "12.7.1" ;;
      12.6) echo "12.6.3" ;;
      12.5) echo "12.5.1" ;;
      12.4) echo "12.4.1" ;;
      12.3) echo "12.3.2" ;;
      12.2) echo "12.2.2" ;;
      12.1) echo "12.1.1" ;;
      12.0) echo "12.0.1" ;;
      *)
        echo "12.8.1"
        ;;
    esac
  else
    echo "12.8.1"
  fi
}
export CUDA_VERSION="${CUDA_VERSION:-$(detect_cuda_version)}"
if [[ -z "${ESPIRE_CONTAINER_USER:-}" ]] && detect_rootless_docker; then
  export ESPIRE_CONTAINER_USER=root
fi

if [[ ! "$CUDA_VERSION" =~ ^12\.[0-9]+(\.[0-9]+)?$ ]]; then
  echo "[compose] CUDA_VERSION must be a CUDA 12.x image tag version, got: $CUDA_VERSION" >&2
  exit 1
fi

echo "[compose] CUDA_VERSION=$CUDA_VERSION" >&2
echo "[compose] HOST_UID=$HOST_UID HOST_GID=$HOST_GID" >&2
echo "[compose] ESPIRE_CONTAINER_USER=${ESPIRE_CONTAINER_USER:-$USER}" >&2

exec docker compose "$@"
