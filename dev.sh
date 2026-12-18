#!/usr/bin/env bash
# Run a command inside the claudebolt dev container.
#
# The host tree (default: the directory containing this repo; override with
# CLAUDEBOLT_HOST_ROOT) is mounted at /workspace.  Files created by the
# container run as root, so ownership is handed back to the host user on exit.
#
#   ./dev.sh pytest -m "not integration"
#   ./dev.sh python3 -m claudebolt --source ... --backend hip
#   ./dev.sh bash              # interactive shell
#
# Environment overrides: CLAUDEBOLT_CONTAINER, CLAUDEBOLT_IMAGE,
# CLAUDEBOLT_HOST_ROOT, CLAUDEBOLT_PATH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER="${CLAUDEBOLT_CONTAINER:-claudebolt-dev}"
IMAGE="${CLAUDEBOLT_IMAGE:-rocm/dev-ubuntu-22.04}"
HOST_ROOT="${CLAUDEBOLT_HOST_ROOT:-$(dirname "$HERE")}"
HOST_ROOT="$(cd "$HOST_ROOT" && pwd)"
MOUNT="/workspace"
case "$HERE/" in
    "$HOST_ROOT"/*) ;;
    *) echo "error: $HERE is not under CLAUDEBOLT_HOST_ROOT=$HOST_ROOT" >&2; exit 1 ;;
esac
WORKDIR="${MOUNT}${HERE#"$HOST_ROOT"}"
# Images differ in where they keep their Python: ROCm dev images use the system
# one, rocm/pytorch keeps torch and triton in a venv.  Overridable so the same
# script drives both.
CONTAINER_PATH="${CLAUDEBOLT_PATH:-/usr/lib/llvm-18/bin:/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
        docker start "$CONTAINER" >/dev/null
    else
        echo "creating container $CONTAINER from $IMAGE" >&2
        docker run -d --name "$CONTAINER" \
            --device=/dev/kfd --device=/dev/dri \
            --ipc=host --network=host --privileged --group-add video \
            -v "${HOST_ROOT}:${MOUNT}" \
            -w "$WORKDIR" \
            "$IMAGE" sleep infinity >/dev/null
    fi
fi

set +e
docker exec -w "$WORKDIR" \
    -e PYTHONPATH="$WORKDIR" \
    -e PATH="$CONTAINER_PATH" \
    "$CONTAINER" "$@"
rc=$?
set -e

docker exec "$CONTAINER" chown -R "${HOST_UID}:${HOST_GID}" "$WORKDIR" || true
exit "$rc"
