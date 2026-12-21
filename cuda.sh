#!/usr/bin/env bash
# Run a command inside the NVIDIA CUDA 13.5 container (torch-ngc2611) for
# cuTile, CuTe-DSL, Triton-TileIR, and offline GPU-less cubin/SASS analysis.
#
#   ./cuda.sh pytest -q
#   ./cuda.sh python3 -m claudebolt --backend cutile --source examples/cutile_gemm.py --arch sm_100
#   ./cuda.sh python3 -m claudebolt --backend cute --source examples/cute_add.py --arch sm_100a
#   ./cuda.sh python3 -m claudebolt --backend triton-tileir --source examples/triton_tileir_matmul.py --arch sm_100
#
# Environment overrides: CLAUDEBOLT_CONTAINER, CLAUDEBOLT_IMAGE,
# CLAUDEBOLT_HOST_ROOT, CLAUDEBOLT_PATH.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CLAUDEBOLT_CONTAINER="${CLAUDEBOLT_CONTAINER:-torch-ngc2611}"
export CLAUDEBOLT_IMAGE="${CLAUDEBOLT_IMAGE:-torch-ngc2611:latest}"
if [ -z "${CLAUDEBOLT_HOST_ROOT:-}" ]; then
    DETECTED_ROOT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/workspace"}}{{.Source}}{{end}}{{end}}' "$CLAUDEBOLT_CONTAINER" 2>/dev/null || true)"
    export CLAUDEBOLT_HOST_ROOT="${DETECTED_ROOT:-$(dirname "$HERE")}"
fi
export CLAUDEBOLT_PATH="${CLAUDEBOLT_PATH:-/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"

exec "$HERE/dev.sh" "$@"
