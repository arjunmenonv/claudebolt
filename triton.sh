#!/usr/bin/env bash
# Run a command inside the Triton dev container (rocm/pytorch, which ships
# torch + triton for AMD).  Thin preset over dev.sh.
#
#   ./triton.sh python3 -c 'import triton; print(triton.__version__)'
#   ./triton.sh ./run.sh --backend triton --source examples/triton_add.py
#   ./triton.sh pytest -q tests/test_triton_backend.py
#
# The dev container (dev.sh) has hipcc but no Triton; this one has Triton but is
# a different image, so they stay separate rather than fighting over one env.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CLAUDEBOLT_CONTAINER="${CLAUDEBOLT_CONTAINER:-claudebolt-triton}"
export CLAUDEBOLT_IMAGE="${CLAUDEBOLT_IMAGE:-rocm/pytorch:latest}"
# torch and triton live in a venv in this image, so it has to lead the PATH
export CLAUDEBOLT_PATH="${CLAUDEBOLT_PATH:-/opt/venv/bin:/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}"

exec "$HERE/dev.sh" "$@"
