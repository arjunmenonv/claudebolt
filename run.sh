#!/usr/bin/env bash
# Thin CLI wrapper around `python3 -m claudebolt` (analogue of the Triton
# prototype's run_and_dump.sh).
#
#   ./run.sh --source ../project/conv/kernels/conv_kernel.cpp --serve 8089
#   ./run.sh --source kernel.cpp --backend hip --no-mca
#
# Run this *inside* the ROCm container (see dev.sh), where hipcc lives.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${HERE}${PYTHONPATH:+:$PYTHONPATH}"

# Pick up llvm-mca / llvm-objdump wherever they happen to be installed.
for d in /opt/rocm/lib/llvm/bin /usr/lib/llvm-18/bin; do
    [ -d "$d" ] && export PATH="$PATH:$d"
done

exec python3 -m claudebolt "$@"
