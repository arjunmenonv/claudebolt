"""Offline driver compiling CUTLASS's real Blackwell tcgen05 DenseGemmKernel.

Compiles for sm_100a with NO NVIDIA GPU using CuTe-DSL fake tensors + fake stream.
Exercises real TMA loads/stores, tcgen05.mma, multi-stage pipelines, TMEM,
hardware barriers (WB/RB/WaitMask), and rich register pressure.
"""

import os
import sys
from pathlib import Path

import cutlass
import cutlass.cute as cute

# Locate CUTLASS's Blackwell CuTeDSL examples directory
_CANDIDATES = [
    os.environ.get("CUTLASS_BLACKWELL_EXAMPLES", ""),
    "/workspace/cutlass/examples/python/CuTeDSL/blackwell",
    str(Path(__file__).resolve().parents[3] / "cutlass/examples/python/CuTeDSL/blackwell"),
]
for _c in _CANDIDATES:
    if _c and Path(_c, "dense_gemm.py").is_file():
        sys.path.insert(0, _c)
        break

from dense_gemm import DenseGemmKernel  # noqa: E402


if __name__ == "__main__":
    M, N, K, L = 1024, 1024, 1024, 1
    a = cute.runtime.make_fake_compact_tensor(
        cutlass.Float16, (M, K, L), stride_order=(1, 0, 2), assumed_align=16
    )
    b = cute.runtime.make_fake_compact_tensor(
        cutlass.Float16, (N, K, L), stride_order=(1, 0, 2), assumed_align=16
    )
    c = cute.runtime.make_fake_compact_tensor(
        cutlass.Float16, (M, N, L), stride_order=(1, 0, 2), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    gemm = DenseGemmKernel(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=False,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        use_tma_store=True,
    )
    cute.compile(gemm, a, b, c, stream, options="--gpu-arch=sm_100a --generate-line-info")
    print("compiled Blackwell DenseGemmKernel (sm_100a)")
