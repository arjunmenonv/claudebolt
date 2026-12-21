"""Offline cuTile tiled GEMM sample (compiles for sm_100 with no NVIDIA GPU).

Exercises TMA tensor-view loads/stores, TensorCore MMA remarks, and
`# CLAUDEBOLT-BEGIN mainloop` region scoping inside claudebolt.
"""

import os
import tempfile
import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    export_kernel,
)

TILE_M = 64
TILE_N = 64
TILE_K = 32


@ct.kernel
def tiled_gemm(A, B, C, K: ct.Constant[int]):
    pid_m = ct.bid(0)
    pid_n = ct.bid(1)
    acc = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)
    num_k = ct.cdiv(K, TILE_K)

    # CLAUDEBOLT-BEGIN mainloop
    for k in range(num_k):
        a = ct.load(A, index=(pid_m, k), shape=(TILE_M, TILE_K))
        b = ct.load(B, index=(k, pid_n), shape=(TILE_K, TILE_N))
        acc = ct.mma(a, b, acc)
    # CLAUDEBOLT-END mainloop

    ct.store(C, index=(pid_m, pid_n), tile=acc.astype(ct.float16))


def _mat(dtype):
    return ArrayConstraint(
        dtype=dtype,
        ndim=2,
        index_dtype=ct.int32,
        stride_lower_bound_incl=0,
        stride_constant=(None, 1),
        stride_divisible_by=(8, 1),
        shape_divisible_by=(64, 64),
        alias_groups=(),
        may_alias_internally=False,
        base_addr_divisible_by=16,
    )


if __name__ == "__main__":
    sigs = [
        KernelSignature(
            parameters=[_mat(ct.float16), _mat(ct.float16), _mat(ct.float16), 1024],
            calling_convention=CallingConvention.cutile_python_v2(),
        )
    ]
    out = os.path.join(tempfile.gettempdir(), "cutile_tiled_gemm.cubin")
    export_kernel(tiled_gemm, sigs, out, gpu_code="sm_100", output_format="cubin")
    print(f"compiled {out}")
