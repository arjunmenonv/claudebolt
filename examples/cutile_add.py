"""Offline cuTile vector-add sample (compiles for sm_100 with no NVIDIA GPU)."""

import os
import tempfile
import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    export_kernel,
)


@ct.kernel
def vector_add(a, b, c):
    bid = ct.bid(0)
    # CLAUDEBOLT-BEGIN mainloop
    ta = ct.load(a, index=(bid,), shape=(16,))
    tb = ct.load(b, index=(bid,), shape=(16,))
    tc = ta + tb
    ct.store(c, index=(bid,), tile=tc)
    # CLAUDEBOLT-END mainloop


def _arr():
    return ArrayConstraint(
        dtype=ct.float32,
        ndim=1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=0,
        alias_groups=(),
        may_alias_internally=False,
        base_addr_divisible_by=16,
    )


if __name__ == "__main__":
    sigs = [
        KernelSignature(
            parameters=[_arr(), _arr(), _arr()],
            calling_convention=CallingConvention.cutile_python_v2(),
        )
    ]
    out = os.path.join(tempfile.gettempdir(), "cutile_vector_add.cubin")
    export_kernel(vector_add, sigs, out, gpu_code="sm_100", output_format="cubin")
    print(f"compiled {out}")
