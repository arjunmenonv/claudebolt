"""Offline CuTe-DSL vector-add sample (compiles for sm_100a with no NVIDIA GPU)."""

import cutlass
import cutlass.cute as cute


@cute.kernel
def vadd_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    i = bidx * bdim + tidx
    # CLAUDEBOLT-BEGIN mainloop
    if i < gA.shape[0]:
        gC[i] = gA[i] + gB[i]
    # CLAUDEBOLT-END mainloop


@cute.jit
def vadd_launch(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor):
    vadd_kernel(A, B, C).launch(grid=(1, 1, 1), block=(128, 1, 1))


if __name__ == "__main__":
    a = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (128,))
    b = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (128,))
    c = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (128,))
    cute.compile(vadd_launch, a, b, c, options="--gpu-arch=sm_100a --generate-line-info")
    print("compiled cute_add")
