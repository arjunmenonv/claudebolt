import cutlass, cutlass.cute as cute

@cute.kernel
def k_dot(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    acc = cutlass.Float32(0.0)
    # CLAUDEBOLT-BEGIN mainloop
    for k in range(4):
        acc = acc + gA[k, tidx] * gB[k, tidx]
    # CLAUDEBOLT-END mainloop
    gC[tidx] = acc

@cute.jit
def dot_fn(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor):
    k_dot(A, B, C).launch(grid=(1, 1, 1), block=(128, 1, 1))

a = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (4, 128))
b = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (4, 128))
c = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (128,))
cute.compile(dot_fn, a, b, c, options="--gpu-arch=sm_100a --generate-line-info")
