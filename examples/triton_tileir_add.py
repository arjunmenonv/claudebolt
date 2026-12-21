"""Offline Triton-TileIR vector-add sample (sm_100, no NVIDIA GPU required)."""

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # CLAUDEBOLT-BEGIN mainloop
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)
    # CLAUDEBOLT-END mainloop


if __name__ == "__main__":
    src = ASTSource(
        fn=add_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 128},
    )
    compiled = triton_compile(src, target=GPUTarget("cuda", 100, 32))
    print(f"compiled {compiled.name} ({len(compiled.asm.get('cubin', b''))}B cubin)")
