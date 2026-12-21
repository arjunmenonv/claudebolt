# NVIDIA Backends Guide (`cutile`, `cute`, `triton-tileir`)

All three NVIDIA Python DSL backends support **offline, GPU-less compilation**
to cubins and full SASS inspection inside the CUDA 13.5 container
(`torch-ngc2611`), wrapped by `./cuda.sh`.

## Quick commands

```bash
# cuTile (11 Python passes + TileIR + TMA/TensorCore remarks + SASS)
./cuda.sh claudebolt --backend cutile --arch sm_100a --source examples/cutile_gemm.py

# CuTe-DSL (CuTe / NVGPU / NVVM MLIR passes + PTX <-> SASS correlation)
./cuda.sh claudebolt --backend cute --arch sm_100a --source examples/cute_blackwell_gemm.py

# Triton-TileIR (ENABLE_TILE=1 via isolated python-triton-tileir)
CLAUDEBOLT_TRITON_PYTHON=/usr/local/bin/python-triton-tileir \
  ./cuda.sh claudebolt --backend triton-tileir --arch sm_100a --source examples/triton_tileir_matmul.py
```

The standard `triton` backend also supports NVIDIA cubin/SASS output when run
in a CUDA environment.

## Backend-specific mechanics

- **`cutile` (`claudebolt/backends/cutile.py`)**: wraps the 11
  `_transform_ir` passes plus `LowerToTileIR` in a subprocess shim, runs
  production `tileiras --lineinfo --remarks=all --remark-format=yaml`, and
  collects `remarks.json` + cubin analysis via `nvidia_tools.py`.
- **`cute` (`claudebolt/backends/cute_dsl.py`)**: release `nvidia-cutlass-dsl`
  wheels suppress C++ `PassManager.enable_ir_printing()` output, so the shim
  steps a **cloned** `ir.Module` through each expanded pass (skipping
  unregistered internal passes) while always running the untouched
  `orig_compile` on the real module to produce bit-identical `.ptx` and `.cubin`.
- **`triton-tileir` (`claudebolt/backends/triton.py`)**: sets `ENABLE_TILE=1`
  and runs against `$CLAUDEBOLT_TRITON_PYTHON` (defaulting to
  `/usr/local/bin/python-triton-tileir` when present), capturing TTIR/TileIR
  passes, `stage_final.tileir`, `remarks.json`, and `sass.json`.

## Comment-marker region scoping

Custom AST compilers in cuTile and Triton reject arbitrary Python context
managers (`with mca.analysis:`). Instead, all DSLs use comment markers (with
zero runtime cost and zero scheduling perturbation):

```python
# CLAUDEBOLT-BEGIN mainloop
for k in range(num_k):
    ...
# CLAUDEBOLT-END mainloop
```

`# LLVM-MCA-BEGIN <name>` / `# LLVM-MCA-END <name>` aliases are also accepted.
Source lines propagate through compiler debug info (`#loc` → `.loc` →
`nvdisasm -gi` inline stacks) into `sass.json` `regions`.

In the **SASS Control** tab, selecting a region offers:
- **Enclosing BB(s)** (default): every `nvdisasm -bbcfg` basic block containing
  at least one attributed PC, displaying exact coverage
  `attr / total (line-0, other) across N BBs`.
- **Attributed only**: only instructions whose `-gi` inline stack lands inside
  the marked source line range.

## Vendor-tool discipline & known quirks

1. **Control bits (`claudebolt/sass.py`)**: `decode_control_word()` ports
   Triton's MIT `disasm.py` `parseCtrl` verbatim (`stall`, `yld`, `wrtdb`,
   `readb`, `watdb`). `lo64` and `hi64` are stored as 16-digit hex strings so
   bits above 53 (`watdb`) never suffer JS IEEE-754 precision loss. No
   speculative encoding bits or custom operand dependency DAGs are synthesized.
2. **`nvdisasm -plr` silently ignores `-g`, `-gi`, and `-gp`**:
   `nvidia_tools.analyze_cubin()` therefore runs four separate commands and
   joins them by `(function, pc)`:
   - `nvdisasm -c -gi -gp -hex <cubin>`
   - `nvdisasm -c -plr -lrm=narrow <cubin>`
   - `nvdisasm -c -bbcfg -poff <cubin>`
   - `nvdisasm --emit-json --annotate <cubin>`
   plus `cuobjdump -res-usage <cubin>`.
3. **Why `claudebolt` uses only the single production `tileiras` binary**:
   we probed `nvidia-cuda-tileiras` `13.4.92` down to `13.1.80` on matching
   bytecode and removed the older `tileiras-debug` binary and flag:
   - `13.5.37`, `13.4.92`, `13.4.59`: reject `--print-before-all` as an unknown flag.
   - `13.3.36`: silent `rc=1` with 0 bytes (same as any unknown flag).
   - `13.2.86`, `13.1.80`: dump only the **host-side callback LLVM module** (`@__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE`), *not* GPU device IR (`nv_tileaa`/`nv_tileas`/`nvptx64`).
   - `mlir-print-ir-*`, `mlir-timing`, `mlir-disable-threading`, and `pass-pipeline` strings exist in the binary but are unwired to the CLI; the only `TILEIR_*` env vars (`TILEIR_PREFER_TMA_FOR_LOAD_STORE`, `TILEIR_DELAY_TMA_STORE_WAIT`, `TILEIR_DELAY_LDGSTS_LOAD_WAIT`) do not print IR.

   Supported TileIR workflow:
   - **`stage_final.tileir`** (+ 11 cuTile or TTIR/TileIR passes before `tileiras`)
   - **`remarks.json`** from production `tileiras --remarks=all --remark-format=yaml`
   - **Full SASS analysis** from `nvdisasm` / `cuobjdump` (`sass.json`, `resources.json`, `correlation.json`)
4. **Verification**: always audit real runs with:
   ```bash
   python3 scripts/audit_run.py --strict artifacts/<run>
   ```
