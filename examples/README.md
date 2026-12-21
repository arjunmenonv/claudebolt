# Examples

Sample kernels and configs used for manual exploration, integration tests, and
the curated [GitHub Pages gallery](https://arjunmenonv.github.io/claudebolt/).
All NVIDIA examples compile **offline with no GPU attached** inside
`./cuda.sh`.

| File | Backend | Target | Highlights | Command |
|---|---|---|---|---|
| `conv_hip.toml` | `hip` | `gfx1201` | Example TOML config for templated HIP/C++ kernels | `./dev.sh ./run.sh --source /path/to/k.cpp --config examples/conv_hip.toml` |
| `triton_add.py` | `triton` | `gfx1201` / SM | Minimal Triton vector add (ttir → ttgir → llir → llvm → mir) | `./triton.sh python3 -m claudebolt --backend triton --source examples/triton_add.py` |
| `cutile_add.py` | `cutile` | `sm_100a` | Minimal cuTile vector add with `mainloop` marker | `./cuda.sh claudebolt --backend cutile --arch sm_100a --source examples/cutile_add.py` |
| `cutile_gemm.py` | `cutile` | `sm_100a` | Tiled FP16 GEMM (12 passes, TMA/TensorCore remarks, `mainloop` region) | `./cuda.sh claudebolt --backend cutile --arch sm_100a --source examples/cutile_gemm.py` |
| `cute_add.py` | `cute` | `sm_100a` | Minimal CuTe-DSL vector add with `# CLAUDEBOLT-BEGIN mainloop` | `./cuda.sh claudebolt --backend cute --arch sm_100a --source examples/cute_add.py` |
| `cute_blackwell_gemm.py` | `cute` | `sm_100a` | CUTLASS Blackwell `tcgen05` `DenseGemmKernel` (33 MLIR passes, PTX↔SASS) | `./cuda.sh claudebolt --backend cute --arch sm_100a --source examples/cute_blackwell_gemm.py` |
| `triton_tileir_add.py` | `triton-tileir` | `sm_100a` | Minimal Triton-TileIR vector add (`ENABLE_TILE=1`) | `CLAUDEBOLT_TRITON_PYTHON=/usr/local/bin/python-triton-tileir ./cuda.sh claudebolt --backend triton-tileir --arch sm_100a --source examples/triton_tileir_add.py` |
| `triton_tileir_matmul.py` | `triton-tileir` | `sm_100a` | Tiled matmul with TileIR remarks, 77 `#cuda_tile.di_loc` locs, `mainloop` region | `CLAUDEBOLT_TRITON_PYTHON=/usr/local/bin/python-triton-tileir ./cuda.sh claudebolt --backend triton-tileir --arch sm_100a --source examples/triton_tileir_matmul.py` |
