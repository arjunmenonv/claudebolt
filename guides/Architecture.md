# Architecture Overview

`claudebolt` separates **collection** (requires a compiler toolchain or Python
DSL runtime) from **analysis, rendering, and static web hosting** (pure Python
stdlib, zero GPU or SDK required). The two halves meet only at the `RawDumps`
dataclass and the on-disk artifact directory.

## Data flow

```text
CLI (`python3 -m claudebolt`)
  │
  ▼
claudebolt/cli.py
  │  builds Opts, lazily selects Backend from backends/__init__.py
  ▼
collect.run(backend, opts)
  ├── backend.collect(opts) ────────────► RawDumps           (toolchain half)
  │     • hip_llvm.py   (hipcc / llvm-objdump / llvm-mca)
  │     • triton.py     (Triton AMD + NVIDIA + Triton-TileIR)
  │     • cutile.py     (cuda.tile + tileiras)
  │     • cute_dsl.py   (cutlass.cute + stepped MLIR PassManager)
  │     • nvidia_tools.py (nvdisasm / cuobjdump / ptxas / tileiras)
  │
  └── collect.write_artifacts(dumps) ───► artifacts/<run>/   (analysis half)
        • parse_passes.py  → NNN_<level>_<pass>.<ext> + COMPILER_PASSES.txt
        • debuginfo.py     → sources/ + sources.json + correlation.json
        • resources.py     → resources.json (AMD WGP or NVIDIA SM)
        • sass.py          → sass.json (parseCtrl + -plr + -bbcfg + regions)
        • remarks.json     (tileiras --remarks=all YAML parsed by sass.py)
        • mca.json / scheduler.json (AMD opt-in)
        • viewer.py        → viewer.html (self-contained single file)
        • web.py           → docs/ static GitHub Pages site or portable .zip
```

## Module map

| Path | Responsibility |
|---|---|
| `claudebolt/cli.py` | CLI argument parsing and backend dispatch |
| `claudebolt/collect.py` | Runs a `Backend`, writes the artifact directory, updates `artifacts/latest` |
| `claudebolt/backends/base.py` | `Backend` ABC, `Opts`, `RawDumps`, `ClaudeboltError` |
| `claudebolt/backends/__init__.py` | Lazy `_REGISTRY` of all 5 backends (`hip`, `triton`, `cutile`, `cute`, `triton-tileir`) |
| `claudebolt/backends/hip_llvm.py` | AMD `hipcc` compilation, flag resolution (`compile_commands.json` / TOML / CLI), objdump, MCA |
| `claudebolt/backends/triton.py` | Subprocess Triton runner (AMD GCN, NVIDIA cubin/SASS, and `TritonTileIrBackend`) |
| `claudebolt/backends/cutile.py` | Subprocess `cuda.tile` runner capturing 11 cuTile passes + TileIR + `tileiras` |
| `claudebolt/backends/cute_dsl.py` | Subprocess `cutlass.cute` runner with clone-based stepped MLIR `PassManager` |
| `claudebolt/backends/nvidia_tools.py` | Shared vendor-tool runner (`nvdisasm` × 4, `cuobjdump -res-usage`, `tileiras --remarks=all`, opt-in `--debug-tileiras`) |
| `claudebolt/parse_passes.py` | Splits `llvm`, `mlir`, and `mixed` pass dumps into `NNN_<level>_<pass>.<ext>` |
| `claudebolt/pipeline.py` | Classifies passes into phases (`frontend`, `middle`, `target-ir`, `isel`, `codegen`, etc.) |
| `claudebolt/debuginfo.py` | Canonicalizes paths, parses `# CLAUDEBOLT-BEGIN/-END` markers, `.loc`/`#loc`/`-gi`, builds 3-pane `correlation.json` |
| `claudebolt/resources.py` | AMD `.amdgpu_metadata` (WGP occupancy) and NVIDIA `cuobjdump`/`ptxas` (SM occupancy) models |
| `claudebolt/sass.py` | Triton MIT `parseCtrl`, `nvdisasm` parsers (`-gi -gp -hex`, `-plr`, `-bbcfg`, `--emit-json`), `tileiras` YAML remarks, region scoping |
| `claudebolt/mca.py` | Runs and parses `llvm-mca` (AMD) with graceful unavailable payloads |
| `claudebolt/scheduler.py` | Parses assertions `llc -debug-only=machine-scheduler` trace into `scheduler.json` (AMD) |
| `claudebolt/prune.py` | Slices multi-instantiation runs in place with `--keep` |
| `claudebolt/viewer.py` | Single-source-of-truth HTML/CSS/JS renderer with `ArtifactStore` & `bootViewer(model, store)` |
| `claudebolt/web.py` | Exports portable `.zip` bundles and builds `docs/` static GitHub Pages app (`DecompressionStream('deflate-raw')`) |
| `claudebolt/serve.py` | No-cache static HTTP server rooted at `artifacts/` (heals dangling `latest` symlink) |
| `scripts/audit_run.py` | Pure-stdlib cross-tool consistency auditor (`--strict` recommended) |
| `scripts/amdgpu_asm_stats.py` | Standalone AMDGPU basic-block / branch / MMA-interleaving stats tool |

## Viewer `ArtifactStore` abstraction

`viewer.py` decouples rendering from loading via a tiny `Store` interface
(`readText(relPath)`, `readJson(relPath)`):

- **Standalone `viewer.html`**: small runs inline JSON/IR directly (`window.__CB__`);
  runs exceeding `DEFAULT_EMBED_BUDGET` (8 MB) or `CORRELATION_INLINE_BYTES` /
  `SASS_INLINE_BYTES` (2 MB) lazy-fetch via `createHttpStore(document.baseURI)`.
- **Static GitHub Pages (`docs/index.html`)**: `web.py` embeds the exact same
  `viewer._CSS`, `viewer._JS`, and `render_app_body()`. Hosted curated runs load
  via `HttpStore` using each run's `index.json`; dropped `.zip` archives load
  100% client-side via `openZipStore()` using browser-native
  `DecompressionStream('deflate-raw')`.

## Artifact directory layout

| File | AMD (`hip`, `triton`) | NVIDIA (`cutile`, `cute`, `triton-tileir`, `triton`) |
|---|---|---|
| `run.json` | Backend, kernel, `ir_levels`, `meta` | Same + `tool_versions`, `tileiras_debug_available` |
| `COMPILER_PASSES.txt` | Full ordered pass list | Full ordered pass list |
| `NNN_<level>_<pass>.<ext>` | Saved hardware-phase pass bodies | Saved dialect/IR pass bodies |
| `stage_final.*` | `.ll`, `.s`, `.disasm`, `.mca` | `.cutile`/`.cute`/`.ttir`, `.tileir`, `.ptx`, `.sass` |
| `sources/` + `sources.json` | Copied sources + `.loc` counts | Copied sources + `#loc`/`-gi` counts + `regions` |
| `correlation.json` | `Source ↔ LLVM IR ↔ GCN` | `Source ↔ PTX ↔ SASS` (with `ptx_to_sass`/`sass_to_ptx`) or `Source ↔ TileIR ↔ SASS` |
| `resources.json` | `vendor: "amd"`, WGP occupancy | `vendor: "nvidia"`, SM occupancy, peak live GPR/UGPR |
| `sass.json` | — | `parseCtrl`, encodings (hex), `-plr` liveness, `-bbcfg`, `regions` |
| `remarks.json` | — | Parsed `tileiras --remarks=all` YAML list |
| `mca.json` / `scheduler.json` | `llvm-mca` / opt-in assertions `llc` DAG | — |
| `viewer.html` | Self-contained local viewer | Self-contained local viewer |
