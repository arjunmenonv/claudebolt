# Claudebolt — Software Architecture & Design Reference

> **Status:** Current reference for `claudebolt` v0.1 (AMD HIP/Triton + NVIDIA
> Triton / cuTile / CuTe-DSL / Triton-TileIR + static GitHub Pages viewer).
> Use this document as the primary map when reviewing code before pushing.
> Operational guides live in [`README.md`](README.md),
> [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`guides/`](guides/Architecture.md).

---

## Table of Contents

1. [System Overview & Design Principles](#1-system-overview--design-principles)
2. [Toolchain Dependencies & Execution Environments](#2-toolchain-dependencies--execution-environments)
3. [Artifact Collection Pipeline (Where Every Artifact Comes From)](#3-artifact-collection-pipeline-where-every-artifact-comes-from)
4. [Pure-Stdlib Analysis Engine & Data Contracts](#4-pure-stdlib-analysis-engine--data-contracts)
5. [Frontend Viewer & Static Webpage Hosting](#5-frontend-viewer--static-webpage-hosting)
6. [Verification, Auditing & Code Review Guide](#6-verification-auditing--code-review-guide)

---

## 1. System Overview & Design Principles

`claudebolt` is an offline, Compiler-Explorer-style explorer for GPU compilers
and Python DSLs. Given a kernel source file (C++/HIP or a Python launcher
script), it drives the compiler toolchain, captures intermediate IR passes and
final machine artifacts, runs deterministic vendor-tool analysis, and emits a
self-contained browser viewer (`viewer.html`) or a static GitHub Pages web
bundle (`docs/`).

Four invariants govern the entire codebase:

1. **Strict two-half split (enforced by tests).**
   *Collection* (requires compilers/SDKs) is separated from *analysis, viewer,
   and static web hosting* (pure Python stdlib, zero toolchain imports). The
   boundary is the `RawDumps` dataclass (`claudebolt/backends/base.py`) and the
   on-disk artifact directory. `test_analysis_does_not_import_triton` ensures
   `viewer.py`, `web.py`, `sass.py`, `resources.py`, `debuginfo.py`,
   `collect.py`, and `parse_passes.py` never import `triton`, `cuda`,
   `cuda.tile`, or `cutlass`.
2. **Zero external runtime or CDN dependencies.**
   `pyproject.toml` declares `dependencies = []`. Both standalone `viewer.html`
   and hosted `docs/index.html` inline all CSS and JavaScript, emit zero
   external `http(s)://` URLs, and must not contain the substring `cdn`.
   Standalone `viewer.html` always emits **exactly 2 `</script>` tags**
   (data payload + application JS), escaping embedded `</script>` sequences.
3. **Vendor-deterministic low-level analysis only.**
   SASS control-bit decoding ports Triton's MIT `disasm.py` `parseCtrl`
   verbatim (5 proven fields: `stall`, `yld`, `wrtdb`, `readb`, `watdb`). All
   liveness, basic-block CFGs, instruction counts, resource usage, and
   optimization remarks come directly from official vendor tools (`nvdisasm`,
   `cuobjdump`, `ptxas`, `tileiras`, `llvm-mca`, `llvm-objdump`, assertions
   `llc`). The tool intentionally does **not** fabricate pre-RA `ptxas` traces,
   speculative encoding bits, or custom operand-parsing RAW/WAW/WAR DAGs.
4. **Single-source-of-truth frontend.**
   `claudebolt/web.py` reuses `viewer._CSS`, `viewer._JS`, and
   `viewer.render_app_body()` verbatim rather than duplicating a second viewer
   for GitHub Pages.

### Two-Half Architecture

```mermaid
flowchart LR
  subgraph COL["Collection Half (requires compiler / SDK)"]
    CLI["cli.py\n(argparse -> Opts)"]
    REG["backends/__init__.py\n(_REGISTRY lazy import)"]
    BE["Backend.collect(opts)\nhip | triton | triton-tileir\ncutile | cute"]
    TOOLS["Vendor Toolchains\nhipcc, llvm-*, triton,\ncuda.tile, cutlass.cute,\ntileiras, nvdisasm, cuobjdump"]
    CLI --> REG --> BE
    BE <--> TOOLS
  end

  CONTRACT["RawDumps dataclass\n(backends/base.py)"]

  subgraph ANA["Analysis & Presentation Half (pure Python stdlib, no SDK imports)"]
    direction TB
    COLL["collect.write_artifacts()"]
    PP["parse_passes.py + pipeline.py\n(NNN_<level>_<pass>.<ext>)"]
    DI["debuginfo.py\n(sources.json + correlation.json)"]
    RES["resources.py\n(AMD WGP / NVIDIA SM)"]
    SASS["sass.py\n(parseCtrl, -plr, -bbcfg, remarks, regions)"]
    VIEW["viewer.py\n(viewer.html, ArtifactStore)"]
    WEB["web.py\n(docs/index.html + .zip export)"]
    SERVE["serve.py\n(no-cache HTTP server)"]
    COLL --> PP
    COLL --> DI
    COLL --> RES
    COLL --> SASS
    COLL --> VIEW
    VIEW --> WEB
    COLL --> SERVE
  end

  BE --> CONTRACT --> COLL
```

---

## 2. Toolchain Dependencies & Execution Environments

Only *collection* requires a compiler or container. Analysis, regenerating
`viewer.html`, running `scripts/audit_run.py`, exporting `.zip` bundles, and
serving `docs/` run anywhere with Python 3.11+.

| Backend / Feature | Container Wrapper | Key Tools / Packages | GPU Required? | Fallback When Missing |
|---|---|---|---|---|
| `hip` | `./dev.sh` (`rocm/dev-ubuntu-22.04`) | `hipcc`, `llvm-objdump`, `llvm-cxxfilt`/`c++filt` | No (compiles offline) | Backend unavailable |
| AMD `MCA` tab | `./dev.sh` / `./triton.sh` | `llvm-mca` | No | `mca.json` records `available: false` |
| AMD `Scheduler` tab | `./dev.sh` (`--debug-machine-scheduler`) | Assertions-enabled `llc` (`$CLAUDEBOLT_SCHED_LLC`) | No | `scheduler.json` records `available: false`; run succeeds |
| `triton` (AMD) | `./triton.sh` (`rocm/pytorch`) | `torch`, `triton` | Yes (ROCm runtime) | Backend unavailable |
| `triton` (NVIDIA) | `./cuda.sh` (`torch-ngc2611`) | `triton`, CUDA toolkit | Depends on kernel | Falls back to PTX-only if `nvdisasm` missing |
| `cutile` | `./cuda.sh` (`torch-ngc2611`) | `cuda-tile`, `tileiras`, `nvdisasm`, `cuobjdump`, `ptxas` | **No** (offline cubin) | Backend unavailable |
| `cute` | `./cuda.sh` (`torch-ngc2611`) | `nvidia-cutlass-dsl`, `nvdisasm`, `cuobjdump`, `ptxas` | **No** (offline cubin) | Backend unavailable |
| `triton-tileir` | `./cuda.sh` (`torch-ngc2611`) | `$CLAUDEBOLT_TRITON_PYTHON` (`/usr/local/bin/python-triton-tileir`), `ENABLE_TILE=1`, `tileiras`, `nvdisasm`, `cuobjdump` | **No** (offline cubin) | Backend unavailable |
| Viewer / Web / Audit | Host (`python3` >= 3.11) | Python stdlib only (`node` optional for JS syntax check) | No | Works anywhere |

> **Container wrapper note (`dev.sh`, `triton.sh`, `cuda.sh`):** All three
> scripts mount the host workspace at `/workspace`, pass `PYTHONPATH=/workspace/...`,
> execute `docker exec`, and `chown -R` created artifacts back to the host UID/GID.
> `cuda.sh` auto-detects an existing `torch-ngc2611` container's `/workspace`
> bind mount via `docker inspect` (no hardcoded personal paths).

---

## 3. Artifact Collection Pipeline (Where Every Artifact Comes From)

Every backend implements `Backend.collect(opts: Opts) -> RawDumps`
(`claudebolt/backends/base.py`) and is registered lazily in
`claudebolt/backends/__init__.py` as `_REGISTRY[name] = (module_name, cls_name)`.
Lazy import guarantees an uninstalled SDK (e.g., `cuda.tile`) never breaks CLI
startup or other backends.

### Collection Flow Across All 5 Backends

```mermaid
flowchart TD
  SRC["User Source\n(.cpp/.hip or .py)"]

  subgraph HIP["hip (hip_llvm.py)"]
    H1["Flag resolution:\ncompile_commands.json -> claudebolt.toml -> CLI"]
    H2["hipcc --cuda-device-only\n-S -emit-llvm / -S / -mllvm -print-after-all"]
    H3["llvm-objdump -d\nllvm-mca (AMD)\nopt-in assertions llc (scheduler.py)"]
    H1 --> H2 --> H3
  end

  subgraph TRI["triton & triton-tileir (triton.py)"]
    T1["Subprocess with private TRITON_CACHE_DIR\nTRITON_ALWAYS_COMPILE=1\nMLIR_ENABLE_DUMP=1, LLVM_IR_ENABLE_DUMP=1"]
    T2["Read .ttir / .ttgir / .llir /\n.tileir / .ptx / .cubin / .amdgcn from cache"]
    T1 --> T2
  end

  subgraph CUT["cutile (cutile.py)"]
    CT1["Subprocess shim (build_shim_source)\nhooks 11 _transform_ir passes + LowerToTileIR"]
    CT2["tileiras --lineinfo\n--remarks=all --remark-format=yaml"]
    CT1 --> CT2
  end

  subgraph CUTE["cute (cute_dsl.py)"]
    CU1["Subprocess launcher (build_launcher_script)\ncloned ir.Module stepped pass-by-pass"]
    CU2["Untouched orig_compile on real module\n-> bit-identical .ptx & .cubin"]
    CU1 --> CU2
  end

  NVT["nvidia_tools.py\n4x nvdisasm + cuobjdump -res-usage"]
  RD["RawDumps\n(raw_pass_dump, stages, resources,\nmca, sass, remarks, meta)"]

  SRC --> H1
  SRC --> T1
  SRC --> CT1
  SRC --> CU1

  H3 --> RD
  T2 -->|"AMD GCN"| RD
  T2 -->|"NVIDIA cubin"| NVT
  CT2 -->|"cubin + remarks YAML"| NVT
  CU2 -->|"cubin + .ptx"| NVT
  NVT --> RD
```

### 3.1 `hip` — `claudebolt/backends/hip_llvm.py` (653L)
- **Flag resolution precedence:**
  1. `compile_commands.json` (walks up from source to `.git`, or `--compile-commands`). Strips `-o`, `-c`, link flags, and dependency flags while keeping `-I`, `-D`, `-std=`, `--offload-arch=`, `-O`.
  2. `claudebolt.toml` (same walk-up, or `--config`), with relative paths resolved against the TOML file's directory and per-file overrides.
  3. CLI flags (`--arch`, `--std`, `--opt`, `-I`, `-D`, `--flag`).
- **Artifacts produced:** device-only LLVM IR (`stage_final.ll`), GCN assembly (`stage_final.s`), streamed `-mllvm -print-after-all` stderr (with `-gline-tables-only`), `llvm-objdump` disassembly (`stage_final.disasm`), AMD `.amdgpu_metadata` resources, `llvm-mca` report (`mca.py`), and opt-in `scheduler.json` (`scheduler.py`).

### 3.2 `triton` & `triton-tileir` — `claudebolt/backends/triton.py` (590L)
- **Never imports Triton in the host process.** Runs the user's Python script in a subprocess with `TRITON_ALWAYS_COMPILE=1`, a private `TRITON_CACHE_DIR`, `MLIR_ENABLE_DUMP=1`, and `LLVM_IR_ENABLE_DUMP=1`.
- Discovers compiled kernels from the cache (`discover_kernels()`), selecting `--kernel` or the largest kernel by weight.
- **`TritonBackend` (`--backend triton`)**: handles both AMD (`.ttir`, `.ttgir`, `.llir`, `.amdgcn`) and NVIDIA (`.ptx`, `.cubin` passed to `nvidia_tools.analyze_cubin()`).
- **`TritonTileIrBackend` (`--backend triton-tileir`)**: sets `ENABLE_TILE=1` and runs via `$CLAUDEBOLT_TRITON_PYTHON` (defaulting to `/usr/local/bin/python-triton-tileir` when present). Captures `ttir`/`tileir` passes, `stage_final.tileir`, `tileiras --remarks=all` YAML, and full cubin/SASS analysis.

### 3.3 `cutile` — `claudebolt/backends/cutile.py` (638L)
- Uses a subprocess shim (`build_shim_source()`) to intercept `cuda.tile`'s 11 `_transform_ir` passes plus `LowerToTileIR`, capturing the `.cutile` and `.mlir` IR stages plus the TileIR bytecode without modifying user source.
- Invokes production `tileiras --lineinfo --remarks=all --remark-format=yaml` to compile the cubin offline and capture `remarks.json` (TMA load/store, TensorCore selection, missed optimizations).
- **Why there is only a single `tileiras` binary:** Earlier probing of `nvidia-cuda-tileiras` `13.4.92` down to `13.1.80` showed that `13.3`–`13.5` do not support `--print-before-all` (`13.3.36` gives a silent `rc=1` matching any unknown flag), `mlir-print-ir-*` strings in the binary are unwired to the CLI, and `13.1`/`13.2` emit only the host-side callback LLVM module (`@__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE`), not GPU device IR. The older `tileiras-debug` binary and dual-binary code path were therefore removed in favor of `stage_final.tileir`, production `tileiras 13.5 --remarks=all`, and `nvdisasm`/`cuobjdump` SASS analysis.

### 3.4 `cute` — `claudebolt/backends/cute_dsl.py` (646L)
- Release `nvidia-cutlass-dsl` wheels suppress C++ `PassManager.enable_ir_printing()` output.
- The subprocess launcher (`build_launcher_script()`) therefore:
  1. Parses the expanded `PassManager` pipeline string and steps a **cloned** `ir.Module` through each pass, dumping real MLIR across `cute`, `cute_nvgpu`, and `nvvm` (skipping unregistered internal C++ passes cleanly — typically 33 saved passes on Blackwell `tcgen05` kernels).
  2. Always invokes the untouched `orig_compile` on the **real** module so `.ptx` and `.cubin` are 100% bit-identical to normal compilation.

### 3.5 Shared NVIDIA Vendor-Tool Layer — `claudebolt/backends/nvidia_tools.py` (411L)
- `nvdisasm --print-life-ranges` (`-plr`) **silently ignores** `-g`, `-gi`, and `-gp`.
- `analyze_cubin()` therefore executes **four separate `nvdisasm` calls** plus `cuobjdump`, joining results deterministically by `(function, pc)`:
  1. `nvdisasm -c -gi -gp -hex <cubin>` → encodings, decoded control bits, source inline stacks, PTX line numbers.
  2. `nvdisasm -c -plr -lrm=narrow <cubin>` → dynamic per-PC live register tables (`GPR`, `UGPR`, `PRED`, `UPRED`, etc.).
  3. `nvdisasm -c -bbcfg -poff <cubin>` → basic-block CFG DOT graph (`blocks`, `edges`, `is_backedge`).
  4. `nvdisasm --emit-json --annotate <cubin>` → independent opcode counts for cross-checking (`audit_run.py`).
  5. `cuobjdump -res-usage <cubin>` → hardware register allocation, shared/stack/local/const0 bytes, spill counts, barriers.
- Also exposes `run_tileiras_remarks()` (production `tileiras --remarks=all --remark-format=yaml`).

---

## 4. Pure-Stdlib Analysis Engine & Data Contracts

### NVIDIA SASS, Region Scoping & Correlation Flow

```mermaid
flowchart TD
  CUBIN["Compiled .cubin"]
  N1["nvdisasm -c -gi -gp -hex"]
  N2["nvdisasm -c -plr -lrm=narrow"]
  N3["nvdisasm -c -bbcfg -poff"]
  N4["nvdisasm --emit-json --annotate"]
  CO["cuobjdump -res-usage"]
  TR["tileiras --remarks=all (YAML)"]
  MK["Source Markers\n# CLAUDEBOLT-BEGIN/END\n# LLVM-MCA-BEGIN/END"]

  CUBIN --> N1 & N2 & N3 & N4 & CO
  N1 -->|"parse_nvdisasm()\nTriton parseCtrl"| BUILD["sass.build_sass_artifact()"]
  N2 -->|"parse_life_ranges()\njoin by (fn, pc)"| BUILD
  N3 -->|"parse_bbcfg()\nDOT Mrecord parser"| BUILD
  N4 -->|"parse_nvdisasm_json()\ncross-check counts"| BUILD
  MK -->|"debuginfo.parse_source_regions()\nmatch via -gi inline stack"| BUILD

  BUILD --> SJ["sass.json"]
  TR -->|"parse_tileiras_remarks()"| RJ["remarks.json"]
  CO -->|"parse_cuobjdump_res_usage()\n+ NvHwLimits + peak_live_*"| RESJ["resources.json"]
  N1 -->|"parse_nvdisasm_locations()\n+ PTX .loc / MLIR #loc"| CORR["correlation.json\n(+ ptx_to_sass / sass_to_ptx)"]
```

### 4.1 Pass Splitting & Phase Classification (`parse_passes.py`, `pipeline.py`)
- Handles three marker dialects:
  - **`llvm`**: `*** IR Dump After <Pass> ***`
  - **`mlir`**: `// -----// IR Dump Before <Pass> //----- //`
  - **`mixed`**: MLIR (*Before*-only) followed by LLVM (*After*-only) in one stream (used by Triton).
- Writes `NNN_<level>_<pass>.<ext>` with a `// Key: value` header separated from the body by `// =====`.
- `pipeline.classify()` groups passes into phases (`frontend`, `middle`, `target-ir`, `isel`, `codegen`, etc.). By default only hardware-relevant pass bodies are written to disk (skipping target-independent middle-end noise while keeping every pass listed in `COMPILER_PASSES.txt` as `(body not saved)`). Pass `--all-phases` to retain everything.

### 4.2 SASS Control Bits, Liveness, BB CFG & Remarks (`claudebolt/sass.py`, 1553L)
- **Control-word decoding (`decode_control_word`)**: ports Triton's MIT `python/triton/tools/disasm.py` `parseCtrl` verbatim — decodes only the 5 proven fields from `hi64`: `stall` (0–15), `yield_flag`, `wrtdb` (`0..5` or `None`), `readb` (`0..5` or `None`), and `watdb` / `wait_barriers` (list of `0..5`).
- **Opcode classification (`classify_sass_opcode`)**: uses explicit frozenset allowlists (`_TMA_BASES`, `_TMEM_BASES`, `_REG_BASES`, `_SYNC_BASES`, `_TC_MMA_BASES`, etc.) rather than prefix/substring matching, preventing false matches (e.g. `USETMAXREG`/`SETMAXREG` classify as `REG`, `LDTM`/`STTM`/`UTCATOMSWS` as `TMEM`, and unknown mnemonics fall through to `OTHER`).
- **64-bit precision guard**: `lo64` and `hi64` are serialized as 16-digit lowercase hex strings (`"0x..."`), because `watdb` sits at bits 52–57 above JavaScript's `Number.MAX_SAFE_INTEGER` (2^53 - 1).
- **Exact `sass.json` schema**:
  ```json
  {
    "available": true,
    "target": "sm_100a",
    "functions": [{
      "name": "...",
      "line_start": 17,
      "live_columns": ["GPR", "PRED", "UGPR", "UPRED"],
      "peaks": {"GPR": 127, "PRED": 3, "UGPR": 26, "UPRED": 2},
      "summary": {"n_instrs": 457, "total_stall": 1341, "avg_stall": 2.93, "stall_hist": [...], "yield_count": 104, "yield_pct": 22.76, "class_counts": {...}, "barrier_counts": {"wr": {...}, "rd": {...}, "wait": {...}}},
      "instrs": [{"pc": 0, "pc_hex": "0000", "line_no": 17, "predicate": "", "opcode": "LDC", "operands": "...", "text": "...", "lo64": "0x...", "hi64": "0x...", "ctrl": {...}, "cls": "MOV/LDC", "src_file": "...", "src_line": 22, "inlined_chain": [...], "ptx_line": 40, "live": {"GPR": 1, "UGPR": 1}}]
    }],
    "bbcfg": {"functions": {"<fn_name>": {"dot": "...", "blocks": [{"id": "BB0", "pcs": [...], "pc_start": 0, "pc_end": 112, "lines": [...]}], "edges": [{"src": "...", "dst": "...", "is_backedge": false}]}}},
    "json_meta": {"meta": {...}, "counts": {...}, "functions": [...], "annotations": {...}},
    "regions": [{"name": "mainloop", "function": "...", "file": "...", "start_line": 29, "end_line": 34, "attributed_pcs": [...], "enclosing_bbs": [{"id": "BB3", "pc_start": 1232, "pc_end": 1824, "total": 38, "attributed": 1, "line0": 0, "other": 37}]}]
  }
  ```
- **`remarks.json`**: JSON **list** of parsed `tileiras --remarks=all` YAML records (`kind`, `pass`, `name`, `function`, `debug_loc`, `remark_id`, `remark`, deduplicated `reasons`, `args`).

### 4.3 Source Correlation & Region Markers (`claudebolt/debuginfo.py`, 1109L)
- **Why comment markers instead of Python context managers:** custom AST compilers in cuTile and Triton reject arbitrary `with mca.analysis:` blocks. `# CLAUDEBOLT-BEGIN <name>` / `# CLAUDEBOLT-END <name>` (and `# LLVM-MCA-BEGIN`/`-END` aliases) incur zero runtime overhead, zero AST rejections, and zero scheduling perturbation.
- **Deterministic attribution:** `scope_regions()` matches `nvdisasm -gi` inline stacks (preferring normalized exact/suffix match; basename fallback only when no exact match exists) against marker line ranges, then computes every enclosing `nvdisasm -bbcfg` basic block with exact accounting: `total == attributed + line0 + other`.
- **3-pane `correlation.json`:** carries `panes` (e.g., `Source | LLVM IR | GCN`, `Source | PTX | SASS`, or `Source | TileIR | SASS`), forward `map["path:line"]`, interned `keys[]`, reverse `<ext>_index` maps (`ll_index`, `s_index`, `ptx_index`, `sass_index`, `tileir_index`, `cute_index`), and direct `ptx_to_sass` / `sass_to_ptx` tables derived from `nvdisasm -gp`.
- `SourceIndex.to_dict()` omits `"regions"` when empty to remain backward-compatible with existing AMD fixtures/tests.

### 4.4 Resource & Occupancy Models (`claudebolt/resources.py`, 1095L)
- Discriminated by `"vendor"`:
  - **`"amd"`**: parses `.amdgpu_metadata` (`VGPR`, `AGPR`, `SGPR`, static `LDS`, `scratch`, spills) and derives per-WGP occupancy using `HwLimits` (explicit entries for `gfx90a`, `gfx942`, `gfx1030`, `gfx1100`, `gfx1200`, `gfx1201`; emits `unknown_arch_limits` warning on fallback).
  - **`"nvidia"`**: parses `cuobjdump -res-usage` and `ptxas -v2`, reads PTX `.reqntid`/`.maxntid` and `.extern .shared` hints (plus `dynamicSmemBytes` from CuTe MLIR / Triton metadata when available), merges `peak_live_gpr`/`peak_live_ugpr`/`peak_live_pred` from `sass.json`, and derives per-SM occupancy via `NvHwLimits` (`sm_80`..`sm_121a`).

### 4.5 AMD Static Analysis & Run Pruning
- `claudebolt/mca.py` (526L): extracts `# LLVM-MCA-BEGIN/-END` regions (or largest back-edge loop heuristic), runs `llvm-mca`, returns structured `{"available": false, ...}` on missing scheduling models.
- `claudebolt/scheduler.py` (917L): streams stderr from an assertions-enabled `llc -debug-only=machine-scheduler` over `stage_final.ll`, keeps the final reschedule per `(kernel, bb)`, and verifies debug `llc` asm against shipped `stage_final.s`.
- `claudebolt/prune.py` (452L): slices multi-instantiation runs in place with `--keep <fragment>` without recompiling.
- `scripts/amdgpu_asm_stats.py`: standalone static basic-block / branch / MMA-interleaving stats tool.

### 4.6 On-Disk Artifact Directory (`artifacts/<run>/`)

| File | Produced By | Purpose |
|---|---|---|
| `run.json` | `collect.py` | Backend name, kernel name, `ir_levels`, `stages`, `meta` (`tool_versions`, plus `cute_skipped_passes` / `cute_dump_diverged` on CuTe-DSL clone-stepping divergence) |
| `COMPILER_PASSES.txt` | `parse_passes.py` | Complete ordered pass table (including skipped middle-end passes) |
| `NNN_<level>_<pass>.<ext>` | `parse_passes.py` | Saved IR pass bodies with `// Key: value` headers |
| `stage_final.*` | Backend | Final artifacts (AMD: `.ll`, `.s`, `.disasm`, `.mca`; NVIDIA: `.cutile`/`.cute`/`.ttir`, `.tileir`, `.ptx`, `.sass`) |
| `sources/` + `sources.json` | `debuginfo.py` | Copied source files, per-line instruction counts, optional `regions` |
| `correlation.json` | `debuginfo.py` | Forward + reverse 3-pane correlation maps (+ `ptx_to_sass` / `sass_to_ptx`) |
| `resources.json` | `resources.py` | `vendor`, `arch`, per-kernel resource & occupancy metrics (+ `res_usage_raw` for audit) |
| `sass.json` | `sass.py` | NVIDIA control bits, encodings, liveness, BB CFG, scoped regions |
| `remarks.json` | `sass.py` | NVIDIA TileIR `tileiras --remarks=all` parsed YAML list |
| `mca.json` / `scheduler.json` | `mca.py` / `scheduler.py` | AMD static throughput & machine-scheduler SU-DAG |
| `raw_pass_dump.txt` | `collect.py` | Verbatim compiler dump (excluded from web exports/zips by default) |
| `compile_log.txt` | Backend | Exact commands executed and stderr/stdout logs |
| `viewer.html` | `viewer.py` | Self-contained local viewer (inlined for small runs; lazy-fetch for large runs) |

---

## 5. Frontend Viewer & Static Webpage Hosting

### Single-Source-of-Truth Frontend & Hosting Modes

```mermaid
flowchart LR
  CORE["viewer.py\n(_CSS, _JS, render_app_body,\nbootViewer, ArtifactStore)"]

  subgraph LOCAL["Local Modes"]
    VHTML["viewer.html\n(InlineStore <= 8MB IR / 2MB JSON;\nHttpStore past budget)"]
    SERVE["serve.py\n(no-cache HTTP, heals latest/)"]
    SERVE --> VHTML
  end

  subgraph WEB["Static GitHub Pages Mode (web.py -> docs/)"]
    GH["GitHub Actions\n(.github/workflows/pages.yml)"]
    INDEX["docs/index.html\n(+ .nojekyll)"]
    HTTP["HttpStore\n(docs/runs/manifest.json\n+ per-run index.json)"]
    ZIP["ZipStore (pure JS)\nDecompressionStream('deflate-raw')\ndrag-and-drop / Open .zip"]
    EMBED["Blog iframe Embed\n?run=<slug>&tab=<tab>&embed=1"]
    INDEX --> HTTP
    INDEX --> ZIP
    INDEX --> EMBED
    GH --> INDEX
  end

  CORE --> VHTML
  CORE --> INDEX
```

### 5.1 Viewer Internals (`claudebolt/viewer.py`)
- **Size budgets & interning:**
  - `DEFAULT_EMBED_BUDGET = 8 MB`: above this total pass+stage size, `lazy = true` and bodies load on demand via `ArtifactStore`.
  - `CORRELATION_INLINE_BYTES = 2 MB` and `SASS_INLINE_BYTES = 2 MB`: large JSON indices switch to `correlation_url` / `sass_url`.
  - Identical pass bodies are interned once into `model["contents"][ci]`.
  - Long panes cap DOM rendering at `MAX_RENDER_LINES = 5000`.
- **`ArtifactStore` & `bootViewer(model, store)`:**
  - Minimal interface: `store.readText(relPath)` and `store.readJson(relPath)`.
  - `bootViewer()` resets all module-level caches and UI state so `docs/index.html` can hot-swap between curated runs and dropped `.zip` archives cleanly without reloading the page.
  - Inline fast paths (`if (!sassData && M.sass) sassData = M.sass;` and same for `correlation`) ensure zero `"loading..."` flash when data is embedded.
- **Tab behavior (vendor-aware visibility):**
  - **Passes:** dialect chips (`llvm`, `mir`, `ttir`, `ttgir`, `llir`, `cutile`, `cute`, `cute_nvgpu`, `nvvm`, `tileir`, `nv_tileaa`, `nv_tileas`), pipeline phase chips, split/unified diff (`s`/`d`), hide unchanged (`H`), search (`/`), and source interleave (`c`) parsing LLVM `!DILocation`, MIR comments, MLIR `#loc` / `loc(callsite(...))`, and `#cuda_tile.di_loc`.
  - **Stages:** final artifacts with kernel-variant slicing for `.ll`, `.s`, `.disasm`, `.ptx`, and `.sass`.
  - **Source:** per-line machine-instruction histogram bars; click pins line across pass diff.
  - **Correlate:** dynamic 3 panes from `correlation.panes`; clicking any line pivots all 3 panes; on CuTe-DSL (`Source | PTX | SASS`), clicking a PTX line highlights exact `ptx_to_sass` SASS lines (`.corr-direct`) and vice versa; includes Marked Region quick-jump dropdown and resizable dividers.
  - **SASS Control *(NVIDIA)*:** summary bar (`target`, `instrs`, `total_stall`, `avg_stall`, `yield_pct`, peak live regs, class counts), filter bar (kernel, Marked Region with **Enclosing BB(s)** vs **Attributed only** toggle + exact coverage badge, `nvdisasm` BB, class, barrier `B0..B5`, min-stall), decoded instruction table with same-BB barrier click highlighting (`Wr`/`Rd`/`Wait`), click-to-Correlate links, and **`nvdisasm` BB CFG** layered inline SVG (forward edges + dashed peach loop back-edges, region-highlighted nodes, `copy .dot`, `save SVG`).
  - **Resources:** AMD WGP tables or NVIDIA SM tables + inline SVG **Live Register Pressure Profile** (`GPR`/`UGPR` vs PC with allocated-reg reference line and hover tooltip) + filterable **TileIR Optimization Remarks** table (`Passed`/`Missed`/`Failure`/`Analysis` chips, clickable source links).
  - **MCA / Scheduler *(AMD)*:** static throughput/port-pressure heatmap and assertions-`llc` SU-DAG with inline SVG graph.
  - **Pass table / Compile log:** verbatim `COMPILER_PASSES.txt` and `compile_log.txt`.
  - **In-pane find:** `Ctrl+F` / `⌘F` highlights matches inside any active pane using the CSS Custom Highlight API with prev/next navigation.

### 5.2 Static GitHub Pages Hosting & `.zip` Upload (`claudebolt/web.py`, 644L)
- **CLI subcommands:**
  - `python3 -m claudebolt.web export <run_dir> --zip <out.zip> [--include-raw]` — packs portable files (`ZIP_DEFLATED`), excluding `raw_pass_dump.txt`, `*.cubin`, `*.hsaco`, and `viewer.html` by default (e.g. `cutile_gemm` zips down to **~98 KB**).
  - `python3 -m claudebolt.web build --out docs/ --run <dir>=<slug> ...` — populates `docs/runs/<slug>/` with each run's portable files plus `index.json` (embedding compact `pass_meta` so initial load fetches 0 pass bodies), writes `docs/runs/manifest.json`, writes `docs/.nojekyll`, and renders `docs/index.html` reusing `viewer.py`'s exact CSS/JS/DOM (`is_web: true` suppresses the local `serve.py` lazy-load banner).
- **Why `docs/` contains no markdown:** GitHub Pages deploys `docs/` verbatim via `.github/workflows/pages.yml` (`actions/upload-pages-artifact` + `actions/deploy-pages`). Contributor markdown guides therefore live in `guides/`.
- **Curated bundle footprint:** **9.4 MB total** (`docs/index.html` 164 KB, `cutile-gemm` 1.2 MB, `triton-tileir-matmul` 2.0 MB, `cute-blackwell-gemm` 6.0 MB).
- **Pure-JS ZIP loader (`openZipStore`):** locates the ZIP End-of-Central-Directory (EOCD) record, walks the Central Directory, handles `method 0` (STORED) directly and `method 8` (DEFLATE) via browser-native `new DecompressionStream("deflate-raw")`, and strips a common leading folder prefix so plain `zip -r` archives work alongside `claudebolt.web export`.
- **URL routing & blog embedding:**
  - `?run=<slug>` loads `docs/runs/<slug>/`.
  - `&tab=<name>` opens directly to any tab (`passes`, `stages`, `source`, `correlate`, `sass`, `resources`, etc.).
  - `&pass=<order>` selects a specific pass.
  - `&embed=1` hides the top `.webbar` so the viewer fills an `<iframe>` cleanly (`Copy embed` button generates the exact snippet); `&sidebar=0` optionally collapses the pass sidebar.

---

## 6. Verification, Auditing & Code Review Guide

### 6.1 Cross-Tool Consistency Auditor (`scripts/audit_run.py`)
Pure-stdlib auditor run with `--strict` on real compiled runs (catches silent parser drift, out-of-bounds indices, and broken HTML):

| Check | What It Verifies |
|---|---|
| `run.json` | Presence and valid JSON (`backend`, `kernel_name`) |
| `pass_table_parity` | Every saved file listed in `COMPILER_PASSES.txt` exists on disk |
| `resources_vs_cuobjdump` | `resources.json` (`regs`, `shared_bytes`, `stack_bytes`) matches raw `cuobjdump -res-usage` verbatim |
| `sass_vs_emit_json` | Parsed `sass.json` instruction counts (grouping `$__internal_*` sub-functions into their enclosing entry) match `nvdisasm --emit-json` exactly |
| `region_bb_coverage` | Every enclosing BB in `sass.regions` satisfies `attributed + line0 + other == total` |
| `correlation_bounds` | All reverse-index line numbers (`ll_index`, `s_index`, `ptx_index`, `sass_index`, `tileir_index`, `cute_index`), `ptx_to_sass`, and `sass_to_ptx` entries stay within `stage_final.*` line bounds |
| `viewer_self_contained` | Zero external `http(s)://` `src`/`href` attributes, exact 2 `</script>` tags, and valid `window.__CB__` JSON inside `viewer.html` (or `web_index_integrity` with `--web`) |

### 6.2 Two-Tier Testing & CI
- **Unit tests (`make test` / `pytest -q -m "not integration"`):** 529 hermetic test cases on checked-in real tool fixtures under `tests/fixtures/` (AMD + NVIDIA). Runs on Python 3.11 & 3.12 in `.github/workflows/ci.yml` alongside `docs/index.html` zero-CDN and Node JS syntax validation.
- **Integration tests (`./cuda.sh pytest -q`):** compiles real kernels (`examples/cutile_add.py`, `examples/cute_add.py`, `examples/triton_tileir_add.py`) offline with no GPU, generates `viewer.html`, and runs `scripts/audit_run.py --strict` on each. (4 AMD/ROCm integration tests auto-skip inside the NVIDIA container.)

### 6.3 Code Review Reading Order & Subtle Invariants

| Order | File | Size | What to Check During Review |
|---|---|---|---|
| 1 | `claudebolt/backends/base.py` & `__init__.py` | 121L + 34L | `RawDumps` fields (`sass`, `remarks`), lazy `_REGISTRY` (no top-level SDK imports) |
| 2 | `claudebolt/sass.py` | 1553L | `decode_control_word()` matches Triton MIT `parseCtrl`; `lo64`/`hi64` stay hex strings; explicit opcode allowlists (`TMEM`, `REG`); `scope_regions()` exact BB coverage sum |
| 3 | `claudebolt/resources.py` | 1095L | `NvHwLimits` table values; `vendor` split leaves AMD `HwLimits` & output untouched |
| 4 | `claudebolt/debuginfo.py` | 1109L | `parse_source_regions()` markers; `#cuda_tile.di_loc` & `#loc` handling; empty `"regions"` omitted in `SourceIndex.to_dict()` |
| 5 | `claudebolt/backends/nvidia_tools.py` | 275L | Separate `nvdisasm` calls (`-plr` ignores `-gi`/`-gp`); `run_tileiras_remarks()` |
| 6 | `claudebolt/backends/cutile.py`, `cute_dsl.py`, `triton.py` | 589L / 676L / 617L | Subprocess isolation; `cute_dsl` clones `ir.Module`, runs untouched `orig_compile`, records `cute_dump_diverged`; single prod `tileiras` binary |
| 7 | `claudebolt/viewer.py` | 3215L | `ArtifactStore` & `bootViewer` state reset; XSS escaping via `esc()` + `_json_for_script()`; zero `"cdn"` / external URLs; exact 2 `</script>` tags |
| 8 | `claudebolt/web.py` | 644L | `collect_portable_files()` excludes `raw_pass_dump.txt` / binaries; `pass_meta` in `index.json`; `is_web: true`; `openZipStore()` EOCD/CD/LFH bounds and `DecompressionStream('deflate-raw')` |
| 9 | `scripts/audit_run.py` | 296L | All cross-tool checks (`--web` for web bundles); `--strict` exit code |
| 10 | `.github/workflows/{ci,pages}.yml`, `Makefile`, `cuda.sh` | — | CI Python matrix + Node JS check; Pages deploys `docs/` only; `cuda.sh` has no hardcoded host paths |

> **Known limitation noted before push:** Live visual clicks inside desktop
> Chrome could not be run automatically because Google Chrome is not installed
> on this machine (Safari only). Before announcing the hosted site, run
> `PYTHON=/opt/homebrew/bin/python3.12 make serve-web` and eyeball
> `http://localhost:8090` (all 3 curated runs, `.zip` upload, and
> `?run=cute-blackwell-gemm&tab=sass&embed=1`) in Safari/Chrome.
