# Claudebolt — Design Document

> Status: **implemented** for AMD (`hip`, `triton`) and NVIDIA (`triton`,
> `cutile`, `cute`, `triton-tileir`), including vendor-deterministic SASS
> analysis, TileIR remarks, and a static GitHub Pages viewer (`docs/`). §§1–10
> remain the original v1 design record; **§11** summarizes the v2 architecture
> and empirical findings.

---

## 1. Goal

A [Godbolt](https://godbolt.org/)-style, browser-based tool to **visualize the
LLVM IR, GCN assembly, and per-pass IR transformations** produced by `hipcc`
when compiling GPU kernels such as a templated RDNA4 WMMA convolution (and,
later, kernels from other open-source compilers).

Concretely it must:

1. Take **just a kernel source file** (the user should NOT have to paste or
   assemble include files) and produce its IR / asm.
2. Show **per-LLVM-pass IR diffs** (how loops unroll, how registers get
   allocated, how much software pipelining survives) — the same value Triton's MLIR pass dumps give.
3. Show **final-stage artifacts**: LLVM IR (`.ll`), GCN assembly (`.s`),
   and the disassembled code object.
4. Run **`llvm-mca`** on the GCN assembly for static throughput/port analysis.
5. Present all of this in a **self-contained HTML viewer** served over HTTP,
   viewable through an SSH tunnel (the dev box is often remote, inside a
   container).
6. Be **extensible** to other compilers/IRs later (Triton TTGIR/TileIR, cuTe
   DSL, cuTile tile IR) via a backend abstraction.

### Non-goals (for the first version)
- No hosting/multi-user service; single-user dev tool.
- No editing/recompilation loop inside the browser (compile is CLI-driven;
  browser is read-only). This can come later.
- Do NOT try to support every compiler on day one — ship the HIP backend along with the currently implemented Triton / TileIR MLIR backends, but structure the code so adding a backend is a well-defined task.

---

## 2. Environment

All compiles run where `hipcc` and ROCm live, typically a ROCm container
(`dev.sh` wraps this; `triton.sh` does the same for a `rocm/pytorch` image with
Triton). The analysis half needs neither (see §5).

---

## 3. Reusable core

The viewer, the no-cache HTTP server, and the "per-pass file" data contract
(`NNN_<level>_<pass>.<ext>` plus `stage_final.*`) are compiler-agnostic. The
*collection* layer is compiler-specific. So the design is a thin **backend
interface** that emits the one on-disk artifact layout the viewer understands.

---

## 4. HIP / LLVM backend — how collection works

The essential flags of a typical compile command (as captured from a CMake
build with `make VERBOSE=1`):

```
hipcc -I <project>/include -std=c++17 --offload-arch=gfx1201 -O3 \
      -D__HIP_PLATFORM_AMD__=1 <kernel>.cpp
```

### 4.1 Solving the "only show me the kernel source" / include problem
Do **not** ask the user to paste includes. Instead resolve flags automatically:

- Turn on `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` in the target project and read
  `build/compile_commands.json`. Each entry has the full include set + defines
  + arch for a TU. The tool looks up the entry for the requested source file
  and reuses its `command`/`arguments` verbatim, swapping in the dump flags.
- Fallback: a small `claudebolt.toml` in the target project declaring
  `include_dirs`, `defines`, `arch`, `std`, `extra_flags` for ad-hoc files.

This is the HIP analogue of the Triton "runner script" contract.

### 4.2 What to dump (device code only)
Use `--cuda-device-only` so we get the GPU code object, not host x86.

| Artifact | Command (conceptual) | Output |
|---|---|---|
| LLVM IR (unoptimized + optimized) | `hipcc ... --cuda-device-only -S -emit-llvm` | `stage_final.ll` |
| Per-pass IR dump | `hipcc ... -mllvm -print-after-all -mllvm -print-module-scope` (stderr) | raw dump → split into `NNN_llvm_<Pass>.ll` |
| GCN assembly | `hipcc ... --cuda-device-only -S` | `stage_final.s` |
| Disassembly of code object | `llvm-objdump -d --mcpu=gfx1201 <.so/.hsaco>` | `stage_final.disasm` |
| Static perf analysis | `llvm-mca -mcpu=gfx1201 stage_final.s` | `stage_final.mca` |
| Resource usage | parse `.kd`/metadata or `--save-temps` (VGPR/SGPR/LDS/scratch) | `resources.json` |

Tools live under `/opt/rocm/lib/llvm/bin/` (`llvm-objdump`, `llvm-mca`, `opt`,
`llc`). Confirm `llvm-mca` has a usable gfx1201 scheduling model; if the model
is incomplete, surface a clear "MCA model unavailable for this target" banner
rather than silently showing garbage. (This is a known risk — see §7.)

### 4.3 Pass-diff caveat (LLVM vs MLIR)
A pure-MLIR flow relies on MLIR's `// IR Dump Before <Pass>` markers where
"before pass N+1" == "after pass N". LLVM's `-print-after-all` emits
`*** IR Dump After <PassName> ***` markers instead. The splitter must:
- Split on `*** IR Dump After ... ***` (and optionally `Before`).
- Handle both the legacy PM and new PM marker formats.
- De-duplicate the enormous output (module-scope printing repeats the whole
  module each pass — same as MLIR; the diff view is what makes it digestible).
- Classify every entry as level `llvm` (single level for HIP, unlike Triton's
  ttir/ttgir/llir). The "IR level" concept generalizes to a backend-provided
  list; HIP just has one IR level plus the stage artifacts (LL/ASM/MCA).

---

## 5. Proposed architecture

```
claudebolt/
├── DESIGN.md                     ← this file
├── claudebolt/                   ← package
│   ├── backends/
│   │   ├── base.py               ← Backend ABC: collect(source, opts) -> artifacts
│   │   ├── hip_llvm.py           ← hipcc/LLVM backend (`hip`)
│   │   └── triton.py             ← Triton backend (`triton`)
│   ├── collect.py                ← drives a Backend, writes the artifact layout
│   ├── parse_passes.py           ← splits raw per-pass dump -> NNN_<level>_<pass>.<ext>
│   ├── viewer.py                 ← generalized generate_viewer.py (backend-agnostic)
│   └── serve.py                  ← reused no-cache HTTP server
├── run.sh                        ← thin CLI wrapper
├── examples/
│   └── conv_hip.toml             ← example flags file for a HIP kernel
└── artifacts/                    ← generated (gitignored); latest/ symlink
```

### Backend interface (the extensibility contract)
```python
class Backend(ABC):
    name: str
    ir_levels: list[str]                # e.g. ["llvm"] or ["ttir","ttgir","llir"]
    def collect(self, source: Path, opts: Opts) -> RawDumps: ...
    #   returns: raw per-pass dump text, stage files {level: path},
    #            resource stats, and any tool outputs (mca, disasm)
```
`collect.py` + `parse_passes.py` + `viewer.py` are backend-agnostic and only
consume the `RawDumps` contract + the on-disk `NNN_*`/`stage_final.*` layout.
Adding cuTe/cuTile later = write a new `Backend` subclass; nothing else changes.

### Artifact layout (same shape the viewer already understands)
```
artifacts/<name>_<ts>/
├── raw_pass_dump.txt          # -print-after-all stderr
├── compile_log.txt
├── COMPILER_PASSES.txt        # ordered pass table
├── 001_llvm_<Pass>.ll ...     # one file per pass
├── stage_final.ll / .s / .disasm / .mca
├── resources.json             # VGPR/SGPR/LDS/scratch/occupancy
└── viewer.html
artifacts/latest -> <name>_<ts>   # stable URL across runs
```

---

## 6. Viewer feature set (v1)
HIP-relevant panels:
- **Passes tab**: sidebar of LLVM passes with changed/unchanged badges; keyboard
  nav (`j/k`, arrows, `d/s`, `H` hide-unchanged); side-by-side before/after diff.
- **Stages tab**: LLVM IR, GCN ASM, disassembly.
- **MCA tab** (new): render `llvm-mca` summary (dispatch/port pressure, est.
  cycles/iter) alongside the asm.
- **Resources banner** (new): VGPR/SGPR/AGPR, LDS bytes, scratch, occupancy —
  the numbers that actually gate a kernel (e.g. the 255-VGPR per-thread cap and
  the resulting waves/SIMD).

---

## 7. Known risks / open questions (flag these early)
1. **`llvm-mca` on gfx1201**: AMD GPU scheduling models in upstream MCA may be
   absent/approximate. Verify first; if unusable, either (a) target a supported
   model with a disclaimer, or (b) drop MCA from v1 and keep the asm/disasm view.
2. **`-print-after-all` volume**: device compiles emit very large dumps. Rely on
   the diff/hide-unchanged UX; consider `-filter-print-funcs` to limit to the
   kernel of interest.
3. **hipcc vs raw clang/opt/llc**: `-mllvm -print-after-all` through `hipcc`
   should work, but if marker parsing is fragile, fall back to a manual
   `clang++ -x hip -S -emit-llvm` → `opt -print-after-all` → `llc` pipeline for
   finer control. Decide which is more robust during bring-up.
4. **Include resolution**: prefer `compile_commands.json`; the TOML fallback is
   for one-off files outside a CMake project.
5. **Remote viewing**: serve with `serve.py <port>` in the container, then
   port-forward / `ssh -L` to the dev box. Keep the
   no-cache server; keep the `latest/` symlink so the URL is stable.

---

## 8. Milestones (historical)
1. **M0** — repo skeleton, no-cache HTTP server, viewer generator.
2. **M1** — `hip` backend: given a kernel source (flags via
   `compile_commands.json`), produce `stage_final.ll` + `stage_final.s` +
   `resources.json`. Assert files are non-empty.
3. **M2** — per-pass dump + `parse_passes.py` for the LLVM marker format;
   generate `NNN_llvm_*.ll` + `COMPILER_PASSES.txt`.
4. **M3** — a single-`llvm`-level viewer; serve and verify the diff/stages tabs.
5. **M4** — MCA tab + resources banner (subject to §7.1).
6. **M5** — `Backend` ABC + the Triton backend (proves the abstraction).

### Verification per milestone
- Diff each generated artifact against a hand-run `hipcc ... -S` /
  `-S -emit-llvm` to confirm the tool's output matches a manual compile.
- Cross-check `resources.json` (VGPR/LDS) against an independent source for the
  same kernel (e.g. rocprof kernel metadata); the numbers should agree.

---

## 9. Pointers
- LLVM tools used: `opt`, `llc`, `llvm-mca`, `llvm-objdump` from the ROCm LLVM
  (typically `/opt/rocm/lib/llvm/bin/`).
- Compile flags for a real project come from its `compile_commands.json`
  (e.g. `cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`) or from `claudebolt.toml`;
  see `examples/conv_hip.toml`.
- Hardware limits for the resources banner live in `claudebolt/resources.py`
  (`HwLimits`); the default target is gfx1201 (RDNA4).

---

## 10. Unit tests (test-driven development)

Guidance for tests, ideally written before the implementation. Framework: `pytest`. Layout: `tests/` at repo root,
`tests/fixtures/` holds small checked-in sample inputs.

### 10.1 Two tiers — keep them separate
The tool shells out to `hipcc`/`opt`/`llvm-mca` (needs the container + a GPU
toolchain), but **most logic is pure text/data munging** and must be testable
with no GPU. Split accordingly and mark with pytest markers:

- **`unit`** (default, no GPU/toolchain): parsers, classifiers, flag resolution,
  viewer HTML generation, artifact-layout writing, MCA-output parsing. These run
  on **checked-in fixtures** (captured dump snippets) — fast, hermetic, CI-able.
- **`integration`** (`@pytest.mark.integration`, needs container + `hipcc`):
  actually compile a sample kernel and assert real artifacts appear. Skipped
  automatically when `hipcc` is absent (`shutil.which("hipcc") is None`).

Run: `pytest -m "not integration"` (dev laptop) / `pytest` (in container).

### 10.2 Fixtures to capture once (commit them)
- `fixtures/print_after_all_small.txt` — ~5 passes of real `-print-after-all`
  output from a *tiny* HIP kernel (keep it small), incl. at
  least one pass that leaves IR unchanged and one that changes it.
- `fixtures/compile_commands.json` — a trimmed real entry for
  a sample kernel (paths + `-I`/`-D`/`--offload-arch`).
- `fixtures/llvm_mca_out.txt` — a real `llvm-mca` summary (or a "no scheduling
  model" error, to test the §7.1 fallback path).
- `fixtures/kernel.s` / `fixtures/kernel.ll` — short real stage outputs.
- `fixtures/resources_meta` — a `.kd`/metadata snippet carrying VGPR/SGPR/LDS.

### 10.3 Test list by module

**`parse_passes.py` [M2]** (the highest-value / most-bug-prone unit)
- `test_splits_on_llvm_after_marker`: N `*** IR Dump After X ***` blocks →
  N pass files.
- `test_new_and_legacy_pm_markers`: both marker formats parse.
- `test_pass_ordering_and_numbering`: files numbered `001_`, `002_`, … in
  source order; `COMPILER_PASSES.txt` matches.
- `test_changed_vs_unchanged_flag`: a pass whose before==after is marked
  unchanged; a changed one is marked changed.
- `test_pass_name_and_stage_header`: each emitted file has the
  `// Pass:` / `// Order:` header the viewer expects.
- `test_malformed_dump_no_crash`: truncated/empty dump → clear error, no stack
  trace, non-zero exit.
- `test_filter_print_funcs_scope`: when kernel-scoped filtering is on, only the
  target function's IR is retained (§7.2).

**`backends/hip_llvm.py` — flag resolution [M1]** (pure unit, mock the compile)
- `test_flags_from_compile_commands`: given the fixture json, extracts the
  include dirs/defines/arch for the requested source file.
- `test_missing_entry_falls_back_to_toml`: file not in json → uses
  `claudebolt.toml`; if neither, actionable error.
- `test_injects_dump_flags`: resolved command has `--cuda-device-only` +
  `-emit-llvm`/`-S`/`-print-after-all` added, host-only flags stripped.
- `test_arch_default_gfx1201`: arch honored from config, not hard-coded.

**`backends/hip_llvm.py` — resource parsing [M4]** (pure unit)
- `test_parse_vgpr_sgpr_lds_scratch`: fixture metadata → correct
  `resources.json` fields.
- `test_occupancy_derivation`: given VGPR/LDS + the gfx1201 HW limits
  (`HwLimits` in `resources.py`), computes waves/SIMD; assert hand-computed
  expected values for a few representative VGPR/LDS combinations.

**MCA parsing [M4]** (pure unit)
- `test_parse_mca_summary`: fixture → dispatch width, port pressure, est.
  cycles/iteration.
- `test_mca_model_unavailable_banner`: the "no scheduling model" fixture →
  returns a structured "unavailable" result, not a crash (§7.1).

**`collect.py` — artifact layout [M1]** (pure unit, `tmp_path`)
- `test_writes_expected_layout`: driving a **fake Backend** (returns canned
  `RawDumps`) produces exactly the §5 tree (`raw_pass_dump.txt`,
  `NNN_*`, `stage_final.*`, `resources.json`).
- `test_latest_symlink_updates`: two runs → `artifacts/latest` points at the
  newest; older run still intact.
- `test_backend_agnostic`: same `collect.py` works for a Backend advertising
  `ir_levels=["llvm"]` and one advertising `["ttir","ttgir","llir"]` (proves the
  abstraction before the Triton port, M5).

**`viewer.py` [M3]** (pure unit)
- `test_self_contained_html`: generated `viewer.html` has no external
  `src=`/`href=` network deps.
- `test_all_passes_listed`: sidebar entry count == number of `NNN_*` files.
- `test_stage_tabs_present`: LL/ASM/disasm(/MCA) tabs rendered when those
  `stage_final.*` files exist; absent tab when file missing.
- `test_ir_level_filters_from_backend`: filter chips reflect the backend's
  `ir_levels` (one chip for HIP, four for Triton) — not hard-coded.
- `test_diff_marks_changed_passes`: unchanged passes flagged in the UI data.

**`serve.py` [M3]** (unit; use `http.client` against a threaded server on port 0)
- `test_no_store_header`: every response carries `Cache-Control: no-store`.
- `test_serves_symlinked_latest`: `GET /latest/viewer.html` resolves through the
  relative symlink and returns 200.
- `test_missing_file_404`.

**CLI / `run.sh` [M3]** (unit where possible)
- `test_cli_arg_parsing`: `--source`, `--port`, `--no-viewer`, backend select
  parse into the right options; unknown backend → clear error.

### 10.4 Integration tests (need container + hipcc) [M1/M5]
- `test_compile_sample_produces_ir_and_asm`: run the HIP backend on
  a sample kernel; assert `stage_final.ll` and `stage_final.s`
  are non-empty and contain expected tokens (e.g. `define` in `.ll`, a
  `v_wmma` mnemonic in `.s`).
- `test_resources_match_metadata`: `resources.json` VGPR/LDS agree with an
  independent source for the same kernel — the cross-check from §8
  "Verification".
- `test_pass_dump_nonempty`: `-print-after-all` on a sample kernel yields a
  parseable multi-pass dump end-to-end (collect → parse → N>1 pass files).
- `test_triton_backend_parity`: the Triton backend reproduces the expected
  pass count on its sample kernel (guards refactors).

### 10.5 TDD workflow guidance
- Each milestone: **red** (write the §10.3 tests for that module against a
  fixture) → **green** (implement until they pass) → **refactor**.
- Golden-file tests (viewer HTML, parsed pass files) should compare structure /
  key invariants, **not** exact bytes, so cosmetic template tweaks don't
  spuriously fail. Provide a `--update-goldens` escape hatch for intentional
  changes.
- Keep fixtures tiny and real (captured from actual tool output once), so unit
  tests need neither a GPU nor multi-MB dumps.

---

## 11. v2 Architecture: NVIDIA Frontends, SASS Analysis & Static Web Viewer

The v2 extension keeps the exact two-half architecture (toolchain collection vs.
pure-stdlib analysis/viewer/web) while adding offline NVIDIA GPU-less support:

- **New backends** (all lazily registered in `claudebolt/backends/__init__.py`):
  - `cutile` (`backends/cutile.py`): captures cuTile's 11 `_transform_ir` passes
    plus `LowerToTileIR`, runs `tileiras --lineinfo --remarks=all`.
  - `cute` (`backends/cute_dsl.py`): release `nvidia-cutlass-dsl` wheels
    suppress C++ `PassManager.enable_ir_printing()`, so the shim steps a cloned
    `ir.Module` through the expanded pass list while running untouched
    `orig_compile` on the real module for bit-identical `.ptx` / `.cubin`.
  - `triton-tileir` (`backends/triton.py`): runs with `ENABLE_TILE=1` via
    `$CLAUDEBOLT_TRITON_PYTHON`. Standard `triton` also supports NVIDIA SASS.
- **Vendor-deterministic SASS & resources** (`sass.py`, `resources.py`,
  `backends/nvidia_tools.py`):
  - Ports Triton's MIT `disasm.py` `parseCtrl` verbatim (`stall`, `yld`,
    `wrtdb`, `readb`, `watdb`); stores `lo64`/`hi64` as 16-digit hex strings to
    avoid JS IEEE-754 precision loss above bit 53. No speculative encoding bits,
    custom operand DAGs, or fabricated pre-RA `ptxas` traces.
  - Because `nvdisasm -plr` silently ignores `-g`, `-gi`, and `-gp`,
    `nvidia_tools.analyze_cubin()` runs four separate `nvdisasm` commands
    (`-c -gi -gp -hex`, `-c -plr -lrm=narrow`, `-c -bbcfg -poff`,
    `--emit-json --annotate`) plus `cuobjdump -res-usage`, joining by
    `(function, pc)`.
  - Production CUDA 13.5 `tileiras` removed `--print-before-all` and added
    `--remarks=all --remark-format=yaml`. Older `13.1`/`13.2` wheels still accept
    `--print-before-all` but empirically emit only the host-side callback LLVM
    module (`@__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE`), so `--debug-tileiras` is
    opt-in and non-fatal.
- **Region markers** (`debuginfo.py`, `sass.py`): custom AST compilers in cuTile
  and Triton reject Python context managers (`with mca.analysis:`). Instead,
  comment markers (`# CLAUDEBOLT-BEGIN <name>` / `# CLAUDEBOLT-END <name>`, plus
  `# LLVM-MCA-BEGIN`/`-END` aliases) propagate via debug info (`#loc` → `.loc`
  → `nvdisasm -gi`) into `sass.json` `regions` with exact enclosing-BB coverage
  (`total = attributed + line0 + other`).
- **Single-source-of-truth viewer & GitHub Pages** (`viewer.py`, `web.py`):
  - `viewer.py` introduces `ArtifactStore` (`Inline` / `HttpStore` / `ZipStore`)
    and `bootViewer(model, store)`.
  - `web.py` reuses `viewer._CSS`, `viewer._JS`, and `render_app_body()` verbatim
    to build `docs/` (`index.html`, `.nojekyll`, `runs/manifest.json`) and
    export portable pruned `.zip` bundles decoded client-side via browser-native
    `DecompressionStream('deflate-raw')`. Blog posts embed runs with
    `?run=<slug>&tab=<tab>&embed=1`.
- **Verification** (`scripts/audit_run.py`): cross-checks `resources.json` vs
  raw `cuobjdump -res-usage`, `sass.json` vs `nvdisasm --emit-json`, exact BB
  coverage sums, correlation index bounds, and zero external URLs in
  `viewer.html`. See [`guides/Architecture.md`](guides/Architecture.md) and
  [`guides/NvidiaBackends.md`](guides/NvidiaBackends.md).
