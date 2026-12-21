# AGENTS.md — claudebolt

Godbolt-style IR/assembly explorer for **AMD (HIP, Triton)** and **NVIDIA
(Triton, cuTile, CuTe-DSL, Triton-TileIR)** GPU kernels. Point it at a kernel
source; it compiles (offline with no GPU for NVIDIA DSLs), captures compiler
passes, GCN/PTX/SASS/TileIR stages, register/occupancy figures, SASS control
bits, BB CFGs, liveness, remarks, and AMD `llvm-mca`/scheduler data, then writes
a self-contained `viewer.html` (and optionally a static GitHub Pages bundle in
`docs/`).

See [`README.md`](README.md), [`CONTRIBUTING.md`](CONTRIBUTING.md),
[`guides/Architecture.md`](guides/Architecture.md),
[`guides/AddingABackend.md`](guides/AddingABackend.md),
[`guides/NvidiaBackends.md`](guides/NvidiaBackends.md), and
[`DESIGN.md`](DESIGN.md).

## Quick commands

```bash
make test                                              # hermetic unit tests (no GPU/toolchain)
make check                                             # unit tests + docs/index.html zero-CDN & JS syntax
make test-cuda                                         # full suite in CUDA 13.5 container (./cuda.sh)
make serve-web                                         # preview docs/ at http://localhost:8090
python3 scripts/audit_run.py --strict artifacts/<run>  # cross-tool consistency check on real runs
```

## Style & workflow guidelines

- Pure Python stdlib only in `claudebolt/` (`dependencies = []`). Follow `.editorconfig` and `[tool.ruff]` (`line-length = 100`, Python 3.11+).
- Place imports at the top of files unless lazy import is required (backend registry in `backends/__init__.py`).
- Keep comments concise and focused on *why* (hardware rules, vendor-tool quirks, invariants), not restating obvious code.
- Never bypass tests or `scripts/audit_run.py --strict`. Capture real tool output under `tests/fixtures/` when adding/changing parsers or backends.
- Keep `docs/` strictly for the static GitHub Pages web root (`index.html`, `.nojekyll`, `runs/`). Put contributor markdown guides in `guides/`.

## Architecture (do not break)

- **Two enforced halves**: *collection* (needs the toolchain) and *analysis + viewer* (needs neither ROCm nor Triton). They are joined only by the `RawDumps` contract (`backends/base.py`) and the on-disk artifact layout.
- `viewer.py`, `web.py`, `sass.py`, `resources.py`, `debuginfo.py`, `collect.py`, and `parse_passes.py` are pure Python stdlib and import **no** backend and **no** toolchain (`triton`, `cuda`, `cuda.tile`, `cutlass`). A run collected on a GPU box (or offline container) must regenerate its viewer on a laptop. `test_analysis_does_not_import_triton` guards this — keep it passing.
- Adding a compiler = one new `Backend` subclass in `backends/`, registered (lazy import) in `backends/__init__.py`. Nothing downstream changes.
- Backends (5): `hip`, `triton`, `cutile`, `cute`, and `triton-tileir`. Python DSL backends run the user's script in a subprocess with dump switches/shims and read IR/cubin back from a private temp directory.

## Environment

- `./dev.sh <cmd>` runs a command in a ROCm container (default image: a ROCm + Composable Kernel image) for the `hip` backend; it mounts the repo into the container and hands file ownership back to the host user on exit. Container name, image and mount paths are overridable via `CLAUDEBOLT_*` environment variables (see the script header).
- `./triton.sh <cmd>` is a preset over `dev.sh` using a `rocm/pytorch` (torch + Triton) container for the AMD `triton` backend.
- `./cuda.sh <cmd>` is a preset over `dev.sh` using `torch-ngc2611` (CUDA 13.5, `cuda-tile`, `nvidia-cutlass-dsl`, isolated `/usr/local/bin/python-triton-tileir`) for offline GPU-less NVIDIA compilation. It auto-detects the container's `/workspace` mount instead of hardcoding a host path.
- Default AMD arch is `gfx1201` (RDNA4). The occupancy model in `resources.py` is a documented approximation of the RDNA wavefront/VGPR/SGPR/LDS allocation rules: per-WGP budgets (4 SIMDs, 1536 VGPRs/SIMD, 16-register VGPR/SGPR allocation granule, 512 B LDS granule, 128 KiB LDS, 16 waves/SIMD, wave32), with a workgroup mapped to one WGP. It is a static estimate, not a measured value; keep the limits in `HwLimits` in sync with that documentation.

## Key facts

- **Match the deployed binary**: analyze the full/slim TU, not a standalone single-kernel file — inlining/SROA decisions differ.
- **Only hardware-relevant pass bodies are saved** by default (~1,800 passes; ~1,357 skipped). They stay listed in `COMPILER_PASSES.txt` marked `(body not saved)`. Pass `--all-phases` to keep everything.
- **`--module-scope`** is required for IR-level source correlation inside the pass diff — function-scope printing omits the `!DILocation` table. Makes dumps much larger. The Source and Correlate tabs work either way.
- **Large runs must be served over HTTP** (`python3 -m claudebolt.serve 8089`): past ~8 MB of pass text the viewer stops inlining bodies and fetches them same-origin, which `file://` blocks. Small runs open directly over `file://`.
- **Correlation** uses `-gline-tables-only` (IR `!dbg`/`!DILocation`; GCN DWARF `.loc`). It is anchored on the source line: `correlation.json` carries the forward `map` (source → IR/GCN) plus interned reverse indices (`keys`, `ll_index`, `s_index`) so the Correlate tab pivots in all directions from a click in *any* pane. Those reverse indices only exist in runs collected *after* that feature landed; older runs degrade to forward-only.
- **Templated kernels**: a conv kernel emits ~320 instantiations. Slice with `--keep <fragment>` at collect time or `python3 -m claudebolt.prune <run> --keep <fragment>` after (matches the demangled name, rewrites artifacts in place, no recompile).
- **MCA region markers**: `asm volatile("# LLVM-MCA-BEGIN name")` / `... -END name`. Compile to assembly comments that survive optimization; multiple/nested named regions are supported. Each marked region is analysed independently — the first is the primary result and the rest ride under `regions`, with a region selector in the MCA tab. Without markers, MCA auto-selects the largest back-edge loop (yellow banner).
- **`llvm-mca` AMDGPU support is the biggest risk**: every failure returns a structured `{"available": False, "reason": ...}`, never an exception.
- **Machine-scheduler tab** (`scheduler.py`, opt-in `--debug-machine-scheduler`): re-runs `llc -debug-only=machine-scheduler` over the run's `stage_final.ll` and parses the SU-DAG / final schedule / decision log for the `# LLVM-MCA-BEGIN`-marked mainloop into `scheduler.json`. **Needs an assertions-enabled `llc`** (`$CLAUDEBOLT_SCHED_LLC`, `--sched-llc`, or PATH); the release ROCm `llc` has no `-debug-only`, which is detected as an empty trace and reported as `{"available": False, ...}` — collection never aborts a run. The GCN scheduler reschedules each region over several stages, so `scope_regions` keeps the **last** occurrence per `(kernel, bb)` (the final schedule). The trace prints *relative* source paths while `correlation.json` is keyed by DWARF-resolved *absolute* paths, so `build_artifact` resolves SU locs by `(basename, line)` suffix-match against the correlation keys — that join must stay exact or the click-to-Correlate pivot (`su_index`) breaks. The parser streams `llc`'s stderr line-by-line (the trace is ~37 MB; never buffer it to disk). Pre-RA SU opcodes are **not** comparable to final asm (waitcnt/delay/RA come later); `verify_schedule` instead compares the debug `llc`'s *own* final asm to the shipped `stage_final.s` mainloop (~0.93 on the reference kernel) as the trust gate. Fixture: `tests/fixtures/sched_trace_mainloop.txt` is a real 2-region slice; tests are pure-stdlib.

## Testing

```bash
make install                     # pip install -e '.[test]'
./dev.sh pytest -q               # full suite, ROCm container
./triton.sh pytest -q            # full suite, Triton container
./cuda.sh pytest -q              # full suite, CUDA 13.5 container (offline)
make check                       # host unit tests + docs/index.html zero-CDN & JS syntax check
```

- Unit tests need no GPU/compiler and cover parsers, classifiers, flag resolution, resource/occupancy maths, viewer generation, and both backends' cache/dump handling.
- Only `integration`-marked tests shell out to a real `hipcc`/Triton.
- Discipline for new backends: capture one real per-pass dump as a fixture and unit-test the classifier against it (as `tests/test_parse_passes.py` does). Do not add a code path you cannot test against real output.
- **NVIDIA SASS & Resource Rules**:
  - Control-bit decoding in `sass.py` ports Triton's MIT `disasm.py` `parseCtrl` verbatim (`stall`, `yld`, `wrtdb`, `readb`, `watdb`) — do **not** add speculative/undocumented bits, custom operand RAW/WAW/WAR DAGs, or fabricated pre-RA `ptxas` traces. Store 64-bit encodings (`lo64`/`hi64`) as hex strings to prevent JS IEEE-754 precision loss.
  - `nvdisasm --print-life-ranges` (`-plr`) silently ignores `-g`, `-gi`, and `-gp`, so `backends/nvidia_tools.py` runs `-c -gi -gp -hex` and `-c -plr -lrm=narrow` separately and joins by `(function, pc)`.
  - `claudebolt` uses a single production `tileiras` binary (`--remarks=all --remark-format=yaml` → `remarks.json`). Older `tileiras` (`13.1`/`13.2`) `--print-before-all` emits only the host-side callback LLVM module, and `13.3`–`13.5` removed/don't support it, so the old `tileiras-debug` binary and flag were removed. Rely on `stage_final.tileir`, `remarks.json`, and `nvdisasm`/`cuobjdump` SASS analysis.
  - Comment region markers (`# CLAUDEBOLT-BEGIN <name>` / `# CLAUDEBOLT-END <name>`, plus `# LLVM-MCA-BEGIN`/`-END` aliases) propagate through debug info (`#loc` → `.loc` → `nvdisasm -gi`) into `sass.json` `regions` with exact enclosing-BB coverage (`total = attributed + line0 + other`).
  - `viewer.py` and `web.py` share a single source of truth (`_CSS`, `_JS`, `render_app_body`, `bootViewer(model, store)`). Keep generated HTML free of external URLs and the substring `cdn`, and keep `viewer.render_html()` emitting exactly 2 `</script>` tags.
- **Verification**: run `python3 scripts/audit_run.py --strict <run_dir>` on every real kernel run (`cuobjdump -res-usage`, `nvdisasm --emit-json`, BB coverage sums, correlation bounds, self-contained HTML).
- `scripts/amdgpu_asm_stats.py` is a standalone static asm-stats tool (it accepts a run directory, a raw `stage_final.s`, or an `mca.json`, and is independent of the collection pipeline).
