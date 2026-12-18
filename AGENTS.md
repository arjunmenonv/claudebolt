# AGENTS.md — claudebolt

Godbolt-style IR/assembly explorer for GPU kernels. Point it at a kernel source; it compiles, captures every compiler pass, final GCN assembly, register/occupancy figures, and `llvm-mca` timings, then writes a self-contained `viewer.html`. Design rationale in `DESIGN.md`; usage in `README.md`.

## Architecture (do not break)

- **Two enforced halves**: *collection* (needs the toolchain) and *analysis + viewer* (needs neither ROCm nor Triton). They are joined only by the `RawDumps` contract (`backends/base.py`) and the on-disk artifact layout.
- `viewer.py`, `collect.py`, and `parse_passes.py` import **no** backend and **no** toolchain. A run collected on a GPU box must regenerate its viewer on a laptop. `test_analysis_does_not_import_triton` guards this — keep it passing.
- Adding a compiler = one new `Backend` subclass in `backends/`, registered (lazy import) in `backends/__init__.py`. Nothing downstream changes.
- Backends: `hip` (hipcc/C++) and `triton`. Both Triton-like DSLs (cuTile, CuTe) should copy `backends/triton.py`: run the user's Python in a subprocess with dump switches on, then read IR back from a private cache.

## Environment

- `./dev.sh <cmd>` runs a command in a ROCm container (default image: a ROCm + Composable Kernel image) for the `hip` backend; it mounts the repo into the container and hands file ownership back to the host user on exit. Container name, image and mount paths are overridable via `CLAUDEBOLT_*` environment variables (see the script header).
- `./triton.sh <cmd>` is a preset over `dev.sh` using a `rocm/pytorch` container (torch + Triton) for the `triton` backend.
- Default arch is `gfx1201` (RDNA4). The occupancy model in `resources.py` is a documented approximation of the RDNA wavefront/VGPR/SGPR/LDS allocation rules: per-WGP budgets (4 SIMDs, 1536 VGPRs/SIMD, 16-register VGPR/SGPR allocation granule, 512 B LDS granule, 128 KiB LDS, 16 waves/SIMD, wave32), with a workgroup mapped to one WGP. It is a static estimate, not a measured value; keep the limits in `HwLimits` in sync with that documentation.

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
pip install -e '.[test]'         # installs pytest (the `test` extra in pyproject.toml)
./dev.sh pytest -q               # full suite, ROCm container
./triton.sh pytest -q            # full suite, Triton container
pytest -q -m "not integration"   # host, no toolchain (fakes the compiler)
```

- Unit tests need no GPU/compiler and cover parsers, classifiers, flag resolution, resource/occupancy maths, viewer generation, and both backends' cache/dump handling.
- Only `integration`-marked tests shell out to a real `hipcc`/Triton.
- Discipline for new backends: capture one real per-pass dump as a fixture and unit-test the classifier against it (as `tests/test_parse_passes.py` does). Do not add a code path you cannot test against real output.
- `scripts/amdgpu_asm_stats.py` is a standalone static asm-stats tool (it accepts a run directory, a raw `stage_final.s`, or an `mca.json`, and is independent of the collection pipeline).
