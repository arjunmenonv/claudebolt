# Adding a Backend

Adding a new GPU compiler or DSL to `claudebolt` requires implementing one
`Backend` subclass and registering it lazily. Nothing in `collect.py`,
`viewer.py`, `web.py`, or `serve.py` needs to know how the compiler runs.

## Checklist

1. **Create `claudebolt/backends/<name>.py`** subclassing `Backend` from
   `claudebolt/backends/base.py`:
   - Set class attributes: `name`, `ir_levels`, `level_ext`, `pass_dump_format`
     (`"llvm"`, `"mlir"`, or `"mixed"`).
   - Implement `collect(self, opts: Opts) -> RawDumps`.
   - For Python-driven JIT DSLs, follow the subprocess pattern in
     `backends/triton.py`, `backends/cutile.py`, or `backends/cute_dsl.py`:
     run the user's script in a subprocess with dump hooks and a private temp
     directory, then read IR/cubin/PTX back out. Never import the DSL package at
     module top level in `claudebolt`.
   - For NVIDIA targets, reuse `claudebolt/backends/nvidia_tools.py`
     (`analyze_cubin`, `run_tileiras_remarks`) instead of shelling out to
     `nvdisasm`/`cuobjdump` directly.

2. **Register lazily in `claudebolt/backends/__init__.py`**:
   - Add `"<name>": ("claudebolt.backends.<module>", "<ClassName>")` to `_REGISTRY`.
   - Update `tests/test_cli.py::test_backend_registry_lists_all_backends`.

3. **Add pass/stage metadata (only if introducing new IR levels or stage extensions)**:
   - `claudebolt/parse_passes.py`: `DEFAULT_LEVEL_EXT`
   - `claudebolt/pipeline.py`: `_LEVEL_PHASE` (and `classify()` rules if needed)
   - `claudebolt/collect.py`: `STAGE_LABELS` and `STAGE_ORDER`
   - `claudebolt/viewer.py`: `LEVEL_LABELS` and chip border color CSS (`.chip.lv-<level>.on`)

4. **Handle source correlation & resources**:
   - Ensure debug line info flags are enabled by default (`-gline-tables-only`,
     `--generate-line-info`, `--lineinfo`).
   - Populate `RawDumps.resources` (`vendor: "amd"` or `"nvidia"`),
     `RawDumps.sass` (for NVIDIA), and `RawDumps.remarks` (when available).
   - Support `# CLAUDEBOLT-BEGIN <name>` / `# CLAUDEBOLT-END <name>` comment
     markers (parsed automatically by `debuginfo.parse_source_regions`).

5. **Capture real fixtures & write tests**:
   - Save a small real pass dump and stage/disasm snippet under `tests/fixtures/`.
   - Add unit tests `tests/test_<name>_backend.py` (no GPU/SDK required; mock the
     subprocess runner).
   - Add an `@pytest.mark.integration` test (skipping cleanly when the toolchain
     is absent) that compiles a small script under `examples/` and runs
     `python3 scripts/audit_run.py --strict <run_dir>`.
   - Add a row to the Feature Support Matrix in `README.md` and an entry in
     `examples/README.md`.

6. **Verify**:
   ```bash
   make check
   python3 scripts/audit_run.py --strict artifacts/<your_run>
   ```
