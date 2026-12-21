# Contributing to claudebolt

Thanks for contributing! `claudebolt` is a pure-stdlib Python tool and zero-CDN
browser viewer for exploring GPU compiler pipelines (AMD HIP/Triton and NVIDIA
cuTile/CuTe-DSL/Triton-TileIR).

## Quickstart dev loop

```bash
make install      # editable install with pytest (`pip install -e '.[test]'`)
make test         # fast hermetic unit tests (no GPU or compiler required)
make check        # unit tests + docs/index.html zero-CDN & JS syntax checks
make serve-web    # preview docs/ at http://localhost:8090
```

Run `make help` to see all targets. For real compiler integration tests:

```bash
./dev.sh pytest -q      # ROCm / HIP container
./triton.sh pytest -q   # ROCm + Triton container
./cuda.sh pytest -q     # NVIDIA CUDA 13.5 container (offline, no GPU needed)
```

## Architecture rules (do not break)

1. **Two enforced halves** — *collection* (needs a compiler/SDK) and
   *analysis + viewer + web* (pure Python stdlib, zero toolchain imports).
   `viewer.py`, `web.py`, `sass.py`, `resources.py`, `debuginfo.py`,
   `collect.py`, and `parse_passes.py` must never import `triton`, `cuda`,
   `cuda.tile`, or `cutlass`. `test_analysis_does_not_import_triton` enforces this.
2. **Zero runtime dependencies** — keep `dependencies = []` in `pyproject.toml`.
   Generated `viewer.html` and `docs/index.html` must have zero external URLs and
   must not contain the substring `cdn`.
3. **Single-source-of-truth viewer** — `claudebolt/web.py` reuses
   `viewer._CSS`, `viewer._JS`, and `viewer.render_app_body()` verbatim. Keep
   `viewer.render_html()` emitting exactly 2 `</script>` tags.
4. **Vendor-deterministic analysis only** — never fabricate pre-RA `ptxas`
   traces, undocumented SASS encoding bits, or hand-rolled operand RAW/WAW/WAR
   DAGs. Decode only Triton's MIT `parseCtrl` fields and official vendor tool
   outputs (`nvdisasm`, `cuobjdump`, `ptxas`, `tileiras`, `llvm-mca`,
   `llvm-objdump`, assertions `llc`).

## Testing & fixture discipline

- **Unit tests** (default, `pytest -q -m "not integration"`): run on checked-in
  real tool output under `tests/fixtures/`. Capture a small real dump when
  adding a parser or backend — do not write parser branches without a fixture.
- **Integration tests** (`@pytest.mark.integration`): compile real example
  kernels under `examples/` and auto-skip when their toolchain is missing.
- **Cross-tool audit**: for any NVIDIA or backend collection change, run:
  ```bash
  python3 scripts/audit_run.py --strict artifacts/<run>
  ```
  This verifies `resources.json` against raw `cuobjdump -res-usage`,
  `sass.json` against `nvdisasm --emit-json`, exact BB coverage sums for marked
  regions, correlation index bounds, and self-contained HTML.

## Code & documentation style

- Python 3.11+, 4-space indentation, target line width 100 (`[tool.ruff]` in
  `pyproject.toml`). Follow `.editorconfig`.
- Place imports at the top of files unless lazy import is required (such as
  backend registration in `claudebolt/backends/__init__.py`).
- Write concise comments explaining *why* (hardware rules, tool quirks, invariants)
  rather than restating what the next line does.
- Keep `docs/` strictly for the static GitHub Pages web bundle (`index.html`,
  `.nojekyll`, `runs/`). Put contributor markdown guides in `guides/`.

## Further reading

- [`guides/Architecture.md`](guides/Architecture.md) — module map, data flow, and artifact schemas
- [`guides/AddingABackend.md`](guides/AddingABackend.md) — step-by-step guide to adding a compiler/DSL backend
- [`guides/NvidiaBackends.md`](guides/NvidiaBackends.md) — cuTile, CuTe-DSL, Triton-TileIR, markers, and tool quirks
- [`DESIGN.md`](DESIGN.md) — v1 design record and v2 NVIDIA/web architecture summary
- [`AGENTS.md`](AGENTS.md) — concise invariants and commands for automated agents
