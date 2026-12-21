## Summary

Describe what changed and why.

## Checklist

- [ ] `make check` passes (unit tests + `docs/index.html` zero-CDN and JS syntax check)
- [ ] Pure Python stdlib only in `claudebolt/` (no third-party or toolchain imports in analysis/viewer/web modules)
- [ ] If adding/modifying a parser or backend: checked-in real tool fixture + unit tests under `tests/`
- [ ] If modifying NVIDIA/backend collection: `python3 scripts/audit_run.py --strict <run_dir>` passes
- [ ] Relevant docs updated (`README.md`, `DESIGN.md`, `AGENTS.md`, or `guides/`)
