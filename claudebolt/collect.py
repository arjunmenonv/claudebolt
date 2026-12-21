"""Drive a `Backend` and write the on-disk artifact layout (DESIGN.md §5).

    artifacts/<name>_<ts>/
    ├── raw_pass_dump.txt
    ├── compile_log.txt
    ├── COMPILER_PASSES.txt
    ├── 001_llvm_<Pass>.ll ...
    ├── stage_final.ll / .s / .disasm / .mca
    ├── sources/<hash>_<name>       copies of the sources the debug info names
    ├── sources.json
    ├── resources.json
    ├── run.json
    └── viewer.html
    artifacts/latest -> <name>_<ts>

Nothing in here knows about hipcc, Triton or MLIR — it only consumes the
`RawDumps` contract, which is what makes adding a backend a self-contained task.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import debuginfo, parse_passes, pipeline
from .backends.base import Backend, ClaudeboltError, Opts, RawDumps

#: file extension -> human label for the viewer's Stages tab
STAGE_LABELS = {
    "ll": "LLVM IR",
    "s": "GCN ASM",
    "disasm": "Disassembly",
    "mca": "llvm-mca",
    "ttir": "TTIR",
    "cutile": "CuTile IR",
    "cute": "CuTe MLIR",
    "nv_tileaa": "nv_tileaa",
    "nv_tileas": "nv_tileas",
    "ttgir": "TTGIR",
    "tileir": "TileIR",
    "llir": "LLIR",
    "ptx": "PTX",
    "sass": "SASS",
}

#: preferred left-to-right order of the Stages tab
STAGE_ORDER = [
    "ttir",
    "cutile",
    "cute",
    "tileir",
    "nv_tileaa",
    "nv_tileas",
    "ttgir",
    "llir",
    "ll",
    "s",
    "ptx",
    "sass",
    "disasm",
    "mca",
]


@dataclass
class RunResult:
    """Where a run landed and what it produced."""

    run_dir: Path
    latest: Path
    passes: list[parse_passes.PassEntry] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)
    dumps: RawDumps | None = None
    viewer: Path | None = None

    def summary(self) -> str:
        return (
            f"{len(self.passes)} passes, "
            f"stages: {', '.join(self.stages) or 'none'} -> {self.run_dir}"
        )


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def update_latest_symlink(artifacts_root: Path, run_dir: Path) -> Path:
    """Point ``artifacts/latest`` at `run_dir` using a *relative* link.

    The link has to be relative so the no-cache HTTP server (which is rooted at
    `artifacts/`) can follow it.
    """
    latest = Path(artifacts_root) / "latest"
    if latest.is_symlink() or latest.is_file():
        # a symlink (possibly dangling) or a stray file is ours to replace
        latest.unlink()
    elif latest.exists():
        # a real directory named "latest" is not - clobbering it would be surprising
        raise ClaudeboltError(f"{latest} exists and is not a symlink; refusing to replace it")
    latest.symlink_to(Path(run_dir).name)
    return latest


def sort_stages(exts: list[str]) -> list[str]:
    return sorted(exts, key=lambda e: (STAGE_ORDER.index(e) if e in STAGE_ORDER else 99, e))


def _safe_run_name(kernel_name: str) -> str:
    import hashlib
    import re

    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", kernel_name).strip("_.") or "kernel"
    if len(safe) > 120:
        digest = hashlib.sha1(kernel_name.encode()).hexdigest()[:8]
        safe = f"{safe[:111]}_{digest}"
    return f"{safe}_{_timestamp()}"


def write_artifacts(
    dumps: RawDumps,
    artifacts_root: Path | str,
    run_name: str | None = None,
    make_viewer: bool = True,
    body_phases: Collection[str] | None = pipeline.HARDWARE_PHASES,
) -> RunResult:
    """Write one `RawDumps` bundle out as a complete artifact directory.

    By default only the hardware-relevant phases keep their IR bodies; the
    frontend and middle-end passes are still listed in ``COMPILER_PASSES.txt``
    but cost nothing on disk.  Pass ``body_phases=None`` to keep everything.
    """
    artifacts_root = Path(artifacts_root)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    name = run_name or _safe_run_name(dumps.kernel_name)
    run_dir = artifacts_root / name
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "raw_pass_dump.txt").write_text(dumps.raw_pass_dump or "")
    (run_dir / "compile_log.txt").write_text(dumps.compile_log or "")

    entries: list[parse_passes.PassEntry] = []
    if dumps.raw_pass_dump.strip():
        try:
            entries = parse_passes.split_dump(
                dumps.raw_pass_dump,
                run_dir,
                fmt=dumps.pass_dump_format,
                kernel_name=dumps.kernel_name,
                level_ext=dumps.level_ext or None,
                filter_func=dumps.meta.get("filter_func"),
                classify_levels=dumps.level_classifier,
                body_phases=body_phases,
            )
        except ClaudeboltError as exc:
            (run_dir / "COMPILER_PASSES.txt").write_text(
                f"Compiler Passes for: {dumps.kernel_name}\n\nno passes parsed: {exc}\n"
            )
    else:
        (run_dir / "COMPILER_PASSES.txt").write_text(
            f"Compiler Passes for: {dumps.kernel_name}\n\nno per-pass dump was collected\n"
        )

    for ext, content in dumps.stages.items():
        (run_dir / f"stage_final.{ext}").write_text(content)

    ptx_text = dumps.stages.get("ptx", "")
    sass_text = dumps.stages.get("sass", "")
    mlir_text = dumps.stages.get("tileir") or dumps.stages.get("cute", "")
    mlir_ext = "tileir" if dumps.stages.get("tileir") else "cute"
    mlir_label = "TileIR" if dumps.stages.get("tileir") else "CuTe MLIR"
    index_kwargs: dict[str, Any] = {}
    corr_kwargs: dict[str, Any] = {}
    if sass_text or ptx_text or mlir_text:
        index_kwargs = {
            "ptx_text": ptx_text,
            "sass_text": sass_text,
            "mlir_text": mlir_text,
        }
        corr_kwargs = {
            "ptx_text": ptx_text,
            "sass_text": sass_text,
            "mlir_text": mlir_text,
            "mlir_ext": mlir_ext,
            "mlir_label": mlir_label,
        }

    index = debuginfo.build_source_index(
        ir_text=dumps.stages.get("ll", ""),
        asm_text=dumps.stages.get("s", ""),
        out_dir=run_dir,
        search_roots=[Path(p) for p in dumps.meta.get("source_roots", [])],
        base_dir=dumps.meta.get("base_dir"),
        **index_kwargs,
    )
    (run_dir / "sources.json").write_text(json.dumps(index.to_dict(), indent=2) + "\n")

    # source -> IR -> assembly correlation, built once here rather than in the
    # browser: the artifacts it reads are tens of megabytes
    correlation = debuginfo.build_correlation(
        ir_text=dumps.stages.get("ll", ""),
        asm_text=dumps.stages.get("s", ""),
        base_dir=dumps.meta.get("base_dir"),
        **corr_kwargs,
    )
    (run_dir / "correlation.json").write_text(json.dumps(correlation) + "\n")

    (run_dir / "resources.json").write_text(json.dumps(dumps.resources or {}, indent=2) + "\n")
    if dumps.mca is not None:
        (run_dir / "mca.json").write_text(json.dumps(dumps.mca, indent=2) + "\n")
    if dumps.sass is not None:
        (run_dir / "sass.json").write_text(json.dumps(dumps.sass, indent=2) + "\n")
    if dumps.remarks is not None:
        (run_dir / "remarks.json").write_text(json.dumps(dumps.remarks, indent=2) + "\n")

    stages = sort_stages(list(dumps.stages))
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "backend": dumps.backend,
                "kernel_name": dumps.kernel_name,
                "ir_levels": dumps.ir_levels,
                "pass_dump_format": dumps.pass_dump_format,
                "level_ext": dumps.level_ext,
                "stages": stages,
                "n_passes": len(entries),
                "timestamp": _timestamp(),
                "meta": dumps.meta,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )

    latest = update_latest_symlink(artifacts_root, run_dir)
    result = RunResult(run_dir=run_dir, latest=latest, passes=entries, stages=stages, dumps=dumps)

    if make_viewer:
        from . import viewer

        result.viewer = viewer.generate(run_dir)
    return result


def run(
    backend: Backend,
    opts: Opts,
    artifacts_root: Path | str = "artifacts",
    run_name: str | None = None,
    make_viewer: bool = True,
    body_phases: Collection[str] | None = pipeline.HARDWARE_PHASES,
) -> RunResult:
    """Collect with `backend` and write the artifact layout."""
    dumps = backend.collect(opts)
    if opts.filter_funcs:
        dumps.meta.setdefault("filter_func", opts.filter_funcs)
    return write_artifacts(
        dumps,
        artifacts_root,
        run_name=run_name,
        make_viewer=make_viewer,
        body_phases=body_phases,
    )


def load_run(run_dir: Path | str) -> dict[str, Any]:
    """Read back the metadata a run wrote (used by the viewer and tests)."""
    run_dir = Path(run_dir)
    path = run_dir / "run.json"
    if not path.is_file():
        raise ClaudeboltError(f"{run_dir} is not a claudebolt run directory (no run.json)")
    data = json.loads(path.read_text())
    res = run_dir / "resources.json"
    data["resources"] = json.loads(res.read_text()) if res.is_file() else {}
    mca = run_dir / "mca.json"
    data["mca"] = json.loads(mca.read_text()) if mca.is_file() else None
    sass = run_dir / "sass.json"
    data["sass"] = json.loads(sass.read_text()) if sass.is_file() else None
    remarks = run_dir / "remarks.json"
    data["remarks"] = json.loads(remarks.read_text()) if remarks.is_file() else None
    return data


def resolve_artifacts_root(explicit: str | os.PathLike | None = None) -> Path:
    """`--artifacts` if given, else ``$CLAUDEBOLT_ARTIFACTS``, else ``./artifacts``."""
    if explicit:
        return Path(explicit)
    env = os.environ.get("CLAUDEBOLT_ARTIFACTS")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "artifacts"
