"""Backend abstraction — the extensibility contract (DESIGN.md 5).

A backend knows how to drive one compiler toolchain and hand back a `RawDumps`
bundle.  Everything downstream (`collect.py`, `parse_passes.py`, `viewer.py`)
is backend-agnostic and only consumes `RawDumps` plus the on-disk artifact
layout it produces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ClaudeboltError(RuntimeError):
    """User-facing error: printed as a clear message, never a stack trace."""


@dataclass
class Opts:
    """Options handed to a backend's `collect()`.

    Only `source` is mandatory; everything else is either resolved from the
    target project (``compile_commands.json`` / ``claudebolt.toml``) or
    defaulted by the backend.
    """

    source: Path
    arch: str | None = None
    std: str | None = None
    opt_level: str | None = None
    include_dirs: list[str] = field(default_factory=list)
    defines: list[str] = field(default_factory=list)
    extra_flags: list[str] = field(default_factory=list)
    compile_commands: Path | None = None
    project_config: Path | None = None
    filter_funcs: str | None = None
    keep: list[str] = field(default_factory=list)
    kernel_name: str | None = None
    run_mca: bool = True
    run_disasm: bool = True
    run_passes: bool = True
    timeout: int = 900
    backend_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source = Path(self.source)
        if self.compile_commands is not None:
            self.compile_commands = Path(self.compile_commands)
        if self.project_config is not None:
            self.project_config = Path(self.project_config)


@dataclass
class RawDumps:
    """Everything a backend produces for one analysis run.

    Attributes
    ----------
    backend:
        Backend `name` (e.g. ``"hip"``).
    ir_levels:
        Ordered IR levels this backend emits, e.g. ``["llvm", "mir"]`` or
        ``["ttir", "ttgir", "llir"]``.  Drives the viewer's filter chips.
    pass_dump_format:
        Which marker dialect `parse_passes` should use: ``"llvm"``, ``"mlir"``,
        or ``"mixed"`` (an MLIR pipeline followed by LLVM's, as Triton emits).
    raw_pass_dump:
        Raw compiler stderr from ``-print-after-all`` (or the MLIR equivalent).
    stages:
        Final-stage artifacts keyed by file extension, e.g.
        ``{"ll": "...", "s": "...", "disasm": "...", "mca": "..."}``.
    resources:
        Register/LDS/occupancy dict, serialised to ``resources.json``.
    mca:
        Structured `llvm-mca` result (see `claudebolt.mca`), or ``None``.
    sass:
        Structured SASS analysis dict, serialised to ``sass.json``, or ``None``.
    remarks:
        Compiler optimization remarks list, serialised to ``remarks.json``, or ``None``.
    """

    backend: str
    ir_levels: list[str]
    kernel_name: str = "kernel"
    pass_dump_format: str = "llvm"
    raw_pass_dump: str = ""
    compile_log: str = ""
    stages: dict[str, str] = field(default_factory=dict)
    resources: dict[str, Any] = field(default_factory=dict)
    mca: dict[str, Any] | None = None
    sass: dict[str, Any] | None = None
    remarks: list[dict[str, Any]] | None = None
    level_ext: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    #: optional in-place refinement of `PassEntry.level` (see `parse_passes`)
    level_classifier: Callable[[list], None] | None = None


class Backend(ABC):
    """Base class for all collection backends."""

    #: short identifier used on the CLI (``--backend hip``)
    name: str = "base"
    #: ordered IR levels this backend can emit
    ir_levels: list[str] = []
    #: marker dialect for `parse_passes`
    pass_dump_format: str = "llvm"
    #: per-level file extension for the ``NNN_<level>_<pass>.<ext>`` files
    level_ext: dict[str, str] = {}

    @abstractmethod
    def collect(self, opts: Opts) -> RawDumps:
        """Run the toolchain and return the raw artifacts."""

    def available(self) -> bool:
        """Whether the toolchain this backend needs is present on this host."""
        return True
