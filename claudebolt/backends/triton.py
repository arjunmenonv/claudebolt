"""Triton backend: run a Triton program and capture its MLIR pass pipeline.

Unlike the HIP backend, which drives a compiler binary, Triton compiles from
inside Python.  claudebolt therefore runs the user's script as a *subprocess*
with Triton's dump switches turned on and a private cache directory, then reads
the artifacts back out of that cache.  Two consequences make this worth the
indirection:

* **claudebolt never imports Triton.**  Collection needs Triton and a GPU;
  analysis and viewing need neither, so artifacts collected on a GPU box open
  on a laptop that has never heard of Triton.
* **The private cache makes the run reproducible.**  Triton silently skips
  compilation when a kernel is already cached, which would otherwise yield an
  empty dump for a script that ran perfectly well.

The cache is also where the richer, Triton-level facts live: alongside each
kernel's IR, Triton writes a JSON metadata file with ``num_warps``,
``num_stages``, shared-memory bytes and register/spill counts.  Those are not
recoverable from the IR text, so reading them here is what makes a subprocess
design as informative as an in-process compile hook.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import resources as resources_mod
from .base import Backend, ClaudeboltError, Opts, RawDumps

#: IR stages Triton writes into its cache, in pipeline order.  ``ptx``/``cubin``
#: are the NVIDIA spellings of ``amdgcn``/``hsaco``.
_STAGE_EXTS = ("ttir", "ttgir", "tileir", "llir", "amdgcn", "ptx")

#: cache files that are compiled output rather than IR
_BINARY_EXTS = ("hsaco", "cubin", "so")

#: IR levels this backend reports to the viewer.  A Triton compile runs an MLIR
#: pipeline *and* then LLVM's, so the LLVM-side levels belong here too.
IR_LEVELS = ["ttir", "ttgir", "llir", "llvm", "mir"]

#: Which Triton stage becomes which claudebolt "final stage" artifact.  The
#: machine-code stage is stored as ``s`` so it lands in the same slot the HIP
#: backend uses, which is what lets `resources` and the source correlation work
#: on it unchanged.
_STAGE_TO_ARTIFACT = {"ttir": "ttir", "ttgir": "ttgir", "llir": "ll", "amdgcn": "s", "ptx": "s"}


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def dump_env(cache_dir: Path | str, base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment that makes Triton dump every pass and keep line info.

    ``TRITON_ALWAYS_COMPILE`` matters as much as the dump switches: without it
    a warm cache produces a successful run and an empty pass timeline.
    """
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "TRITON_CACHE_DIR": str(cache_dir),
            "TRITON_ALWAYS_COMPILE": "1",
            # per-pass IR to stderr - the analogue of -print-after-all
            "MLIR_ENABLE_DUMP": "1",
            "LLVM_IR_ENABLE_DUMP": "1",
            "AMDGCN_ENABLE_DUMP": "1",
            # keep #loc info so the Source and Correlate tabs have something
            # to correlate against
            "TRITON_DISABLE_LINE_INFO": "0",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


# --------------------------------------------------------------------------
# Reading the Triton cache
# --------------------------------------------------------------------------


@dataclass
class CachedKernel:
    """One compiled kernel as Triton left it in the cache directory."""

    name: str
    stages: dict[str, str] = field(default_factory=dict)  # ext -> text
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def weight(self) -> int:
        """How much IR this kernel produced; used to pick the main one."""
        return sum(len(v) for v in self.stages.values())


def discover_kernels(cache_dir: Path | str) -> list[CachedKernel]:
    """Group a Triton cache directory into one `CachedKernel` per kernel.

    Triton lays the cache out as ``<hash>/<kernel>.<ext>``, so files are grouped
    by stem rather than by directory: a single kernel recompiled for two
    signatures lands in two hash directories under the same name.
    """
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        return []

    found: dict[str, CachedKernel] = {}
    for path in sorted(cache_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lstrip(".")
        stem = path.stem
        if ext not in (*_STAGE_EXTS, "json", *_BINARY_EXTS):
            continue

        # Triton writes both `<kernel>.json` (metadata) and, in some versions,
        # `__grp__<kernel>.json` (a group index); the latter is not a kernel.
        if stem.startswith("__grp__"):
            continue

        k = found.setdefault(stem, CachedKernel(name=stem))
        if ext in _STAGE_EXTS:
            k.stages[ext] = path.read_text(errors="replace")
        elif ext == "json":
            try:
                data = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                k.metadata.update(data)

    return [k for k in found.values() if k.stages]


def select_kernel(kernels: list[CachedKernel], want: str | None = None) -> CachedKernel:
    """Pick the kernel to analyse: the requested one, else the largest."""
    if not kernels:
        raise ClaudeboltError(
            "the script ran but Triton compiled nothing.\n"
            "  - does it actually launch a @triton.jit kernel?\n"
            "  - a guard like `if __name__ == \"__main__\"` still needs to be reached"
        )
    if want:
        for k in kernels:
            if k.name == want:
                return k
        names = ", ".join(sorted(k.name for k in kernels))
        raise ClaudeboltError(f"no compiled kernel named {want!r}; found: {names}")
    return max(kernels, key=lambda k: k.weight)


# --------------------------------------------------------------------------
# IR level classification
# --------------------------------------------------------------------------

# The MLIR dump marker names the pass but not the dialect it produced, so the
# level has to be inferred from where the two conversion passes sit.  Both are
# matched on the `(pass-arg)` spelling, which is stable across Triton versions.
#
# These have to be *exact*: `convert-index-to-llvm` and `convert-arith-to-llvm`
# also run in the ttgir section and would otherwise be mistaken for the
# ttgir -> llir boundary, which really is `convert-triton-{amd,}gpu-to-llvm`.
_TO_TTGIR = re.compile(r"convert-triton-to-tritongpu|convert-to-ttgpuir", re.I)
_TO_LLIR = re.compile(r"convert-triton-\w*gpu-to-llvm|tritongpu-to-llvm", re.I)


def classify_levels(entries: list) -> None:
    """Label each MLIR pass with the dialect of the IR it *produces*, in place.

    A dump entry's body is the IR after the pass ran, so a conversion pass is
    labelled with its output dialect: ``ConvertTritonToTritonGPU`` is the first
    ``ttgir`` entry, not the last ``ttir`` one.

    Entries that came from LLVM's own markers keep the ``llvm``/``mir`` level
    `parse_passes` already gave them - a Triton dump holds both dialects, and
    only the MLIR half is ours to label.
    """
    level = "ttir"
    for e in entries:
        if e.level != "mlir":
            continue
        text = f"{e.name} {getattr(e, 'arg', '')}"
        if _TO_LLIR.search(text):
            level = "llir"
        elif level == "ttir" and _TO_TTGIR.search(text):
            level = "ttgir"
        e.level = level


# --------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------

#: Triton metadata keys worth surfacing, and the label to show them under
_META_KEYS = {
    "num_warps": "num_warps",
    "num_stages": "num_stages",
    "num_ctas": "num_ctas",
    "shared": "shared_bytes",
    "maxnreg": "max_nreg",
    "n_regs": "n_regs",
    "n_spills": "n_spills",
    "warp_size": "warp_size",
    "target": "target",
}


def build_resources(kernel: CachedKernel, block_threads: int | None = None) -> dict[str, Any]:
    """Resource payload for a Triton kernel.

    On AMD the ``.amdgcn`` stage is ordinary GCN assembly carrying an
    ``.amdgpu_metadata`` note, so the HIP resource parser applies unchanged and
    yields real VGPR/SGPR/LDS/occupancy figures.  Triton's own metadata is
    merged in on top, since ``num_warps`` and ``num_stages`` are launch-config
    facts that appear nowhere in the assembly.
    """
    asm = kernel.stages.get("amdgcn", "")
    meta = kernel.metadata

    threads = block_threads
    if threads is None and meta.get("num_warps"):
        threads = int(meta["num_warps"]) * int(meta.get("warp_size") or 64)

    if asm:
        payload = resources_mod.collect_resources(
            asm, kernel_name=kernel.name, block_threads=threads
        )
    else:
        # NVIDIA, or a build with no assembly stage: report what Triton knows
        payload = {"arch": str(meta.get("target") or ""), "kernels": [], "warnings": []}
        if meta.get("n_regs") is not None:
            payload["kernels"] = [
                {
                    "name": kernel.name,
                    "short": kernel.name,
                    "demangled": kernel.name,
                    "vgpr": meta.get("n_regs"),
                    "spill_vgpr": meta.get("n_spills"),
                    "lds": meta.get("shared"),
                }
            ]
            payload["primary"] = kernel.name

    triton_meta = {label: meta[key] for key, label in _META_KEYS.items() if key in meta}
    if triton_meta:
        payload["triton"] = triton_meta
    return payload


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


class TritonBackend(Backend):
    """Collect a Triton kernel's MLIR pipeline by running its script."""

    name = "triton"
    ir_levels = IR_LEVELS
    pass_dump_format = "mixed"
    level_ext = {"ttir": "mlir", "ttgir": "mlir", "llir": "ll", "llvm": "ll", "mir": "mir"}

    def available(self) -> bool:
        """Whether the interpreter we would launch can import Triton."""
        try:
            proc = subprocess.run(
                [self._python(), "-c", "import triton"],
                capture_output=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    @staticmethod
    def _python() -> str:
        return os.environ.get("CLAUDEBOLT_PYTHON") or sys.executable or "python3"

    def collect(self, opts: Opts) -> RawDumps:
        # Absolute: the script runs with its own directory as cwd, so a relative
        # path would be resolved a second time against that directory.
        script = Path(opts.source).resolve()
        if not script.is_file():
            raise ClaudeboltError(f"source file not found: {opts.source}")

        keep = opts.backend_options.get("keep_cache")
        cache_dir = Path(tempfile.mkdtemp(prefix="claudebolt-triton-"))
        try:
            proc, log = self._run_script(script, opts, cache_dir)
            kernels = discover_kernels(cache_dir)
            if not kernels and proc.returncode != 0:
                raise ClaudeboltError(
                    f"the Triton script exited with status {proc.returncode} and "
                    f"compiled nothing.\n{_tail(proc.stderr, 40)}"
                )
            kernel = select_kernel(kernels, opts.kernel_name)
            return self._build_dumps(kernel, kernels, proc, log, opts, script)
        finally:
            if keep:
                print(f"triton cache kept at {cache_dir}")
            else:
                shutil.rmtree(cache_dir, ignore_errors=True)

    # -- internals ------------------------------------------------------

    def _run_script(self, script: Path, opts: Opts, cache_dir: Path):
        argv = [self._python(), str(script), *opts.extra_flags]
        log = [f"$ {' '.join(argv)}", f"# TRITON_CACHE_DIR={cache_dir}"]
        try:
            proc = subprocess.run(
                argv,
                cwd=str(script.parent),
                env=dump_env(cache_dir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=opts.timeout,
            )
        except FileNotFoundError:
            raise ClaudeboltError(f"could not run {self._python()!r}") from None
        except subprocess.TimeoutExpired:
            raise ClaudeboltError(
                f"the Triton script did not finish within {opts.timeout}s "
                "(raise it with --timeout)"
            ) from None

        log.append(f"# exit status {proc.returncode}")
        if proc.stdout:
            log += ["--- stdout ---", proc.stdout.rstrip()]
        return proc, "\n".join(log) + "\n"

    def _build_dumps(self, kernel, kernels, proc, log, opts: Opts, script: Path) -> RawDumps:
        stages: dict[str, str] = {}
        for ext, text in kernel.stages.items():
            slot = _STAGE_TO_ARTIFACT.get(ext)
            if slot and text.strip():
                stages[slot] = text

        raw = proc.stderr or ""
        if opts.run_passes and "IR Dump" not in raw:
            log += (
                "\nwarning: MLIR_ENABLE_DUMP produced no 'IR Dump' markers; "
                "the Passes tab will be empty. Is this Triton new enough to "
                "honour MLIR_ENABLE_DUMP?\n"
            )

        return RawDumps(
            backend=self.name,
            ir_levels=list(IR_LEVELS),
            kernel_name=kernel.name,
            pass_dump_format=self.pass_dump_format,
            raw_pass_dump=raw if opts.run_passes else "",
            compile_log=log,
            stages=stages,
            resources=build_resources(kernel, opts.backend_options.get("block_threads")),
            level_ext=dict(self.level_ext),
            level_classifier=classify_levels,
            meta={
                "source": str(script),
                "base_dir": str(script.parent),
                "source_roots": [str(script.parent)],
                "kernels_compiled": sorted(k.name for k in kernels),
                "triton_metadata": kernel.metadata,
                "exit_status": proc.returncode,
            },
        )


def _tail(text: str, lines: int) -> str:
    out = (text or "").rstrip().split("\n")
    return "\n".join(out[-lines:])
