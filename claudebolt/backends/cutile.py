"""cuTile backend: run a `cuda.tile` script and capture CuTile IR, TileIR, and SASS.

Like the Triton backend, `cuda.tile` compiles from inside Python, so this
backend always launches the user's script in a **subprocess** and never imports
``cuda``, ``cuda.tile``, ``cutlass``, or ``triton`` in the claudebolt process.

Inside the subprocess a small shim monkey-patches the IR transform functions
imported by ``cuda.tile._compile`` (used by ``_transform_ir``) so each pass
emits an MLIR-style ``// -----// IR Dump After <Pass> (<arg>) //----- //``
block to stderr.  ``CUDA_TILE_DUMP_TILEIR`` and ``CUDA_TILE_DUMP_BYTECODE``
capture the lowered TileIR MLIR text (``.tileir``) and bytecode (``.tileirbc``).

The selected ``.tileirbc`` is then recompiled with the production ``tileiras``
binary via :func:`nvidia_tools.run_tileiras_remarks` so we always obtain:

* an authoritative ``.cubin`` built with ``--lineinfo`` (even if the user
  script did not request line info), and
* structured YAML optimization remarks (``--remarks=all``).

Optionally, when the caller sets ``backend_options["debug_tileiras"]`` (or
``CLAUDEBOLT_ENABLE_DEBUG_TILEIRAS=1``), an older ``tileiras`` binary that
supports ``--print-before-all`` is also invoked non-fatally.  Because that
flag dumps the **host-side callback LLVM module** rather than the GPU device
pipeline, it is strictly opt-in and tagged with ``scope="host_callback_llvm"``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..debuginfo import parse_source_regions
from . import nvidia_tools
from .base import Backend, ClaudeboltError, Opts, RawDumps

#: Ordered IR levels this backend can emit (only present levels appear in viewer).
IR_LEVELS = ["cutile", "tileir", "llvm", "mir"]

#: Default file extension per IR level.
LEVEL_EXT = {
    "cutile": "cutile",
    "tileir": "mlir",
    "llvm": "ll",
    "mir": "mir",
}

#: Pass functions imported into `cuda.tile._compile` and called by `_transform_ir`.
#: Tuples of (module_attr, display_name, pass_arg).
_CUTILE_TRANSFORM_PASSES: tuple[tuple[str, str, str], ...] = (
    ("eliminate_assign_ops", "EliminateAssignOps", "eliminate-assign-ops"),
    ("lower_for_with_return", "LowerForWithReturn", "lower-for-with-return"),
    ("lower_for_with_break", "LowerForWithBreak", "lower-for-with-break"),
    ("dead_code_elimination_pass", "DeadCodeElimination", "dead-code-elimination"),
    ("materialize_constants_pass", "MaterializeConstants", "materialize-constants"),
    ("add_divby_pass", "PropagateDivBy", "propagate-divby"),
    ("token_order_pass", "TokenOrder", "token-order"),
    ("rewrite_patterns", "RewritePatterns", "rewrite-patterns"),
    ("hoist_loop_invariants", "HoistLoopInvariants", "hoist-loop-invariants"),
    ("unhoist_partition_views", "UnhoistPartitionViews", "unhoist-partition-views"),
    ("split_loops", "SplitLoops", "split-loops"),
)

#: Boundary between CuTile IR passes and lowered TileIR MLIR.
_TO_TILEIR_RE = re.compile(r"lower-to-tileir|LowerToTileIR", re.I)

#: Matches `cuda.tile`'s random 8-character suffix on dumped `.tileir` / `.tileirbc` stems:
#: e.g. `vector_add.cutile_add.ln14.m_dg6rc5` -> `vector_add.cutile_add.ln14`.
_RAND_SUFFIX_RE = re.compile(r"\.[A-Za-z0-9_]{8}$")

#: Matches `==== CuTile IR for <name>====` printed by `CUDA_TILE_LOGS=CUTILEIR`.
_CUTILE_LOG_HEADER_RE = re.compile(r"^====\s*CuTile IR for\s+(?P<name>[^=\r\n]+?)\s*====\s*$", re.M)

#: Lines that end a logged `==== CuTile IR for ... ====` block.
_CUTILE_LOG_END_RE = re.compile(
    r"^(?:Lowering\s*$|====\s*(?:TILEIR|CuTile IR)\b|Dumping TILEIR\b|//\s*-+//\s*IR Dump\b)",
    re.M,
)

#: Subprocess shim template.  Patches `cuda.tile._compile` pass functions and
#: then executes the user script via `runpy.run_path(..., run_name="__main__")`.
_SHIM_SOURCE = '''\
import os
import runpy
import sys

_PASSES = {passes!r}


def _format_block(func_body):
    try:
        to_str = getattr(func_body, "to_string", None)
        if callable(to_str):
            return to_str(include_loc=True)
    except Exception:
        pass
    return str(func_body)


def _emit(phase, pass_name, pass_arg, func_body):
    try:
        text = _format_block(func_body)
    except Exception:
        return
    if not text:
        return
    sys.stderr.write(
        f"// -----// IR Dump {{phase}} {{pass_name}} ({{pass_arg}}) //----- //\\n"
        f"{{text.rstrip()}}\\n"
    )
    sys.stderr.flush()


def _install_hooks():
    try:
        import cuda.tile._compile as compile_mod
    except Exception:
        return

    for attr, pass_name, pass_arg in _PASSES:
        orig = getattr(compile_mod, attr, None)
        if not callable(orig):
            continue

        def _make_wrapper(fn, name, arg):
            def _wrapped(*args, **kwargs):
                res = fn(*args, **kwargs)
                if args:
                    _emit("After", name, arg, args[0])
                return res

            return _wrapped

        setattr(compile_mod, attr, _make_wrapper(orig, pass_name, pass_arg))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("cutile shim requires script path")
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    script_dir = os.path.dirname(script)
    if script_dir and (not sys.path or os.path.abspath(sys.path[0]) != script_dir):
        sys.path.insert(0, script_dir)
    _install_hooks()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
'''


# --------------------------------------------------------------------------
# Environment & shim
# --------------------------------------------------------------------------


def dump_env(dump_root: Path | str, base: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment dict configured to dump CuTile IR, TileIR, and bytecode."""
    root = Path(dump_root)
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "CUDA_TILE_DUMP_TILEIR": str(root / "tileir"),
            "CUDA_TILE_DUMP_BYTECODE": str(root / "bc"),
            "CUDA_TILE_TEMP_DIR": str(root / "tmp"),
            "CUDA_TILE_LOGS": "CUTILEIR,TILEIR",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def build_shim_source() -> str:
    """Render the subprocess launcher shim that hooks `cuda.tile._compile`."""
    return _SHIM_SOURCE.format(passes=list(_CUTILE_TRANSFORM_PASSES))


# --------------------------------------------------------------------------
# Kernel discovery & selection
# --------------------------------------------------------------------------


@dataclass
class DiscoveredCuTileKernel:
    """One compiled cuTile kernel recovered from the dump directories."""

    name: str
    stem: str
    tileir_path: Path | None = None
    bytecode_path: Path | None = None

    @property
    def weight(self) -> int:
        """Total on-disk size used to pick the primary kernel when unspecified."""
        total = 0
        for p in (self.tileir_path, self.bytecode_path):
            if p is not None and p.is_file():
                total += p.stat().st_size
        return total

    @property
    def tileir_text(self) -> str:
        if self.tileir_path is not None and self.tileir_path.is_file():
            return self.tileir_path.read_text(errors="replace")
        return ""


def _kernel_group_key(path: Path) -> str:
    """Strip `cuda.tile`'s random trailing suffix so `.tileir` and `.tileirbc` pair up."""
    stem = path.stem
    m = _RAND_SUFFIX_RE.search(stem)
    if m and "." in stem[: m.start()]:
        # Only strip when there's a preceding file/line segment (e.g. `foo.bar.ln14.<rand8>`).
        return stem[: m.start()]
    return stem


def _short_kernel_name(group_key: str) -> str:
    return group_key.split(".", 1)[0]


def discover_kernels(dump_root: Path | str) -> list[DiscoveredCuTileKernel]:
    """Scan `<dump_root>/tileir` and `<dump_root>/bc` and pair files by kernel."""
    root = Path(dump_root)
    tileir_dir = root / "tileir"
    bc_dir = root / "bc"

    found: dict[str, DiscoveredCuTileKernel] = {}

    if tileir_dir.is_dir():
        for path in sorted(tileir_dir.rglob("*.tileir")):
            if not path.is_file():
                continue
            key = _kernel_group_key(path)
            k = found.setdefault(
                key, DiscoveredCuTileKernel(name=_short_kernel_name(key), stem=key)
            )
            if k.tileir_path is None or path.stat().st_size >= k.tileir_path.stat().st_size:
                k.tileir_path = path

    if bc_dir.is_dir():
        for path in sorted(bc_dir.rglob("*.tileirbc")):
            if not path.is_file():
                continue
            key = _kernel_group_key(path)
            k = found.setdefault(
                key, DiscoveredCuTileKernel(name=_short_kernel_name(key), stem=key)
            )
            if k.bytecode_path is None or path.stat().st_size >= k.bytecode_path.stat().st_size:
                k.bytecode_path = path

    return list(found.values())


def select_kernel(
    kernels: list[DiscoveredCuTileKernel], want: str | None = None
) -> DiscoveredCuTileKernel:
    """Select the requested kernel (exact then substring match), else the largest."""
    if not kernels:
        raise ClaudeboltError(
            "the script ran but cuTile compiled nothing.\n"
            "  - does it call export_kernel(...) or launch a @ct.kernel?\n"
            "  - a guard like `if __name__ == \"__main__\"` still needs to be reached"
        )
    if want:
        for k in kernels:
            raw_stems = {
                k.name,
                k.stem,
                k.tileir_path.stem if k.tileir_path else "",
                k.bytecode_path.stem if k.bytecode_path else "",
            }
            if want in raw_stems:
                return k
        want_lower = want.lower()
        for k in kernels:
            haystacks = (
                k.name,
                k.stem,
                k.tileir_path.stem if k.tileir_path else "",
                k.bytecode_path.stem if k.bytecode_path else "",
            )
            if any(want_lower in h.lower() for h in haystacks if h):
                return k
        names = ", ".join(sorted({k.name for k in kernels}))
        raise ClaudeboltError(f"no compiled cuTile kernel matching {want!r}; found: {names}")
    return max(kernels, key=lambda k: k.weight)


# --------------------------------------------------------------------------
# IR level classification & stage extraction
# --------------------------------------------------------------------------


def classify_levels(entries: list) -> None:
    """Label MLIR dump entries as ``cutile`` before ``LowerToTileIR``, then ``tileir``.

    Entries whose ``dialect`` is ``"llvm"`` (such as opt-in debug ``tileiras``
    host-callback dumps) keep the ``llvm`` / ``mir`` level already assigned by
    ``parse_passes``.
    """
    level = "cutile"
    for e in entries:
        if getattr(e, "dialect", None) != "mlir":
            continue
        text = f"{e.name} {getattr(e, 'arg', '')}"
        if _TO_TILEIR_RE.search(text):
            level = "tileir"
        e.level = level


def extract_cutile_stage(stderr_text: str, kernel_name: str = "") -> str:
    """Extract the initial CuTile IR block printed by `CUDA_TILE_LOGS=CUTILEIR`."""
    if not stderr_text:
        return ""
    matches = list(_CUTILE_LOG_HEADER_RE.finditer(stderr_text))
    if not matches:
        return ""
    chosen = matches[0]
    if kernel_name:
        for m in matches:
            if m.group("name").strip() == kernel_name:
                chosen = m
                break
        else:
            want_l = kernel_name.lower()
            for m in matches:
                if want_l in m.group("name").strip().lower():
                    chosen = m
                    break
    start = chosen.end()
    end_m = _CUTILE_LOG_END_RE.search(stderr_text, pos=start)
    body = stderr_text[start : end_m.start() if end_m else len(stderr_text)]
    return body.strip()


def _extract_ir_dumps(stderr_text: str) -> str:
    """Return `// -----// IR Dump ...` blocks (preserving order) from stderr."""
    if not stderr_text or "IR Dump" not in stderr_text:
        return ""
    lines = stderr_text.splitlines()
    out: list[str] = []
    in_dump = False
    for ln in lines:
        if ln.startswith("//") and "IR Dump" in ln:
            in_dump = True
            out.append(ln)
        elif in_dump:
            if (
                ln.startswith("Dumping TILEIR ")
                or ln.startswith("Lowering")
                or ln.startswith("==== CuTile IR for ")
                or ln.startswith("==== TILEIR ====")
            ):
                in_dump = False
                continue
            out.append(ln)
    return "\n".join(out).rstrip() + ("\n" if out else "")


def _tail(text: str, lines: int) -> str:
    out = (text or "").rstrip().split("\n")
    return "\n".join(out[-lines:])


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


class CuTileBackend(Backend):
    """Collect a cuTile kernel's CuTile IR, TileIR, remarks, and SASS."""

    name = "cutile"
    ir_levels = IR_LEVELS
    pass_dump_format = "mixed"
    level_ext = LEVEL_EXT

    @staticmethod
    def _python() -> str:
        return os.environ.get("CLAUDEBOLT_PYTHON") or sys.executable or "python3"

    def available(self) -> bool:
        """Whether the configured Python interpreter can import `cuda.tile`."""
        try:
            proc = subprocess.run(
                [self._python(), "-c", "import cuda.tile"],
                capture_output=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0

    def collect(self, opts: Opts) -> RawDumps:
        script = Path(opts.source).resolve()
        if not script.is_file():
            raise ClaudeboltError(f"source file not found: {opts.source}")

        keep = bool(opts.backend_options.get("keep_cache"))
        dump_root = Path(tempfile.mkdtemp(prefix="claudebolt-cutile-"))
        try:
            (dump_root / "tileir").mkdir(parents=True, exist_ok=True)
            (dump_root / "bc").mkdir(parents=True, exist_ok=True)
            (dump_root / "tmp").mkdir(parents=True, exist_ok=True)

            proc, log = self._run_script(script, opts, dump_root)
            kernels = discover_kernels(dump_root)
            if not kernels and proc.returncode != 0:
                raise ClaudeboltError(
                    f"the cuTile script exited with status {proc.returncode} and "
                    f"compiled nothing.\n{_tail(proc.stderr, 40)}"
                )
            kernel = select_kernel(kernels, opts.kernel_name)
            return self._build_dumps(kernel, kernels, proc, log, opts, script, dump_root)
        finally:
            if keep:
                print(f"cutile dump dir kept at {dump_root}")
            else:
                shutil.rmtree(dump_root, ignore_errors=True)

    # -- internals ------------------------------------------------------

    def _run_script(
        self, script: Path, opts: Opts, dump_root: Path
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        shim_path = dump_root / "_claudebolt_cutile_shim.py"
        shim_path.write_text(build_shim_source())

        argv = [self._python(), str(shim_path), str(script), *opts.extra_flags]
        env = dump_env(dump_root)
        log = [
            f"$ {' '.join(argv)}",
            f"# CUDA_TILE_DUMP_TILEIR={env['CUDA_TILE_DUMP_TILEIR']}",
            f"# CUDA_TILE_DUMP_BYTECODE={env['CUDA_TILE_DUMP_BYTECODE']}",
            f"# CUDA_TILE_TEMP_DIR={env['CUDA_TILE_TEMP_DIR']}",
        ]
        try:
            proc = subprocess.run(
                argv,
                cwd=str(script.parent),
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=opts.timeout,
            )
        except FileNotFoundError:
            raise ClaudeboltError(f"could not run {self._python()!r}") from None
        except subprocess.TimeoutExpired:
            raise ClaudeboltError(
                f"the cuTile script did not finish within {opts.timeout}s "
                "(raise it with --timeout)"
            ) from None

        log.append(f"# exit status {proc.returncode}")
        if proc.stdout:
            log += ["--- stdout ---", proc.stdout.rstrip()]
        return proc, "\n".join(log) + "\n"

    def _build_dumps(
        self,
        kernel: DiscoveredCuTileKernel,
        kernels: list[DiscoveredCuTileKernel],
        proc: subprocess.CompletedProcess[str],
        log: str,
        opts: Opts,
        script: Path,
        dump_root: Path,
    ) -> RawDumps:
        stderr_text = proc.stderr or ""
        script_text = script.read_text(errors="replace")
        source_regions = parse_source_regions(script_text, str(script))
        arch = nvidia_tools.normalize_tileiras_arch(opts.arch)

        stages: dict[str, str] = {}
        cutile_text = extract_cutile_stage(stderr_text, kernel.name)
        if cutile_text:
            stages["cutile"] = cutile_text

        tileir_text = kernel.tileir_text
        if tileir_text.strip():
            stages["tileir"] = tileir_text

        raw_pass_dump = ""
        if opts.run_passes:
            raw_pass_dump = _extract_ir_dumps(stderr_text)
            if tileir_text.strip():
                marker = "// -----// IR Dump After LowerToTileIR (lower-to-tileir) //----- //"
                sep = "\n" if raw_pass_dump and not raw_pass_dump.endswith("\n") else ""
                raw_pass_dump = f"{raw_pass_dump}{sep}{marker}\n{tileir_text.rstrip()}\n"

        # Compile selected .tileirbc with prod tileiras for authoritative --lineinfo cubin + remarks.
        prod_cubin = dump_root / f"{kernel.name}.prod.cubin"
        remarks: list[dict[str, Any]] | None = None
        sass_artifact: dict[str, Any] = {
            "available": False,
            "reason": "no .tileirbc bytecode dumped for tileiras compilation",
        }
        resources: dict[str, Any] = {
            "vendor": "nvidia",
            "arch": arch,
            "kernels": [],
            "warnings": [],
        }
        tool_versions: dict[str, str] = {}
        tileiras_exe = nvidia_tools.find_nvidia_tool("tileiras")
        if tileiras_exe:
            tool_versions["tileiras"] = nvidia_tools.tool_version(tileiras_exe)

        debug_exe = nvidia_tools.find_debug_tileiras(
            opts.backend_options.get("debug_tileiras_path")
        )
        meta: dict[str, Any] = {
            "source": str(script),
            "base_dir": str(script.parent),
            "source_roots": [str(script.parent)],
            "arch": arch,
            "kernels_compiled": sorted({k.name for k in kernels}),
            "exit_status": proc.returncode,
            "tileir_file": str(kernel.tileir_path) if kernel.tileir_path else "",
            "bytecode_file": str(kernel.bytecode_path) if kernel.bytecode_path else "",
            "tileiras_debug_available": bool(debug_exe),
        }

        if kernel.bytecode_path is not None and kernel.bytecode_path.is_file():
            rc, parsed_remarks, remarks_log, remarks_err = nvidia_tools.run_tileiras_remarks(
                kernel.bytecode_path,
                arch,
                prod_cubin,
                tileiras_exe=tileiras_exe,
                lineinfo=True,
                timeout=opts.timeout,
            )
            if remarks_log:
                log += "\n--- tileiras (prod) ---\n" + remarks_log + "\n"
            if remarks_err:
                log += f"\nwarning: tileiras: {remarks_err}\n"

            if rc == 0 and prod_cubin.is_file():
                remarks = parsed_remarks
                cubin_stages, cubin_res, cubin_sass, cubin_versions = nvidia_tools.analyze_cubin(
                    prod_cubin,
                    arch=arch,
                    block_threads=opts.backend_options.get("block_threads"),
                    kernel_name=kernel.name,
                    source_regions=source_regions,
                    base_dir=str(script.parent),
                    run_disasm=opts.run_disasm,
                    timeout=opts.timeout,
                )
                stages.update(cubin_stages)
                resources = cubin_res
                sass_artifact = cubin_sass
                tool_versions.update(cubin_versions)
            else:
                reason = remarks_err or f"prod tileiras exited with status {rc}"
                sass_artifact = {"available": False, "reason": reason}
                resources["warnings"].append(
                    {"kind": "no_metadata", "kernel": kernel.name, "text": reason}
                )
                meta["tileiras_error"] = reason

            # Opt-in dual-tileiras host-callback LLVM pass dump + SASS parity check.
            enable_debug = (
                bool(opts.backend_options.get("debug_tileiras"))
                or os.environ.get("CLAUDEBOLT_ENABLE_DEBUG_TILEIRAS") == "1"
            )
            if enable_debug and prod_cubin.is_file():
                dbg = nvidia_tools.run_debug_tileiras(
                    kernel.bytecode_path,
                    arch,
                    prod_cubin,
                    debug_tileiras=debug_exe,
                    timeout=opts.timeout,
                )
                scope = dbg.get("scope", "host_callback_llvm")
                meta["tileiras_debug_scope"] = scope
                if dbg.get("debug_version"):
                    meta["tileiras_debug_version"] = dbg["debug_version"]
                if dbg.get("available"):
                    verif = dbg.get("verification") or {}
                    meta["tileiras_verification"] = verif
                    log += (
                        "\n--- tileiras (debug, scope="
                        f"{scope}) ---\n"
                        f"# version: {dbg.get('debug_version', '')}\n"
                        f"# sass_ratio: {verif.get('ratio')}\n"
                    )
                    if opts.run_passes and dbg.get("raw_dump"):
                        sep = "\n" if raw_pass_dump and not raw_pass_dump.endswith("\n") else ""
                        raw_pass_dump = f"{raw_pass_dump}{sep}{dbg['raw_dump'].rstrip()}\n"
                else:
                    reason = dbg.get("reason", "debug tileiras unavailable")
                    meta["tileiras_verification"] = dbg.get("verification") or {
                        "available": False,
                        "reason": reason,
                        "scope": scope,
                    }
                    log += (
                        "\n--- tileiras (debug, scope="
                        f"{scope}) ---\n"
                        f"warning: {reason}\n"
                    )
        else:
            log += "\nwarning: no .tileirbc file found; skipped prod tileiras compilation\n"

        if tool_versions:
            meta["tool_versions"] = tool_versions
        if opts.run_passes and "IR Dump" not in raw_pass_dump:
            log += (
                "\nwarning: cuTile pass shim produced no 'IR Dump' markers; "
                "the Passes tab will be empty.\n"
            )

        return RawDumps(
            backend=self.name,
            ir_levels=list(IR_LEVELS),
            kernel_name=kernel.name,
            pass_dump_format=self.pass_dump_format,
            raw_pass_dump=raw_pass_dump if opts.run_passes else "",
            compile_log=log,
            stages=stages,
            resources=resources,
            sass=sass_artifact,
            remarks=remarks,
            level_ext=dict(self.level_ext),
            level_classifier=classify_levels,
            meta=meta,
        )
