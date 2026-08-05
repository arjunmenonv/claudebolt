"""HIP / LLVM backend: drive `hipcc` and collect device-side IR, ASM and MCA.

Flag resolution (DESIGN.md §4.1) is the interesting part: the user should only
have to name a kernel source file, so the backend recovers the real include
set / defines / arch from the target project's
``build/compile_commands.json``, falling back to a ``claudebolt.toml``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import mca as mca_mod
from .. import resources as res_mod
from .base import Backend, ClaudeboltError, Opts, RawDumps

DEFAULT_ARCH = "gfx1201"
DEFAULT_STD = "c++17"
DEFAULT_OPT = "-O3"

#: flags that only make sense for a real object-producing build
_DROP_EXACT = {"-c", "-o", "-MD", "-MMD", "-MP", "-MT", "-MF", "-MQ", "--hip-link", "-S"}
_DROP_WITH_VALUE = {"-o", "-MT", "-MF", "-MQ"}
_DROP_PREFIX = ("-Wp,-MD", "-Wp,-MMD")


@dataclass
class ResolvedFlags:
    """The compile line claudebolt will actually use."""

    compiler: str = "hipcc"
    source: Path = Path(".")
    directory: Path = Path(".")
    arch: str = DEFAULT_ARCH
    std: str = DEFAULT_STD
    opt_level: str = DEFAULT_OPT
    includes: list[str] = field(default_factory=list)
    defines: list[str] = field(default_factory=list)
    extra_flags: list[str] = field(default_factory=list)
    origin: str = "defaults"

    def base_argv(self) -> list[str]:
        """Compiler + all non-output flags, without any dump/action flags."""
        return [
            self.compiler,
            *self.includes,
            *self.defines,
            f"-std={self.std}",
            f"--offload-arch={self.arch}",
            self.opt_level,
            *self.extra_flags,
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "compiler": self.compiler,
            "source": str(self.source),
            "directory": str(self.directory),
            "arch": self.arch,
            "std": self.std,
            "opt_level": self.opt_level,
            "includes": self.includes,
            "defines": self.defines,
            "extra_flags": self.extra_flags,
            "origin": self.origin,
        }


# --------------------------------------------------------------------------
# compile_commands.json
# --------------------------------------------------------------------------


def find_compile_commands(source: Path, start: Path | None = None) -> Path | None:
    """Walk up from `source` looking for a ``compile_commands.json``."""
    here = (start or source).resolve()
    if here.is_file():
        here = here.parent
    for d in [here, *here.parents]:
        for cand in (d / "compile_commands.json", d / "build" / "compile_commands.json"):
            if cand.is_file():
                return cand
        if (d / ".git").exists():
            break
    return None


def _entry_argv(entry: dict[str, Any]) -> list[str]:
    if "arguments" in entry:
        return list(entry["arguments"])
    return shlex.split(entry.get("command", ""))


def lookup_compile_command(db_path: Path, source: Path) -> dict[str, Any] | None:
    """Find the `compile_commands.json` entry for `source`, or ``None``."""
    try:
        entries = json.loads(Path(db_path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ClaudeboltError(f"could not read {db_path}: {exc}") from None

    want = os.path.realpath(str(source))
    for entry in entries:
        f = entry.get("file", "")
        full = f if os.path.isabs(f) else os.path.join(entry.get("directory", ""), f)
        if os.path.realpath(full) == want:
            return entry
    return None


def parse_compile_entry(entry: dict[str, Any], source: Path) -> ResolvedFlags:
    """Turn one `compile_commands.json` entry into `ResolvedFlags`."""
    argv = _entry_argv(entry)
    if not argv:
        raise ClaudeboltError("compile_commands.json entry has neither 'arguments' nor 'command'")

    flags = ResolvedFlags(
        compiler=argv[0],
        source=Path(source),
        directory=Path(entry.get("directory", ".")),
        origin="compile_commands",
        opt_level="",
    )

    src_real = os.path.realpath(str(source))
    i = 1
    seen_std = False
    while i < len(argv):
        a = argv[i]
        i += 1
        if a in _DROP_WITH_VALUE:
            i += 1
            continue
        if a in _DROP_EXACT or a.startswith(_DROP_PREFIX):
            continue
        if a.startswith(("-o", "-MF", "-MT")) and len(a) > 2:
            continue
        if os.path.realpath(a) == src_real or a.endswith((".o", ".obj")):
            continue
        if a in ("-I", "-isystem", "-include", "-iquote", "-idirafter"):
            if i < len(argv):
                flags.includes += [a, argv[i]]
                i += 1
            continue
        if a.startswith(("-I", "-isystem")):
            flags.includes.append(a)
            continue
        if a == "-D":
            if i < len(argv):
                flags.defines += [a, argv[i]]
                i += 1
            continue
        if a.startswith("-D"):
            flags.defines.append(a)
            continue
        if a.startswith("-std="):
            # last -std= wins, matching the compiler
            flags.std = a[len("-std=") :]
            seen_std = True
            continue
        if a.startswith(("--offload-arch=", "--amdgpu-target=")):
            flags.arch = a.split("=", 1)[1]
            continue
        if re.fullmatch(r"-O[0-3sgz]?", a):
            flags.opt_level = a
            continue
        flags.extra_flags.append(a)

    if not seen_std:
        flags.std = DEFAULT_STD
    if not flags.opt_level:
        flags.opt_level = DEFAULT_OPT
    return flags


# --------------------------------------------------------------------------
# claudebolt.toml
# --------------------------------------------------------------------------


def find_project_config(source: Path) -> Path | None:
    """Walk up from `source` looking for a ``claudebolt.toml``."""
    here = Path(source).resolve()
    if here.is_file():
        here = here.parent
    for d in [here, *here.parents]:
        cand = d / "claudebolt.toml"
        if cand.is_file():
            return cand
        if (d / ".git").exists():
            break
    return None


def parse_project_config(path: Path, source: Path) -> ResolvedFlags:
    """Read `claudebolt.toml` into `ResolvedFlags`.

    Relative ``include_dirs`` are resolved against the config file's directory.
    A ``[sources."<name>"]`` table may override any key for a single file.
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ClaudeboltError(f"could not read {path}: {exc}") from None

    cfg = dict(data.get("claudebolt", data))
    for key, override in (cfg.get("sources") or {}).items():
        if Path(key).name == Path(source).name or os.path.realpath(
            str(path.parent / key)
        ) == os.path.realpath(str(source)):
            cfg.update(override)
    cfg.pop("sources", None)

    root = path.parent
    includes: list[str] = []
    for inc in cfg.get("include_dirs", []):
        p = Path(inc)
        includes.append(f"-I{p if p.is_absolute() else (root / p).resolve()}")

    return ResolvedFlags(
        compiler=cfg.get("compiler", "hipcc"),
        source=Path(source),
        directory=root,
        arch=cfg.get("arch", DEFAULT_ARCH),
        std=cfg.get("std", DEFAULT_STD),
        opt_level=cfg.get("opt_level", DEFAULT_OPT),
        includes=includes,
        defines=[f"-D{d}" for d in cfg.get("defines", [])],
        extra_flags=list(cfg.get("extra_flags", [])),
        origin="claudebolt.toml",
    )


# --------------------------------------------------------------------------
# Resolution entry point
# --------------------------------------------------------------------------


def resolve_flags(opts: Opts) -> ResolvedFlags:
    """Resolve the compile line for `opts.source` (DESIGN.md §4.1).

    Order of preference: an explicit/discovered ``compile_commands.json`` entry,
    then ``claudebolt.toml``, then whatever the CLI supplied.  If none of those
    yield an include set, raise an actionable error.
    """
    source = Path(opts.source)
    if not source.is_file():
        raise ClaudeboltError(f"source file not found: {source}")

    db = opts.compile_commands or find_compile_commands(source)
    entry = lookup_compile_command(db, source) if db else None
    if entry is not None:
        flags = parse_compile_entry(entry, source)
    else:
        cfg = opts.project_config or find_project_config(source)
        if cfg is not None:
            flags = parse_project_config(cfg, source)
        elif opts.include_dirs or opts.defines or opts.arch:
            flags = ResolvedFlags(source=source, directory=source.parent, origin="cli")
        else:
            raise ClaudeboltError(
                f"cannot determine compile flags for {source}.\n"
                + (
                    f"  - {db} exists but has no entry for this file\n"
                    if db
                    else "  - no compile_commands.json found (configure the project with "
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON)\n"
                )
                + "  - no claudebolt.toml found next to the source or in a parent directory\n"
                + "  - no --include/--define/--arch given on the command line\n"
                "Fix any one of these and re-run (see examples/conv_hip.toml)."
            )

    # explicit CLI options always win
    if opts.arch:
        flags.arch = opts.arch
    if opts.std:
        flags.std = opts.std
    if opts.opt_level:
        flags.opt_level = opts.opt_level
    flags.includes += [f"-I{d}" for d in opts.include_dirs]
    flags.defines += [f"-D{d}" for d in opts.defines]
    flags.extra_flags += list(opts.extra_flags)
    return flags


# --------------------------------------------------------------------------
# Dump-flag injection
# --------------------------------------------------------------------------


def dump_argv(
    flags: ResolvedFlags,
    action: str,
    output: str | Path,
    filter_funcs: str | None = None,
    module_scope: bool = True,
) -> list[str]:
    """Build the argv for one collection step.

    `action` is one of ``"ll"`` (LLVM IR), ``"asm"`` (GCN assembly),
    ``"passes"`` (``-print-after-all`` to stderr) or ``"obj"`` (device object
    for disassembly).  ``--cuda-device-only`` is always added so we get the GPU
    code object rather than the host x86 half.
    """
    argv = flags.base_argv()
    argv.append("--cuda-device-only")

    if action == "ll":
        argv += ["-S", "-emit-llvm"]
    elif action == "asm":
        argv.append("-S")
    elif action == "obj":
        argv.append("-c")
    elif action == "passes":
        argv += ["-S", "-mllvm", "-print-after-all"]
        if module_scope:
            argv += ["-mllvm", "-print-module-scope"]
        if filter_funcs:
            argv += ["-mllvm", f"-filter-print-funcs={filter_funcs}"]
    else:
        raise ClaudeboltError(f"unknown collection action {action!r}")

    argv += [str(flags.source), "-o", str(output)]
    return argv


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


def guess_kernel_name(source: Path) -> str | None:
    """Best-effort ``__global__`` kernel name from the source text."""
    try:
        text = Path(source).read_text(errors="replace")
    except OSError:
        return None
    m = re.search(r"__global__(?P<tail>.{0,400})", text, re.S)
    if not m:
        return None
    # drop attribute-like decorations such as __launch_bounds__(256)
    tail = re.sub(r"__\w+__\s*\([^)]*\)", " ", m.group("tail"))
    n = re.search(r"\b(?P<name>\w+)\s*\(", tail)
    return n.group("name") if n else None


class HipLlvmBackend(Backend):
    """Collect LLVM IR / GCN ASM / per-pass dumps from a `hipcc` device compile."""

    name = "hip"
    ir_levels = ["llvm", "mir"]
    pass_dump_format = "llvm"
    level_ext = {"llvm": "ll", "mir": "mir"}

    def available(self) -> bool:
        return mca_mod.find_tool("hipcc") is not None

    # -- individual steps ---------------------------------------------------

    def _run(self, argv: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                argv, cwd=str(cwd), capture_output=True, text=True, timeout=timeout
            )
        except FileNotFoundError:
            raise ClaudeboltError(f"compiler not found: {argv[0]}") from None
        except subprocess.TimeoutExpired:
            raise ClaudeboltError(f"compile timed out after {timeout}s: {shlex.join(argv)}") from None

    def collect(self, opts: Opts) -> RawDumps:  # noqa: C901 - linear driver
        import tempfile

        flags = resolve_flags(opts)
        kernel = opts.kernel_name or guess_kernel_name(flags.source) or flags.source.stem
        log: list[str] = [f"resolved flags ({flags.origin}):", "  " + shlex.join(flags.base_argv())]

        dumps = RawDumps(
            backend=self.name,
            ir_levels=list(self.ir_levels),
            kernel_name=kernel,
            pass_dump_format=self.pass_dump_format,
            level_ext=dict(self.level_ext),
        )
        dumps.meta["flags"] = flags.to_dict()
        dumps.meta["source"] = str(flags.source)

        with tempfile.TemporaryDirectory(prefix="claudebolt-") as td:
            tmp = Path(td)
            cwd = flags.directory if flags.directory.is_dir() else flags.source.parent

            # --- LLVM IR -----------------------------------------------
            ll_path = tmp / "out.ll"
            argv = dump_argv(flags, "ll", ll_path)
            log += ["", "$ " + shlex.join(argv)]
            proc = self._run(argv, cwd, opts.timeout)
            log.append(proc.stderr.strip())
            if ll_path.is_file():
                dumps.stages["ll"] = ll_path.read_text(errors="replace")
            elif proc.returncode != 0:
                raise ClaudeboltError(
                    "hipcc failed to emit LLVM IR:\n" + (proc.stderr.strip() or "(no output)")
                )

            # --- GCN assembly ------------------------------------------
            s_path = tmp / "out.s"
            argv = dump_argv(flags, "asm", s_path)
            log += ["", "$ " + shlex.join(argv)]
            proc = self._run(argv, cwd, opts.timeout)
            log.append(proc.stderr.strip())
            if s_path.is_file():
                dumps.stages["s"] = s_path.read_text(errors="replace")
            elif proc.returncode != 0:
                raise ClaudeboltError(
                    "hipcc failed to emit GCN assembly:\n" + (proc.stderr.strip() or "(no output)")
                )

            # --- disassembly of the code object -------------------------
            if opts.run_disasm:
                obj = tmp / "out.o"
                argv = dump_argv(flags, "obj", obj)
                log += ["", "$ " + shlex.join(argv)]
                self._run(argv, cwd, opts.timeout)
                objdump = mca_mod.find_tool("llvm-objdump")
                if objdump and obj.is_file():
                    argv = [objdump, "-d", f"--mcpu={flags.arch}", str(obj)]
                    log += ["", "$ " + shlex.join(argv)]
                    proc = self._run(argv, cwd, opts.timeout)
                    if proc.stdout.strip():
                        dumps.stages["disasm"] = proc.stdout
                    else:
                        log.append(proc.stderr.strip())
                elif not objdump:
                    log.append("llvm-objdump not found; skipping disassembly")

            # --- per-pass dump ------------------------------------------
            if opts.run_passes:
                argv = dump_argv(
                    flags,
                    "passes",
                    os.devnull,
                    filter_funcs=opts.filter_funcs,
                    module_scope=opts.backend_options.get("module_scope", True),
                )
                log += ["", "$ " + shlex.join(argv)]
                proc = self._run(argv, cwd, opts.timeout)
                dumps.raw_pass_dump = proc.stderr
                if "IR Dump" not in proc.stderr:
                    log.append("warning: -print-after-all produced no IR dump markers")

        # --- resources -------------------------------------------------
        if dumps.stages.get("s"):
            dumps.resources = res_mod.collect_resources(
                dumps.stages["s"],
                arch=flags.arch,
                block_threads=opts.backend_options.get("block_threads"),
                kernel_name=kernel,
            )

        # --- llvm-mca ---------------------------------------------------
        if opts.run_mca and dumps.stages.get("s"):
            dumps.mca, raw = mca_mod.run_mca(dumps.stages["s"], flags.arch, kernel=kernel)
            dumps.stages["mca"] = raw
            if not dumps.mca.get("available"):
                log.append(f"llvm-mca unavailable: {dumps.mca.get('reason')}")

        dumps.compile_log = "\n".join(x for x in log if x is not None)
        return dumps


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin wrapper
    from ..cli import main as cli_main

    return cli_main((argv or sys.argv[1:]) + ["--backend", "hip"])
