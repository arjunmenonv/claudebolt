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
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import mca as mca_mod
from .. import prune
from .. import resources as res_mod
from .base import Backend, ClaudeboltError, Opts, RawDumps

DEFAULT_ARCH = "gfx1201"
DEFAULT_STD = "c++17"
DEFAULT_OPT = "-O3"

#: hard cap on the streamed ``-print-after-all`` output (DESIGN.md §7.2)
MAX_DUMP_BYTES = 512 * 1024 * 1024

#: Line tables only - enough for `!dbg`/`DILocation` on IR and ``.loc`` on asm,
#: which is what the source view correlates against.  Full ``-g`` would also
#: emit variable/type DWARF, bloating every dump for no extra correlation.
DEBUG_FLAG = "-gline-tables-only"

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
    entry_dir = str(entry.get("directory", "."))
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
        if a.startswith(("-MF", "-MT", "-MQ")) and len(a) > 3:
            continue
        if a.startswith("-o") and len(a) > 2 and (
            a.endswith((".o", ".obj", ".so", ".ll", ".s", ".out")) or "/" in a[2:]
        ):
            continue
        a_path = a if os.path.isabs(a) else os.path.join(entry_dir, a)
        if os.path.realpath(a_path) == src_real or a.endswith((".o", ".obj")):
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
        has_dir = "/" in key or "\\" in key
        if (not has_dir and Path(key).name == Path(source).name) or os.path.realpath(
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
    line_tables: bool = True,
) -> list[str]:
    """Build the argv for one collection step.

    `action` is one of ``"ll"`` (LLVM IR), ``"asm"`` (GCN assembly),
    ``"passes"`` (``-print-after-all`` to stderr) or ``"obj"`` (device object
    for disassembly).  ``--cuda-device-only`` is always added so we get the GPU
    code object rather than the host x86 half.

    `line_tables` adds `DEBUG_FLAG` so the IR carries ``!dbg`` and the assembly
    carries ``.loc``; without it the source view has nothing to correlate.
    """
    argv = flags.base_argv()
    argv.append("--cuda-device-only")
    # only if the project has not already asked for some -g of its own
    if line_tables and not any(a.startswith("-g") for a in flags.extra_flags):
        argv.append(DEBUG_FLAG)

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

    def _run_streaming(
        self,
        argv: list[str],
        cwd: Path,
        timeout: int,
        out_path: Path,
        max_bytes: int,
        log: list[str],
    ) -> bool:
        """Run `argv`, streaming its stderr to `out_path`; return whether it was cut short.

        ``-print-after-all`` on a heavily templated kernel emits gigabytes, so the
        dump never passes through memory and the compile is stopped once it goes
        past `max_bytes`.
        """
        deadline = time.monotonic() + timeout
        written = 0
        truncated = False
        with open(out_path, "wb") as fh:
            try:
                proc = subprocess.Popen(
                    argv, cwd=str(cwd), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                )
            except FileNotFoundError:
                raise ClaudeboltError(f"compiler not found: {argv[0]}") from None
            assert proc.stderr is not None
            try:
                while chunk := proc.stderr.read(1 << 20):
                    if written >= max_bytes:
                        truncated = True
                        break
                    to_write = chunk[: max_bytes - written]
                    fh.write(to_write)
                    written += len(to_write)
                    if time.monotonic() > deadline:
                        truncated = True
                        log.append(f"pass dump stopped after the {timeout}s timeout")
                        break
            finally:
                if truncated:
                    proc.kill()
                proc.stderr.close()
                proc.wait()
        if truncated:
            log.append(
                f"warning: pass dump truncated at {written / 1e6:.0f} MB "
                "(raise --max-dump-mb or narrow --filter-funcs for the full trace)"
            )
        return truncated

    @staticmethod
    def _auto_filter(asm_text: str, kernel: str, log: list[str]) -> str | None:
        """Pick a mangled kernel symbol to hand to ``-filter-print-funcs``.

        Templated HIP kernels instantiate dozens of times (the conv kernel has
        144), and ``-print-after-all`` prints every one after every pass —
        gigabytes of output.  The assembly we already collected names the real
        symbols, so narrow the dump to the instantiation the user cares about.
        """
        symbols = [k.name for k in res_mod.parse_amdgpu_metadata(asm_text)]
        if not symbols:
            return None
        matches = [s for s in symbols if kernel in s] or symbols
        if len(symbols) > 1:
            log.append(
                f"note: {len(symbols)} kernel instantiations in this translation unit; "
                f"dumping passes for {matches[0]} only "
                "(use --filter-funcs to choose another, or --kernel to match a different name)"
            )
        return matches[0]

    def _unbundle(
        self, obj: Path, arch: str, cwd: Path, timeout: int, log: list[str]
    ) -> Path | None:
        """Extract the device ELF from the HIP fatbinary `hipcc -c` produces.

        ``--cuda-device-only -c`` still wraps the code object in an offload
        bundle, which `llvm-objdump` rejects; `clang-offload-bundler` unwraps it.
        """
        if not obj.is_file():
            return None
        bundler = mca_mod.find_tool("clang-offload-bundler")
        if bundler is None:
            log.append("clang-offload-bundler not found; cannot unbundle the device object")
            return None
        out = obj.with_suffix(".device.o")
        argv = [
            bundler,
            "--unbundle",
            "--type=o",
            f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
            f"--input={obj}",
            f"--output={out}",
        ]
        log += ["", "$ " + shlex.join(argv)]
        proc = self._run(argv, cwd, timeout)
        if out.is_file() and out.stat().st_size:
            return out
        log.append(proc.stderr.strip() or "unbundling produced no device object")
        return None

    def collect(self, opts: Opts) -> RawDumps:  # noqa: C901 - linear driver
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
        # record the compiler's own version string so a later scheduler pass
        # (possibly on another machine) can check the debug llc against it
        try:
            vp = subprocess.run([flags.compiler, "--version"], capture_output=True,
                                text=True, timeout=60)
            dumps.meta["compiler_version"] = " ".join(((vp.stdout or "") + (vp.stderr or "")).split())[:300]
        except (OSError, subprocess.TimeoutExpired):
            dumps.meta["compiler_version"] = None
        dumps.meta["source"] = str(flags.source)
        # the compile directory resolves the relative paths in `.file`/`.loc`,
        # and doubles as the first place to look for a moved source tree
        dumps.meta["base_dir"] = str(flags.directory)
        dumps.meta["source_roots"] = [str(flags.directory), str(Path(flags.source).parent)]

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
                device_obj = self._unbundle(obj, flags.arch, cwd, opts.timeout, log)
                if objdump and device_obj is not None:
                    argv = [objdump, "-d", f"--mcpu={flags.arch}", str(device_obj)]
                    log += ["", "$ " + shlex.join(argv)]
                    proc = self._run(argv, cwd, opts.timeout)
                    if proc.stdout.strip():
                        dumps.stages["disasm"] = proc.stdout
                    else:
                        log.append(proc.stderr.strip())
                elif not objdump:
                    log.append("llvm-objdump not found; skipping disassembly")

            # --keep resolves human-readable fragments to the exact mangled
            # symbols -filter-print-funcs needs, and doubles as the slice set
            keep_syms: set[str] = set()
            if opts.keep and dumps.stages.get("s"):
                keep_syms = set(prune.resolve_symbols_from_asm(dumps.stages["s"], opts.keep))
                if not keep_syms:
                    log.append(f"warning: --keep {opts.keep} matched no kernel; keeping all")

            # --- per-pass dump ------------------------------------------
            if opts.run_passes:
                filter_funcs = opts.filter_funcs
                if not filter_funcs and keep_syms:
                    filter_funcs = ",".join(sorted(keep_syms))
                if not filter_funcs and dumps.stages.get("s"):
                    filter_funcs = self._auto_filter(dumps.stages["s"], kernel, log)
                argv = dump_argv(
                    flags,
                    "passes",
                    os.devnull,
                    filter_funcs=filter_funcs,
                    module_scope=opts.backend_options.get("module_scope", False),
                )
                log += ["", "$ " + shlex.join(argv)]
                dump_path = tmp / "passes.txt"
                max_bytes = opts.backend_options.get("max_dump_bytes") or MAX_DUMP_BYTES
                truncated = self._run_streaming(
                    argv, cwd, opts.timeout, dump_path, max_bytes, log
                )
                dumps.raw_pass_dump = dump_path.read_text(errors="replace")
                dumps.meta["filter_func"] = filter_funcs
                dumps.meta["pass_dump_truncated"] = truncated
                if "IR Dump" not in dumps.raw_pass_dump:
                    log.append("warning: -print-after-all produced no IR dump markers")

        # --- resources -------------------------------------------------
        if dumps.stages.get("s"):
            dumps.resources = res_mod.collect_resources(
                dumps.stages["s"],
                arch=flags.arch,
                block_threads=opts.backend_options.get("block_threads"),
                kernel_name=kernel,
            )

        # --- keep only the requested instantiations --------------------
        # Done after resources so the slice can reuse the mangled names, and
        # before mca so mca analyses a kernel that survives the cut.
        if keep_syms:
            prune.slice_dumps(dumps, keep_syms)
            dumps.meta["kept_fragments"] = list(opts.keep)
            dumps.meta["kept_kernels"] = sorted(keep_syms)

        # --- llvm-mca ---------------------------------------------------
        if opts.run_mca and dumps.stages.get("s"):
            # Run MCA for every kernel variant so the viewer can show
            # per-instantiation analysis.  Each invocation extracts that
            # kernel's mainloop and pipes it to llvm-mca independently.
            all_syms = [k["name"] for k in (dumps.resources or {}).get("kernels", [])]
            primary = (dumps.resources or {}).get("primary") or kernel
            per_variant: dict[str, Any] = {}
            mca_raw_parts: list[str] = []
            for sym in (all_syms or [primary]):
                parsed, raw = mca_mod.run_mca(dumps.stages["s"], flags.arch, kernel=sym)
                per_variant[sym] = parsed
                mca_raw_parts.append(f"; === {sym} ===\n{raw}")
            base = per_variant.get(primary, per_variant.get(all_syms[0]) if all_syms else {})
            dumps.mca = dict(base)  # shallow copy so per_variant doesn't create a cycle
            dumps.mca["per_variant"] = per_variant
            dumps.stages["mca"] = "\n".join(mca_raw_parts)
            unavail = [s for s, m in per_variant.items() if not m.get("available")]
            if unavail:
                log.append(f"llvm-mca unavailable for {len(unavail)}/{len(per_variant)} kernels")

        dumps.compile_log = "\n".join(x for x in log if x is not None)
        return dumps


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin wrapper
    from ..cli import main as cli_main

    return cli_main((argv or sys.argv[1:]) + ["--backend", "hip"])
