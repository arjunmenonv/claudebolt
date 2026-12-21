"""CuTe-DSL backend: run a CUTLASS CuTe-DSL script and capture MLIR/PTX/SASS.

Like the Triton backend, CuTe-DSL compiles from inside Python, so claudebolt
never imports ``cutlass`` or ``cuda`` in the host process.  Instead it launches
the user's script in a subprocess through a small wrapper that:

1. Forces a cold compile with full debug/lineinfo artifacts written to a private
   temporary dump directory (``CUTE_DSL_NO_CACHE=1``, ``CUTE_DSL_LINEINFO=1``,
   ``CUTE_DSL_KEEP=ir,ir-debug,ptx,cubin``).
2. Monkeypatches ``cutlass.base_dsl.compiler.Compiler.compile`` to step through
   the expanded MLIR pass pipeline on a **clone** of the incoming module and
   emit ``// -----// IR Dump After <PrettyName> (<pass-arg>) //----- //``
   blocks to ``stderr``.  The original module is always passed untouched to
   ``orig_compile`` so the emitted ``.ptx`` and ``.cubin`` are 100% identical
   to stock CuTe-DSL.
3. Inspects the resulting ``.cubin`` (and ``.ptx``) with vendor NVIDIA CLI
   tools via :mod:`claudebolt.backends.nvidia_tools`.
"""

from __future__ import annotations

import inspect
import json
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

IR_LEVELS = ["cute", "cute_nvgpu", "nvvm"]

_LEVEL_EXT = {"cute": "mlir", "cute_nvgpu": "mlir", "nvvm": "mlir"}

# Stage boundaries inferred from MLIR `(pass-arg)` names (and human pass names).
# Covers both generic MLIR/CuTe-DSL spellings and the concrete CuTe-DSL 4.x
# `cute-to-nvvm` expansion observed on Blackwell (sm_100a).
_TO_CUTE_NVGPU = re.compile(
    r"nvgpu-optimization|convert-cute-types-in-scf-ops|convert-cute-to-core",
    re.I,
)
_TO_NVVM = re.compile(
    r"nvvm-attach-target|cuda-compute-target|convert-.*-to-llvm|"
    r"one-shot-convert-to-llvm|gpu-to-nvvm|cute-module-to-binary|"
    r"gpu-module-to-binary|cuda-to-binary|cuda-to-llvm",
    re.I,
)

# Passes that lower directly to binary/target artifacts; stop clone-stepping
# before running them so stepping stays fast and emits only readable MLIR.
_BINARY_STOP_TOKENS = (
    "cute-module-to-binary",
    "gpu-module-to-binary",
    "cuda-to-binary",
)

_ARCH_SUFFIX_RE = re.compile(r"\.sm_[0-9a-z]+$", re.I)


# --------------------------------------------------------------------------
# Pipeline helpers (also embedded verbatim into the subprocess launcher shim)
# --------------------------------------------------------------------------


def _split_mlir_pipeline(pipeline_str: str) -> list[str]:
    """Split an MLIR textual pass pipeline into top-level pass specs.

    Strips an optional outer ``builtin.module(...)`` wrapper and splits on
    top-level commas while respecting ``{...}``, ``(...)``, ``<...>``, and
    quoted strings.
    """
    s = pipeline_str.strip()
    if s.startswith("builtin.module(") and s.endswith(")"):
        # Verify the opening '(' matches the final ')' before stripping.
        depth = 0
        in_str = False
        escaped = False
        matched_end = -1
        for idx in range(len("builtin.module(") - 1, len(s)):
            ch = s[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    matched_end = idx
                    break
        if matched_end == len(s) - 1:
            s = s[len("builtin.module(") : -1]

    parts: list[str] = []
    buf: list[str] = []
    paren = brace = angle = 0
    in_str = False
    escaped = False
    for ch in s:
        if in_str:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "(":
            paren += 1
            buf.append(ch)
        elif ch == ")":
            paren = max(0, paren - 1)
            buf.append(ch)
        elif ch == "{":
            brace += 1
            buf.append(ch)
        elif ch == "}":
            brace = max(0, brace - 1)
            buf.append(ch)
        elif ch == "<":
            angle += 1
            buf.append(ch)
        elif ch == ">":
            angle = max(0, angle - 1)
            buf.append(ch)
        elif ch == "," and paren == 0 and brace == 0 and angle == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)

    item = "".join(buf).strip()
    if item:
        parts.append(item)
    return parts


def _pass_arg_and_name(pass_spec: str) -> tuple[str, str]:
    """Derive ``(pass_arg, PrettyName)`` from one MLIR pass specification."""
    head = pass_spec.strip()
    # Unwrap nested op anchors such as `gpu.module(cuda-compute-target{...})`
    # so `parse_passes`'s `(pass-arg)` regex parses cleanly.
    while "(" in head and head.endswith(")"):
        open_idx = head.find("(")
        prefix = head[:open_idx].strip()
        if "{" in prefix:
            break
        inner = head[open_idx + 1 : -1].strip()
        if "," in inner:
            break
        head = inner
    arg = head.split("{", 1)[0].strip()
    arg = re.sub(r"[^A-Za-z0-9_.-]+", "-", arg).strip("-") or "pass"
    pretty = "".join(part.capitalize() for part in re.split(r"[-_.]+", arg) if part) or "Pass"
    return arg, pretty


# --------------------------------------------------------------------------
# Environment & launcher shim
# --------------------------------------------------------------------------


def dump_env(
    dump_dir: Path | str,
    cache_dir: Path | str,
    *,
    arch: str | None = None,
    base: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the subprocess environment that makes CuTe-DSL dump artifacts."""
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "CUTE_DSL_NO_CACHE": "1",
            "CUTE_DSL_CACHE_DIR": str(cache_dir),
            "CUTE_DSL_DUMP_DIR": str(dump_dir),
            "CUTE_DSL_KEEP": "ir,ir-debug,ptx,cubin",
            "CUTE_DSL_LINEINFO": "1",
            "CUTE_DSL_ARCH": nvidia_tools.normalize_ptx_arch(arch),
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def build_launcher_script(
    script: Path,
    extra_args: list[str] | None = None,
    *,
    run_passes: bool = True,
) -> str:
    """Return Python source for the subprocess shim that drives `script`."""
    split_src = inspect.getsource(_split_mlir_pipeline)
    name_src = inspect.getsource(_pass_arg_and_name)
    config_json = json.dumps(
        {
            "script": str(script),
            "args": list(extra_args or ()),
            "run_passes": bool(run_passes),
            "stop_tokens": list(_BINARY_STOP_TOKENS),
        }
    )
    return f"""\
import json
import os
import re
import runpy
import sys

_CFG = json.loads({config_json!r})

{split_src}

{name_src}

def _emit_ir(pretty, arg, text, phase="After"):
    sys.stderr.write(f"// -----// IR Dump {{phase}} {{pretty}} ({{arg}}) //----- //\\n")
    sys.stderr.write(text.rstrip("\\n") + "\\n")
    sys.stderr.flush()

def _dump_stepped_pipeline(compiler, module, pipeline, ir_mod):
    cleaned = pipeline.strip()
    if cleaned == "builtin.module(canonicalize,cse)":
        return
    try:
        expanded = str(compiler.passmanager.PassManager.parse(pipeline))
    except Exception as exc:
        sys.stderr.write(f"[claudebolt] could not expand pipeline for dump: {{exc}}\\n")
        return

    passes = _split_mlir_pipeline(expanded)
    if len(passes) <= 1:
        return

    try:
        initial_asm = module.operation.get_asm(enable_debug_info=True, large_elements_limit=16)
    except Exception:
        initial_asm = str(module)

    try:
        clone = ir_mod.Module.parse(module.operation.get_asm(enable_debug_info=True))
    except Exception as dbg_exc:
        sys.stderr.write(
            f"[claudebolt] warning: debug-info MLIR clone failed ({{dbg_exc}}); "
            "falling back to str(module) (Python source locs will be lost in pass dumps)\\n"
        )
        try:
            clone = ir_mod.Module.parse(str(module))
        except Exception as exc:
            sys.stderr.write(f"[claudebolt] could not clone MLIR module for dump: {{exc}}\\n")
            return

    _emit_ir("CuTeInitial", "cute-initial", initial_asm, phase="Before")

    stop_tokens = tuple(_CFG["stop_tokens"])
    skipped = []
    for idx, p_str in enumerate(passes):
        arg, pretty = _pass_arg_and_name(p_str)
        if any(tok in p_str for tok in stop_tokens):
            sys.stderr.write(f"[claudebolt] stopped clone pass dump before {{arg}}\\n")
            break
        try:
            pm = compiler.passmanager.PassManager.parse(f"builtin.module({{p_str}})")
        except Exception:
            skipped.append(arg)
            continue
        try:
            pm.run(clone.operation)
        except Exception as exc:
            sys.stderr.write(
                f"[claudebolt] stopped clone pass dump at {{arg}} "
                f"(pass {{idx}}/{{len(passes)}}): {{exc}}\\n"
            )
            break
        try:
            asm = clone.operation.get_asm(enable_debug_info=True, large_elements_limit=16)
        except Exception:
            asm = str(clone)
        _emit_ir(pretty, arg, asm, phase="After")

    if skipped:
        sys.stderr.write(
            "[claudebolt] skipped internal unregistered passes during clone dump: "
            + ", ".join(skipped)
            + "\\n"
        )

def _install_hook():
    if not _CFG["run_passes"]:
        return
    try:
        import cutlass.base_dsl.compiler as _cb_compiler
        from cutlass._mlir import ir as _cb_ir
    except ImportError:
        return

    _orig_compile = _cb_compiler.Compiler.compile

    def _patched_compile(self, module, pipeline, *args, **kwargs):
        try:
            _dump_stepped_pipeline(self, module, pipeline, _cb_ir)
        except Exception as exc:
            sys.stderr.write(f"[claudebolt] pass-dump hook failed: {{exc}}\\n")
        return _orig_compile(self, module, pipeline, *args, **kwargs)

    _cb_compiler.Compiler.compile = _patched_compile

def _main():
    _install_hook()
    script = _CFG["script"]
    script_dir = os.path.dirname(script)
    if script_dir and script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [script, *_CFG["args"]]
    runpy.run_path(script, run_name="__main__")

if __name__ == "__main__":
    _main()
"""


# --------------------------------------------------------------------------
# Discovering dumped artifacts
# --------------------------------------------------------------------------


@dataclass
class CuteArtifact:
    """One compiled CuTe-DSL function's dumped artifacts."""

    name: str
    cubin: Path | None = None
    ptx: Path | None = None
    mlir: Path | None = None
    mlir_clean: Path | None = None

    @property
    def preferred_mlir(self) -> Path | None:
        return self.mlir or self.mlir_clean

    @property
    def weight(self) -> tuple[int, int, int]:
        cubin_sz = self.cubin.stat().st_size if self.cubin and self.cubin.is_file() else 0
        ptx_sz = self.ptx.stat().st_size if self.ptx and self.ptx.is_file() else 0
        mlir_p = self.preferred_mlir
        mlir_sz = mlir_p.stat().st_size if mlir_p and mlir_p.is_file() else 0
        return (cubin_sz, ptx_sz, mlir_sz)


def _group_key(path: Path) -> str:
    stem = path.stem
    ext = path.suffix.lower()
    if ext in (".cubin", ".ptx"):
        stem = _ARCH_SUFFIX_RE.sub("", stem)
        return stem
    if ext == ".mlir":
        if stem.startswith("cute_dsl_"):
            stem = stem[len("cute_dsl_") :]
        if stem.endswith("_clean"):
            stem = stem[: -len("_clean")]
        return stem
    return stem


def discover_artifacts(dump_dir: Path | str) -> list[CuteArtifact]:
    """Group files in ``CUTE_DSL_DUMP_DIR`` into `CuteArtifact` entries."""
    root = Path(dump_dir)
    if not root.is_dir():
        return []

    groups: dict[str, CuteArtifact] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in (".cubin", ".ptx", ".mlir"):
            continue
        key = _group_key(path)
        art = groups.setdefault(key, CuteArtifact(name=key))
        if ext == ".cubin":
            if art.cubin is None or path.stat().st_size > art.cubin.stat().st_size:
                art.cubin = path
        elif ext == ".ptx":
            if art.ptx is None or path.stat().st_size > art.ptx.stat().st_size:
                art.ptx = path
        elif ext == ".mlir":
            if path.stem.endswith("_clean"):
                art.mlir_clean = path
            else:
                art.mlir = path

    return list(groups.values())


def select_artifact(artifacts: list[CuteArtifact], want: str | None = None) -> CuteArtifact:
    """Select the requested artifact (exact or substring match), else largest."""
    if not artifacts:
        raise ClaudeboltError(
            "the CuTe-DSL script ran but dumped no .mlir/.ptx/.cubin artifacts.\n"
            "  - does it call cute.compile(...) or launch a @cute.jit kernel?\n"
            "  - check that CUTE_DSL_KEEP/CUTE_DSL_DUMP_DIR are honoured by this CUTLASS version"
        )
    if want:
        for art in artifacts:
            if art.name == want:
                return art
        matches = [art for art in artifacts if want in art.name]
        if matches:
            return max(matches, key=lambda a: a.weight)
        names = ", ".join(sorted(a.name for a in artifacts))
        raise ClaudeboltError(f"no compiled CuTe-DSL artifact matching {want!r}; found: {names}")
    return max(artifacts, key=lambda a: a.weight)


# --------------------------------------------------------------------------
# IR level classification
# --------------------------------------------------------------------------


def classify_levels(entries: list) -> None:
    """Label each MLIR pass entry with ``cute`` / ``cute_nvgpu`` / ``nvvm``."""
    level = "cute"
    for e in entries:
        if e.level != "mlir":
            continue
        text = f"{e.name} {getattr(e, 'arg', '')}"
        if getattr(e, "arg", "") == "cute-initial" or e.name == "CuTeInitial":
            level = "cute"
        elif _TO_NVVM.search(text):
            level = "nvvm"
        elif level == "cute" and _TO_CUTE_NVGPU.search(text):
            level = "cute_nvgpu"
        e.level = level


# --------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------


class CuteDslBackend(Backend):
    """Collect a CUTLASS CuTe-DSL kernel's MLIR passes, PTX, SASS and resources."""

    name = "cute"
    ir_levels = list(IR_LEVELS)
    pass_dump_format = "mlir"
    level_ext = dict(_LEVEL_EXT)

    @staticmethod
    def _python() -> str:
        return os.environ.get("CLAUDEBOLT_PYTHON") or sys.executable or "python3"

    def available(self) -> bool:
        """Whether the interpreter we would launch can import ``cutlass.cute``."""
        try:
            proc = subprocess.run(
                [self._python(), "-c", "import cutlass.cute"],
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

        arch = nvidia_tools.normalize_ptx_arch(opts.arch)
        keep = opts.backend_options.get("keep_cache")
        work_dir = Path(tempfile.mkdtemp(prefix="claudebolt-cute-"))
        cache_dir = work_dir / "cache"
        dump_dir = work_dir / "dump"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dump_dir.mkdir(parents=True, exist_ok=True)
        launcher_path = work_dir / "_claudebolt_cute_launcher.py"

        try:
            launcher_path.write_text(
                build_launcher_script(script, opts.extra_flags, run_passes=opts.run_passes)
            )
            proc, log = self._run_launcher(launcher_path, script, dump_dir, cache_dir, arch, opts)
            artifacts = discover_artifacts(dump_dir)
            if not artifacts and proc.returncode != 0:
                raise ClaudeboltError(
                    f"the CuTe-DSL script exited with status {proc.returncode} and "
                    f"dumped nothing.\n{_tail(proc.stderr, 40)}"
                )
            art = select_artifact(artifacts, opts.kernel_name)
            return self._build_dumps(art, artifacts, proc, log, opts, script, arch)
        finally:
            if keep:
                print(f"cute-dsl artifacts kept at {work_dir}")
            else:
                shutil.rmtree(work_dir, ignore_errors=True)

    # -- internals ------------------------------------------------------

    def _run_launcher(
        self,
        launcher_path: Path,
        script: Path,
        dump_dir: Path,
        cache_dir: Path,
        arch: str,
        opts: Opts,
    ) -> tuple[subprocess.CompletedProcess[str], str]:
        argv = [self._python(), str(launcher_path)]
        env = dump_env(dump_dir, cache_dir, arch=arch)
        log = [
            f"$ {' '.join(argv)}  # script={script}",
            f"# CUTE_DSL_ARCH={arch}",
            f"# CUTE_DSL_DUMP_DIR={dump_dir}",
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
                f"the CuTe-DSL script did not finish within {opts.timeout}s "
                "(raise it with --timeout)"
            ) from None

        log.append(f"# exit status {proc.returncode}")
        if proc.stdout:
            log += ["--- stdout ---", proc.stdout.rstrip()]
        return proc, "\n".join(log) + "\n"

    def _build_dumps(
        self,
        art: CuteArtifact,
        artifacts: list[CuteArtifact],
        proc: subprocess.CompletedProcess[str],
        log: str,
        opts: Opts,
        script: Path,
        arch: str,
    ) -> RawDumps:
        script_text = script.read_text(errors="replace")
        source_regions = parse_source_regions(script_text, str(script))

        ptx_text = art.ptx.read_text(errors="replace") if art.ptx and art.ptx.is_file() else ""
        mlir_path = art.preferred_mlir
        mlir_text = mlir_path.read_text(errors="replace") if mlir_path and mlir_path.is_file() else ""

        # Best-effort compile-time dynamic SMEM extraction from the selected
        # kernel's own CuTe MLIR launch config (do not fall back to stderr IR
        # dumps, which can contain other kernels).
        dyn_smem = 0
        dyn_matches = [
            int(v)
            for v in re.findall(r"dynamicSmemBytes\s*=\s*%c(\d+)_i\d+", mlir_text)
        ]
        if dyn_matches:
            dyn_smem = max(dyn_matches)

        cubin_path = art.cubin or Path(f"<missing:{art.name}.cubin>")
        stages, resources, sass_artifact, tool_versions = nvidia_tools.analyze_cubin(
            cubin_path,
            arch=arch,
            ptx_text=ptx_text,
            block_threads=opts.backend_options.get("block_threads"),
            kernel_name=opts.kernel_name,
            source_regions=source_regions,
            base_dir=str(script.parent),
            dynamic_smem_bytes=dyn_smem,
            run_disasm=opts.run_disasm,
            timeout=opts.timeout,
        )

        if mlir_text.strip():
            stages["cute"] = mlir_text
        if ptx_text.strip() and "ptx" not in stages:
            stages["ptx"] = ptx_text

        stderr_text = proc.stderr or ""
        raw_pass_dump = stderr_text if opts.run_passes else ""
        if opts.run_passes and "IR Dump" not in raw_pass_dump:
            log += (
                "\nwarning: CuTe-DSL pass-dump hook produced no 'IR Dump' markers; "
                "the Passes tab will be empty.\n"
            )

        # Preserve any `[claudebolt]` diagnostic lines from stderr in compile_log.
        hook_notes = [ln for ln in stderr_text.splitlines() if ln.startswith("[claudebolt]")]
        if hook_notes:
            log += "--- pass-dump notes ---\n" + "\n".join(hook_notes) + "\n"

        skipped_passes: list[str] = []
        for ln in hook_notes:
            m_skip = re.search(
                r"skipped internal unregistered passes during clone dump:\s*(.+)$", ln
            )
            if m_skip:
                skipped_passes.extend(
                    p.strip() for p in m_skip.group(1).split(",") if p.strip()
                )

        # Prefer the real cubin/res-usage primary kernel name when available.
        kernel_name = (
            opts.kernel_name
            or resources.get("primary")
            or (
                sass_artifact["functions"][0]["name"]
                if sass_artifact.get("available") and sass_artifact.get("functions")
                else art.name
            )
        )

        meta: dict[str, Any] = {
            "source": str(script),
            "base_dir": str(script.parent),
            "source_roots": [str(script.parent)],
            "arch": arch,
            "kernels_compiled": sorted(a.name for a in artifacts),
            "tool_versions": tool_versions,
            "source_regions": source_regions,
            "cute_files": {
                "cubin": art.cubin.name if art.cubin else "",
                "ptx": art.ptx.name if art.ptx else "",
                "mlir": mlir_path.name if mlir_path else "",
            },
            "cute_skipped_passes": skipped_passes,
            "cute_dump_diverged": bool(skipped_passes),
            "exit_status": proc.returncode,
        }

        return RawDumps(
            backend=self.name,
            ir_levels=list(IR_LEVELS),
            kernel_name=kernel_name,
            pass_dump_format=self.pass_dump_format,
            raw_pass_dump=raw_pass_dump,
            compile_log=log,
            stages=stages,
            resources=resources,
            sass=sass_artifact,
            level_ext=dict(self.level_ext),
            level_classifier=classify_levels,
            meta=meta,
        )


def _tail(text: str, lines: int) -> str:
    out = (text or "").rstrip().split("\n")
    return "\n".join(out[-lines:])
