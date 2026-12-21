"""Shared NVIDIA toolchain helper (collection half only).

Never imported by the offline analysis/viewer modules (`viewer.py`,
`collect.py`, `parse_passes.py`, `sass.py`, `resources.py`, `debuginfo.py`).
Only imported lazily by the NVIDIA DSL backends (`cutile.py`, `cute_dsl.py`,
`triton.py`).

Important `nvdisasm` quirk: `-plr` silently ignores `-g`, `-gi`, and `-gp`.
Therefore `analyze_cubin` runs `-c -gi -gp -hex` and `-c -plr -lrm=narrow` as
separate subprocesses and joins them by `(function, pc)` inside `sass.py`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .. import resources as resources_mod
from .. import sass as sass_mod

_CUDA_SEARCH_DIRS = (
    "/usr/local/cuda/bin",
    "/usr/local/bin",
)

_CUDA_VERSION_RE = re.compile(r"release\s+(\d+\.\d+(?:,\s*V[\d.]+)?)", re.I)


def find_nvidia_tool(name: str, extra_dirs: list[str] | None = None) -> str | None:
    """Locate an NVIDIA CLI tool on PATH or in standard CUDA directories."""
    found = shutil.which(name)
    if found:
        return found
    for d in (*(extra_dirs or ()), *_CUDA_SEARCH_DIRS):
        cand = Path(d) / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def tool_version(exe: str | None) -> str:
    """Best-effort version string for an NVIDIA CLI tool."""
    if not exe:
        return ""
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (proc.stdout or proc.stderr or "").strip()
    m = _CUDA_VERSION_RE.search(text)
    if m:
        return m.group(1)
    for ln in text.splitlines():
        if ln.strip():
            return ln.strip()[:120]
    return ""


def _run_tool(cmd: list[str], timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def analyze_cubin(
    cubin_path: Path | str,
    *,
    arch: str | None = None,
    ptx_text: str = "",
    ptxas_log: str = "",
    block_threads: int | None = None,
    kernel_name: str | None = None,
    source_regions: list[dict[str, Any]] | None = None,
    base_dir: str | None = None,
    dynamic_smem_bytes: int = 0,
    run_disasm: bool = True,
    timeout: int = 120,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any], dict[str, str]]:
    """Inspect a compiled `.cubin` using vendor-deterministic NVIDIA tools.

    Returns ``(stages, resources, sass_artifact, tool_versions)``.
    Missing tools degrade gracefully (never crash collection).
    """
    cubin = Path(cubin_path)
    stages: dict[str, str] = {}
    tool_versions: dict[str, str] = {}

    if not cubin.is_file():
        return (
            stages,
            {"vendor": "nvidia", "arch": arch or "", "kernels": [], "warnings": [
                {"kind": "no_metadata", "kernel": "", "text": f"cubin not found: {cubin}"}
            ]},
            {"available": False, "reason": f"cubin not found: {cubin}"},
            tool_versions,
        )

    nvdisasm = find_nvidia_tool("nvdisasm")
    cuobjdump = find_nvidia_tool("cuobjdump")
    ptxas = find_nvidia_tool("ptxas")
    if nvdisasm:
        tool_versions["nvdisasm"] = tool_version(nvdisasm)
    if cuobjdump:
        tool_versions["cuobjdump"] = tool_version(cuobjdump)
    if ptxas:
        tool_versions["ptxas"] = tool_version(ptxas)

    nvdisasm_text = ""
    plr_text = ""
    bbcfg_dot = ""
    json_text = ""
    res_usage_text = ""

    if run_disasm and nvdisasm:
        # Call 1: annotated disassembly with source inline stacks, PTX line refs & hex encodings.
        rc, out, _err = _run_tool([nvdisasm, "-c", "-gi", "-gp", "-hex", str(cubin)], timeout=timeout)
        if rc == 0 and out.strip():
            nvdisasm_text = out
            stages["sass"] = out
        # Call 2: register life ranges (separate call because -plr disables -g/-gi/-gp!).
        rc, out, _err = _run_tool([nvdisasm, "-c", "-plr", "-lrm=narrow", str(cubin)], timeout=timeout)
        if rc == 0 and out.strip():
            plr_text = out
        # Call 3: basic-block CFG with PC offsets in DOT format.
        rc, out, _err = _run_tool([nvdisasm, "-c", "-bbcfg", "-poff", str(cubin)], timeout=timeout)
        if rc == 0 and out.strip():
            bbcfg_dot = out
        # Call 4: structured JSON disassembly for cross-tool count verification.
        rc, out, _err = _run_tool([nvdisasm, "--emit-json", "--annotate", str(cubin)], timeout=timeout)
        if rc == 0 and out.strip():
            json_text = out
        else:
            rc, out, _err = _run_tool([nvdisasm, "--emit-json", str(cubin)], timeout=timeout)
            if rc == 0 and out.strip():
                json_text = out

    if cuobjdump:
        rc, out, _err = _run_tool([cuobjdump, "-res-usage", str(cubin)], timeout=timeout)
        if rc == 0 and out.strip():
            res_usage_text = out

    if nvdisasm_text:
        sass_artifact = sass_mod.build_sass_artifact(
            nvdisasm_text=nvdisasm_text,
            plr_text=plr_text,
            bbcfg_dot=bbcfg_dot,
            json_text=json_text,
            source_regions=source_regions,
            base_dir=base_dir,
        )
    elif not nvdisasm:
        sass_artifact = {"available": False, "reason": "nvdisasm not found on PATH"}
    elif not run_disasm:
        sass_artifact = {"available": False, "reason": "disassembly skipped (--no-disasm)"}
    else:
        sass_artifact = {"available": False, "reason": f"nvdisasm returned empty output for {cubin.name}"}

    # Extract per-kernel live-register peaks for resources.json
    liveness_peaks: dict[str, dict[str, int]] = {}
    if sass_artifact.get("available"):
        for fn in sass_artifact.get("functions", []):
            peaks = fn.get("peaks") or {}
            if peaks:
                liveness_peaks[fn["name"]] = {
                    "gpr": int(peaks.get("GPR", 0)),
                    "ugpr": int(peaks.get("UGPR", 0)),
                    "pred": int(peaks.get("PRED", 0)),
                }

    resolved_arch = arch or sass_artifact.get("target") or None
    if res_usage_text or ptxas_log:
        res_dict = resources_mod.collect_nvidia_resources(
            res_usage_text=res_usage_text,
            arch=resolved_arch,
            block_threads=block_threads,
            ptxas_log=ptxas_log,
            liveness_peaks=liveness_peaks or None,
            kernel_name=kernel_name,
            ptx_text=ptx_text,
            dynamic_smem_bytes=dynamic_smem_bytes,
        )
    else:
        res_dict = {
            "vendor": "nvidia",
            "arch": resolved_arch or "",
            "kernels": [],
            "warnings": [
                {
                    "kind": "no_metadata",
                    "kernel": "",
                    "text": "cuobjdump -res-usage unavailable or returned no output",
                }
            ],
        }
    if res_usage_text:
        res_dict["res_usage_raw"] = res_usage_text
    if ptxas_log:
        res_dict["ptxas_log"] = ptxas_log

    if ptx_text.strip():
        stages["ptx"] = ptx_text

    return stages, res_dict, sass_artifact, tool_versions


def run_tileiras_remarks(
    bytecode_path: Path | str,
    arch: str,
    out_cubin: Path | str,
    *,
    tileiras_exe: str | None = None,
    lineinfo: bool = True,
    opt_level: int = 3,
    timeout: int = 180,
) -> tuple[int, list[dict[str, Any]], str, str]:
    """Run prod `tileiras` with `--remarks=all --remark-format=yaml` on a `.tileirbc`."""
    exe = tileiras_exe or find_nvidia_tool("tileiras")
    if not exe:
        return -1, [], "", "tileiras not found on PATH"
    with tempfile.TemporaryDirectory(prefix="claudebolt-remarks-") as td:
        yaml_path = Path(td) / "tileir_remarks.yaml"
        cmd = [
            exe,
            f"--gpu-name={arch}",
            f"--opt-level={opt_level}",
            "--remarks=all",
            "--remark-format=yaml",
            f"--remarks-output-file={yaml_path}",
        ]
        if lineinfo:
            cmd.append("--lineinfo")
        cmd += [str(bytecode_path), "-o", str(out_cubin)]
        rc, out, err = _run_tool(cmd, timeout=timeout)
        remarks: list[dict[str, Any]] = []
        if yaml_path.is_file():
            remarks = sass_mod.parse_tileiras_remarks(yaml_path.read_text(errors="replace"))
        log_parts = [f"$ {' '.join(cmd)}", f"# exit status {rc}"]
        if out.strip():
            log_parts.append(out.strip())
        if err.strip():
            log_parts.append(err.strip())
        return rc, remarks, "\n".join(log_parts), ""


def normalize_tileiras_arch(arch: str | None) -> str:
    """`tileiras` takes `sm_100` (not `sm_100a`) for `--gpu-name`."""
    if not arch:
        return "sm_100"
    a = arch.strip().lower()
    if a.startswith("compute_"):
        a = "sm_" + a[len("compute_"):]
    if not a.startswith("sm_") and a.isdigit():
        a = f"sm_{a}"
    if a.endswith(("a", "f")) and a[:-1].startswith("sm_"):
        a = a[:-1]
    return a


def normalize_ptx_arch(arch: str | None) -> str:
    """Normalize PTX target arch; preserve explicit ``sm_90``/``sm_100`` vs ``*a``."""
    if not arch:
        return "sm_100a"
    a = arch.strip().lower()
    if a.startswith("compute_"):
        a = "sm_" + a[len("compute_"):]
    if not a.startswith("sm_") and a.isdigit():
        a = f"sm_{a}"
    return a
