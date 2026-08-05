"""Run and parse `llvm-mca` for static throughput / port-pressure analysis.

`llvm-mca`'s AMDGPU support is the biggest known risk in this tool
(DESIGN.md §7.1): the binary may be missing entirely, or the requested
``-mcpu`` may have no scheduling model.  Every failure mode therefore returns a
structured ``{"available": False, "reason": ...}`` result that the viewer
renders as a banner — never an exception and never silent garbage.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

#: places ROCm and Debian/Ubuntu keep the LLVM tools
_TOOL_SEARCH_DIRS = [
    "/opt/rocm/lib/llvm/bin",
    "/usr/lib/llvm-18/bin",
    "/usr/lib/llvm-17/bin",
    "/usr/local/bin",
]


def find_tool(name: str, extra_dirs: list[str] | None = None) -> str | None:
    """Locate an LLVM tool on PATH or in the well-known ROCm/LLVM directories."""
    found = shutil.which(name)
    if found:
        return found
    for d in (extra_dirs or []) + _TOOL_SEARCH_DIRS:
        cand = Path(d) / name
        if cand.is_file():
            return str(cand)
    return None


# --------------------------------------------------------------------------
# Preparing the assembly
# --------------------------------------------------------------------------

_DIRECTIVE_RE = re.compile(r"^\s*\.")
# a label, optionally followed by an end-of-line comment: `tiny_add:  ; @tiny_add`
_LABEL_RE = re.compile(r"^\s*(?P<name>[\w.$]+):\s*(?:;.*)?$")


def extract_kernel_body(asm_text: str, kernel: str | None = None) -> str:
    """Reduce GCN assembly to the plain instruction stream of one kernel.

    `llvm-mca` chokes on the ``.amdhsa_*`` / ``.amdgpu_metadata`` directives
    that ``hipcc -S`` emits, so only instructions between the kernel label and
    its ``.Lfunc_end`` are kept.  Falls back to the first kernel in the file.
    """
    lines = asm_text.split("\n")
    labels = [(i, m.group("name")) for i, ln in enumerate(lines) if (m := _LABEL_RE.match(ln))]
    starts = [i for i, name in labels if kernel and name == kernel]
    if not starts:
        starts = [i for i, name in labels if not name.startswith((".", "_"))]
    if not starts:
        return ""

    out: list[str] = []
    for ln in lines[starts[0] + 1 :]:
        stripped = ln.strip()
        if stripped.startswith(".Lfunc_end"):
            break
        if not stripped or stripped.startswith(";") or _DIRECTIVE_RE.match(ln):
            continue
        if _LABEL_RE.match(ln):
            continue
        out.append(stripped.split(";")[0].rstrip())
    return "\n".join(out) + ("\n" if out else "")


# --------------------------------------------------------------------------
# Parsing llvm-mca output
# --------------------------------------------------------------------------

_SUMMARY_KEYS = {
    "Iterations": ("iterations", int),
    "Instructions": ("instructions", int),
    "Total Cycles": ("total_cycles", int),
    "Total uOps": ("total_uops", int),
    "Dispatch Width": ("dispatch_width", int),
    "uOps Per Cycle": ("uops_per_cycle", float),
    "IPC": ("ipc", float),
    "Block RThroughput": ("block_rthroughput", float),
}

_NO_MODEL_RE = re.compile(
    r"unable to find instruction-level scheduling information", re.I
)
_UNRECOGNIZED_CPU_RE = re.compile(r"'(?P<cpu>[\w.\-]+)' is not a recognized processor", re.I)


def parse_mca_output(text: str, stderr: str = "") -> dict[str, Any]:
    """Parse an `llvm-mca` report into a structured dict.

    The result always has an ``available`` key.  When the target has no
    scheduling model, ``available`` is ``False`` and ``reason`` explains why
    (DESIGN.md §7.1).
    """
    blob = f"{stderr}\n{text}"
    if _NO_MODEL_RE.search(blob):
        return {
            "available": False,
            "reason": "llvm-mca has no instruction-level scheduling model for this target",
            "detail": stderr.strip() or text.strip(),
        }

    result: dict[str, Any] = {"available": True, "summary": {}, "resources": [], "warnings": []}

    m = _UNRECOGNIZED_CPU_RE.search(blob)
    if m:
        result["warnings"].append(
            f"llvm-mca does not recognise processor '{m.group('cpu')}'; "
            "it fell back to a generic model — treat the numbers as approximate"
        )
        result["approximate"] = True

    for line in text.split("\n"):
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        spec = _SUMMARY_KEYS.get(key.strip())
        if not spec:
            continue
        name, kind = spec
        try:
            result["summary"][name] = kind(val.strip())
        except ValueError:
            continue

    if not result["summary"]:
        return {
            "available": False,
            "reason": "llvm-mca produced no summary block",
            "detail": (stderr.strip() or text.strip())[:2000],
        }

    result["resources"] = _parse_resource_pressure(text)
    summary = result["summary"]
    if summary.get("iterations") and summary.get("total_cycles"):
        summary["cycles_per_iteration"] = round(
            summary["total_cycles"] / summary["iterations"], 2
        )
    if summary.get("dispatch_width", 0) <= 1:
        result["warnings"].append(
            "dispatch width is 1 — the scheduling model for this target is likely "
            "a generic placeholder"
        )
        result["approximate"] = True
    return result


def _parse_resource_pressure(text: str) -> list[dict[str, Any]]:
    """Pair the ``Resources:`` legend with ``Resource pressure per iteration``."""
    names: dict[int, str] = {}
    for m in re.finditer(r"^\[(?P<idx>\d+)\]\s+-\s+(?P<name>\S+)\s*$", text, re.M):
        names[int(m.group("idx"))] = m.group("name")
    if not names:
        return []

    m = re.search(
        r"^Resource pressure per iteration:\s*\n(?P<hdr>.*)\n(?P<vals>.*)$", text, re.M
    )
    if not m:
        return []

    values = m.group("vals").split()
    out: list[dict[str, Any]] = []
    for idx in sorted(names):
        raw = values[idx] if idx < len(values) else "-"
        out.append(
            {
                "index": idx,
                "name": names[idx],
                "pressure": None if raw == "-" else float(raw),
            }
        )
    return out


# --------------------------------------------------------------------------
# Running the tool
# --------------------------------------------------------------------------


def run_mca(
    asm_text: str,
    arch: str,
    kernel: str | None = None,
    triple: str = "amdgcn-amd-amdhsa",
    tool: str | None = None,
    timeout: int = 120,
) -> tuple[dict[str, Any], str]:
    """Run `llvm-mca` over `asm_text`; return ``(structured_result, raw_output)``."""
    tool = tool or find_tool("llvm-mca")
    if tool is None:
        result = {
            "available": False,
            "reason": "llvm-mca not found on PATH or in the ROCm/LLVM tool directories",
            "detail": "install llvm-<ver> or point CLAUDEBOLT_LLVM_MCA at the binary",
        }
        return result, result["reason"] + "\n"

    body = extract_kernel_body(asm_text, kernel)
    if not body.strip():
        result = {
            "available": False,
            "reason": "could not isolate a kernel instruction stream from the assembly",
        }
        return result, result["reason"] + "\n"

    try:
        proc = subprocess.run(
            [tool, f"-mtriple={triple}", f"-mcpu={arch}", "-"],
            input=body,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result = {"available": False, "reason": f"llvm-mca failed to run: {exc}"}
        return result, result["reason"] + "\n"

    parsed = parse_mca_output(proc.stdout, proc.stderr)
    parsed["tool"] = tool
    parsed["arch"] = arch
    raw = proc.stdout
    if proc.stderr.strip():
        raw = f"{raw}\n; --- llvm-mca stderr ---\n{proc.stderr}"
    return parsed, raw
