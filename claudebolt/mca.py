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
# `# LLVM-MCA-BEGIN name` / `# LLVM-MCA-END [name]` — the standard llvm-mca markers.
# In HIP source: `asm volatile("# LLVM-MCA-BEGIN mainloop")`.
_MCA_BEGIN_RE = re.compile(r"#\s*LLVM-MCA-BEGIN\s*(?P<name>\S*)")
_MCA_END_RE = re.compile(r"#\s*LLVM-MCA-END\b")


def extract_mca_markers(
    asm_text: str, kernel: str | None = None
) -> list[tuple[str, str, dict[str, Any]]]:
    """Find ``# LLVM-MCA-BEGIN name`` / ``# LLVM-MCA-END`` regions.

    Returns a list of ``(name, body, info)`` for each marked region.  If the
    assembly has no markers, returns an empty list — the caller should fall back
    to heuristic detection.

    When `kernel` is given, only markers inside that kernel's body (between its
    label and ``.Lfunc_end``) are considered — otherwise all kernels share the
    same first marker and produce identical MCA results.

    In HIP source, users inject markers with:
    ``asm volatile("# LLVM-MCA-BEGIN mainloop");``
    ``asm volatile("# LLVM-MCA-END mainloop");``
    These survive compilation and appear as comments in ``stage_final.s``.
    """
    # scope to this kernel's body if a symbol is given
    if kernel:
        all_lines = asm_text.split("\n")
        meta_at = next(
            (i for i, ln in enumerate(all_lines) if ln.strip().startswith(".amdgpu_metadata")),
            len(all_lines),
        )
        labels = [(i, m.group("name")) for i, ln in enumerate(all_lines) if (m := _LABEL_RE.match(ln))]
        starts = [i for i, name in labels if name == kernel]
        if starts:
            end = next(
                (i for i in range(starts[0] + 1, len(all_lines))
                 if all_lines[i].strip().startswith(".Lfunc_end")),
                len(all_lines),
            )
            lines = all_lines[starts[0]:end]
        else:
            lines = all_lines
    else:
        lines = asm_text.split("\n")
    regions: list[tuple[str, str, dict[str, Any]]] = []
    stack: list[tuple[str, int]] = []  # (name, start_line_index)
    for i, ln in enumerate(lines):
        mb = _MCA_BEGIN_RE.search(ln)
        if mb:
            stack.append((mb.group("name") or f"region_{len(regions)}", i))
            continue
        me = _MCA_END_RE.search(ln)
        if me and stack:
            name, start = stack.pop()
            body_lines = []
            for j in range(start + 1, i):
                stripped = lines[j].strip()
                if not stripped or stripped.startswith(";") or stripped.startswith("//"):
                    continue
                if _DIRECTIVE_RE.match(lines[j]) and not _LABEL_RE.match(lines[j]):
                    continue
                if _LABEL_RE.match(lines[j]):
                    continue
                body_lines.append(stripped.split(";")[0].rstrip())
            body = "\n".join(body_lines) + ("\n" if body_lines else "")
            regions.append((name, body, {
                "found": True,
                "label": name,
                "instructions": len(body_lines),
                "kind": "mca-marker",
            }))
    return regions


def extract_kernel_body(asm_text: str, kernel: str | None = None) -> str:
    """Reduce GCN assembly to the plain instruction stream of one kernel.

    `llvm-mca` chokes on the ``.amdhsa_*`` / ``.amdgpu_metadata`` directives
    that ``hipcc -S`` emits, so only instructions between the kernel label and
    its ``.Lfunc_end`` are kept.  Falls back to the first kernel in the file.

    `kernel` should be the *mangled* symbol (the label emitted in the assembly);
    the C++ short name will not match.  If it is missing or does not match, the
    first real function label is used — never an assembler-local ``.L`` label
    nor anything inside the ``.amdgpu_metadata`` YAML note, which is not
    assembly and would otherwise be handed to `llvm-mca` verbatim.
    """
    lines = asm_text.split("\n")
    # everything past the metadata note is YAML, not instructions
    meta_at = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith(".amdgpu_metadata")),
        len(lines),
    )
    labels = [(i, m.group("name")) for i, ln in enumerate(lines) if (m := _LABEL_RE.match(ln))]
    starts = [i for i, name in labels if kernel and name == kernel]
    if not starts:
        # a real function label: not an assembler-local `.L*` and above the note
        starts = [i for i, name in labels if i < meta_at and not name.startswith(".")]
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


#: `s_branch .LBB0_5` / `s_cbranch_execz .LBB0_5` — the label is the last token
_BRANCH_RE = re.compile(r"^\s*(?P<op>s_branch|s_cbranch\w*)\s+(?P<target>[.\w$]+)")


def _kernel_region_lines(asm_text: str, kernel: str | None = None) -> list[str]:
    """The kernel's code lines, *keeping* labels and branches (dropping only
    directives, comments and blanks) so control flow can be recovered."""
    lines = asm_text.split("\n")
    meta_at = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith(".amdgpu_metadata")),
        len(lines),
    )
    labels = [(i, m.group("name")) for i, ln in enumerate(lines) if (m := _LABEL_RE.match(ln))]
    starts = [i for i, name in labels if kernel and name == kernel]
    if not starts:
        starts = [i for i, name in labels if i < meta_at and not name.startswith(".")]
    if not starts:
        return []

    out: list[str] = []
    for ln in lines[starts[0] + 1 :]:
        stripped = ln.strip()
        if stripped.startswith(".Lfunc_end"):
            break
        if not stripped or stripped.startswith(";"):
            continue
        # a label (incl. `.LBB0_5:`) is kept; every other directive is dropped
        if _DIRECTIVE_RE.match(ln) and not _LABEL_RE.match(ln):
            continue
        code = stripped.split(";")[0].rstrip()
        if code:
            out.append(code)
    return out


def extract_mainloop(asm_text: str, kernel: str | None = None) -> tuple[str, dict[str, Any]]:
    """Isolate the hottest loop body so `llvm-mca` analyses the steady state.

    A GPU kernel's throughput is dominated by its inner loop; running MCA over
    the whole function mixes one-off prologue/epilogue code into the numbers and
    makes the per-instruction port pressure meaningless.  We find loops by their
    back-edges — a branch whose target label sits *earlier* in the stream — and
    pick the one enclosing the most instructions (the software-pipelined
    mainloop, by far the largest in these kernels).

    Returns ``(body_without_labels, info)`` where ``info`` carries the loop
    label and instruction count, or ``{"found": False}`` if there is no loop
    (the caller then falls back to the whole-kernel body).
    """
    region = _kernel_region_lines(asm_text, kernel)
    if not region:
        return "", {"found": False}

    label_at: dict[str, int] = {}
    for i, ln in enumerate(region):
        m = _LABEL_RE.match(ln)
        if m:
            label_at[m.group("name")] = i

    best: tuple[int, int, int, str] | None = None  # (n_instr, start, end, label)
    for i, ln in enumerate(region):
        mb = _BRANCH_RE.match(ln)
        if not mb:
            continue
        j = label_at.get(mb.group("target"))
        if j is None or j >= i:
            continue  # forward branch or unknown target: not a loop back-edge
        n_instr = sum(1 for k in range(j + 1, i + 1) if not _LABEL_RE.match(region[k]))
        if best is None or n_instr > best[0]:
            best = (n_instr, j, i, mb.group("target"))
    if best is None:
        return "", {"found": False}

    n_instr, j, i, label = best
    body = [region[k] for k in range(j + 1, i + 1) if not _LABEL_RE.match(region[k])]
    return "\n".join(body) + "\n", {"found": True, "label": label, "instructions": n_instr}


def extract_label_region(
    asm_text: str, label: str, kernel: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Extract the block starting at `label` up to the next label or back-edge.

    This is the manual override for when the automatic mainloop heuristic picks
    the wrong region.  The body runs from the line after `label:` through either
    (a) a back-edge branch targeting `label` (if it is a loop), or (b) the next
    label at the same or outer scope, whichever comes first.

    ``label`` should include the dot: ``".LBB0_5"``.
    """
    region = _kernel_region_lines(asm_text, kernel)
    if not region:
        return "", {"found": False, "label": label}

    label_at: dict[str, int] = {}
    for i, ln in enumerate(region):
        m = _LABEL_RE.match(ln)
        if m:
            label_at[m.group("name")] = i

    start = label_at.get(label)
    if start is None:
        return "", {"found": False, "label": label,
                    "reason": f"label {label!r} not found in kernel",
                    "available_labels": sorted(label_at.keys())}

    # end: first back-edge to this label, else next top-level label, else end
    end = len(region)
    for i in range(start + 1, len(region)):
        mb = _BRANCH_RE.match(region[i])
        if mb and mb.group("target") == label:
            end = i + 1  # include the branch itself
            break
        m2 = _LABEL_RE.match(region[i])
        if m2 and not m2.group("name").startswith(".Ltmp"):
            end = i
            break

    body = [region[k] for k in range(start + 1, end) if not _LABEL_RE.match(region[k])]
    n_instr = len(body)
    is_loop = any(
        _BRANCH_RE.match(region[k]) and _BRANCH_RE.match(region[k]).group("target") == label
        for k in range(start + 1, end)
    )
    return "\n".join(body) + "\n", {
        "found": True, "label": label, "instructions": n_instr,
        "is_loop": is_loop,
    }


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
    result["resource_names"] = [r["name"] for r in result["resources"]]
    result["instructions"] = _parse_by_instruction(text, len(result["resources"]))
    summary = result["summary"]
    if summary.get("iterations") and summary.get("total_cycles"):
        summary["cycles_per_iteration"] = round(
            summary["total_cycles"] / summary["iterations"], 2
        )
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


# a per-instruction row from the Instruction Info table: three leading numbers
# (uOps, latency, RThroughput), then MayLoad/MayStore/HasSideEffects flags as
# bare `*`/`U` tokens, then the instruction text
_INFO_ROW_RE = re.compile(
    r"^\s*(?P<uops>\d+)\s+(?P<lat>\d+)\s+(?P<rt>[\d.]+)\s+(?P<rest>.+)$"
)


def _parse_instruction_info(text: str) -> list[dict[str, Any]]:
    """Per-instruction latency / throughput / uOps from the Instruction Info table."""
    lines = text.split("\n")
    hdr = next(
        (i for i, ln in enumerate(lines) if "[6]" in ln and ln.rstrip().endswith("Instructions:")),
        None,
    )
    if hdr is None:
        return []
    out: list[dict[str, Any]] = []
    for ln in lines[hdr + 1 :]:
        if not ln.strip():
            break
        m = _INFO_ROW_RE.match(ln)
        if not m:
            continue
        toks = m.group("rest").split()
        while toks and toks[0] in ("*", "U"):  # drop the boolean flag columns
            toks.pop(0)
        out.append(
            {
                "uops": int(m.group("uops")),
                "latency": int(m.group("lat")),
                "rthroughput": float(m.group("rt")),
                "text": " ".join(toks),
            }
        )
    return out


def _parse_by_instruction(text: str, n_res: int) -> list[dict[str, Any]]:
    """Per-instruction resource (execution-unit) pressure.

    This is the table the user cares about: for every instruction it shows how
    much pressure it puts on each hardware unit (``HWVALU``, ``HWVMEM`` ...),
    i.e. which execution port it maps to.  Merged with the latency/throughput
    from the Instruction Info table so one row has everything.
    """
    if n_res <= 0:
        return []
    lines = text.split("\n")
    start = next(
        (i for i, ln in enumerate(lines) if ln.startswith("Resource pressure by instruction:")),
        None,
    )
    if start is None:
        return []
    info = _parse_instruction_info(text)
    out: list[dict[str, Any]] = []
    for ln in lines[start + 2 :]:  # +1 is the `[0] [1] ... Instructions:` header
        if not ln.strip():
            break
        toks = ln.split()
        if len(toks) < n_res + 1:
            continue
        pressure = [None if t == "-" else float(t) for t in toks[:n_res]]
        row: dict[str, Any] = {"text": " ".join(toks[n_res:]), "pressure": pressure}
        if len(out) < len(info):  # same order in both tables
            row.update(
                uops=info[len(out)]["uops"],
                latency=info[len(out)]["latency"],
                rthroughput=info[len(out)]["rthroughput"],
            )
        out.append(row)
    return out


# --------------------------------------------------------------------------
# Running the tool
# --------------------------------------------------------------------------


def _run_one_region(
    tool: str,
    body: str,
    region: dict[str, Any],
    arch: str,
    triple: str,
    timeout: int,
) -> tuple[dict[str, Any], str]:
    """Pipe one region's instruction stream through `llvm-mca`."""
    if not body.strip():
        result = {
            "available": False,
            "reason": "could not isolate a kernel instruction stream from the assembly",
            "region": region,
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
        result = {"available": False, "reason": f"llvm-mca failed to run: {exc}", "region": region}
        return result, result["reason"] + "\n"

    parsed = parse_mca_output(proc.stdout, proc.stderr)
    parsed["tool"] = tool
    parsed["arch"] = arch
    parsed["region"] = region
    raw = proc.stdout
    if proc.stderr.strip():
        raw = f"{raw}\n; --- llvm-mca stderr ---\n{proc.stderr}"
    return parsed, raw


def _detect_regions(
    asm_text: str, kernel: str | None
) -> list[tuple[str, dict[str, Any]]]:
    """The ``(body, region)`` pairs to analyse, in priority order.

    (1) every ``# LLVM-MCA-BEGIN/END`` marked region in the source, else
    (2) the auto-detected mainloop, else (3) the whole kernel body.  Markers
    win because they are explicit; when present all of them are returned so the
    viewer can offer each as a selectable region.
    """
    markers = extract_mca_markers(asm_text, kernel=kernel)
    if markers:
        return [(body, region) for _, body, region in markers]

    body, region = extract_mainloop(asm_text, kernel)
    if body.strip():
        region["kind"] = "mainloop"
        region["auto_detected"] = True
        return [(body, region)]

    body = extract_kernel_body(asm_text, kernel)
    region = {"kind": "kernel", "found": False,
              "instructions": body.count("\n"), "auto_detected": True}
    return [(body, region)]


def run_mca(
    asm_text: str,
    arch: str,
    kernel: str | None = None,
    triple: str = "amdgcn-amd-amdhsa",
    tool: str | None = None,
    timeout: int = 120,
) -> tuple[dict[str, Any], str]:
    """Run `llvm-mca` over `asm_text`; return ``(structured_result, raw_output)``.

    When the source carries several ``# LLVM-MCA-BEGIN`` regions, each is
    analysed independently; the first is returned at the top level (so existing
    callers see one result) and the full list is attached under ``regions`` for
    the viewer's region selector.
    """
    tool = tool or find_tool("llvm-mca")
    if tool is None:
        result = {
            "available": False,
            "reason": "llvm-mca not found on PATH or in the ROCm/LLVM tool directories",
            "detail": "install llvm-<ver> or point CLAUDEBOLT_LLVM_MCA at the binary",
        }
        return result, result["reason"] + "\n"

    regions = _detect_regions(asm_text, kernel)
    parsed_regions: list[dict[str, Any]] = []
    raw_parts: list[str] = []
    for body, region in regions:
        parsed, raw = _run_one_region(tool, body, region, arch, triple, timeout)
        parsed_regions.append(parsed)
        label = region.get("label") or region.get("kind") or "region"
        raw_parts.append(f"; === region: {label} ===\n{raw}")

    # First region is the top-level result (backward compatible); the whole set
    # rides along under `regions` for the viewer.  Shallow-copy so the object in
    # `regions` is not the same one that carries the list (avoids a JSON cycle).
    primary = dict(parsed_regions[0])
    if len(parsed_regions) > 1:
        primary["regions"] = parsed_regions
    return primary, "\n".join(raw_parts)
