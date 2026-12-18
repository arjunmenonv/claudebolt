#!/usr/bin/env python3
"""Static structural statistics for AMDGPU (GCN / RDNA / CDNA) kernel assembly.

This turns the hand-wavy "the drain block got split and interleaved" kind of
claim into reproducible numbers.  Given a claudebolt run directory, a raw
``stage_final.s``, or an ``mca.json``, it reports:

  (a) **basic-block inventory** — block count, size histogram, the largest
      blocks, and a *role* tag per block (``mma`` / ``mma+mem`` / ``lds`` /
      ``global`` / ``control`` / ``valu`` / ``salu``) derived purely from its
      instruction mix.  ``mma+mem`` blocks are the direct evidence for
      "compute interleaved with memory".

  (b) **branch & EXEC-mask inventory** — every ``s_cbranch_execz/execnz``,
      ``s_cbranch_vccz/vccnz``, ``s_cbranch_scc0/1``, ``s_branch`` and the
      ``s_*saveexec`` / exec-restore pairs that implement ``if (cond)`` masking.
      This is what you look at to see whether the condition checks are still in
      the mainloop.

  (c) **region instruction-class mix** — MMA / DOT / LDS / GLOBAL / VALU / SALU
      / EXEC / BRANCH / WAIT / BARRIER counts for a chosen region, so you can
      see drain-type memory ops (ds_load gathers, global_store) that migrated
      into the mainloop.

  (d) **MMA<->memory interleaving** — for every MMA op, the distance to the
      nearest LDS and nearest GLOBAL op; the longest run of MMA ops with no
      memory op between them (monolithic-ness); and the number of LDS / GLOBAL
      / VALU ops that appear *after the last MMA* in the region (the drain
      tail).

Nothing here is specific to one kernel: instructions are bucketed only by
opcode family, and regions are selected with the *same* logic ``claudebolt``'s
``mca.py`` uses (LLVM-MCA markers > auto-detected mainloop > whole kernel), so
these numbers line up with the MCA tab.

Examples
--------
    # a whole claudebolt run (uses <dir>/stage_final.s, first kernel)
    python3 scripts/amdgpu_asm_stats.py artifacts/ldspipe_c256_f16

    # a specific instantiation, mainloop region, JSON out
    python3 scripts/amdgpu_asm_stats.py artifacts/ldspipe_c256_f16 \
        --kernel _ZN4conv...Li0EEE... --region auto --json

    # diff two runs (baseline vs new drain) on the headline metrics
    python3 scripts/amdgpu_asm_stats.py --compare BASE_DIR NEW_DIR

    # straight off an mca.json (no .s available)
    python3 scripts/amdgpu_asm_stats.py artifacts/ldspipe_c256_f16/mca.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Reuse claudebolt's region/label parsing so "mainloop" here is the exact same
# region the MCA tab analysed.  mca.py imports only the stdlib (no ROCm / no
# backend), so this stays importable on a laptop, per AGENTS.md.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from claudebolt import mca  # noqa: E402

# ---------------------------------------------------------------------------
# Instruction classification — opcode family only, no kernel-specific rules
# ---------------------------------------------------------------------------

MMA = "mma"            # matrix engine: v_wmma / v_swmma / v_mfma
DOT = "dot"            # v_dot* / v_dual_dot* packed dot-product MACs
LDS_LOAD = "lds_load"
LDS_STORE = "lds_store"
LDS_OTHER = "lds_other"
G_LOAD = "global_load"
G_STORE = "global_store"
G_OTHER = "global_other"
VALU = "valu"
SALU = "salu"
EXEC = "exec"          # s_*saveexec / scalar writes to exec (divergence mask)
BRANCH = "branch"      # s_branch / s_cbranch*
WAIT = "wait"          # s_wait* (waitcnt / depctr / loadcnt ...)
BARRIER = "barrier"    # s_barrier*
OTHER = "other"

#: coarse groups the interleaving analysis cares about
LDS_CLASSES = frozenset({LDS_LOAD, LDS_STORE, LDS_OTHER})
GLOBAL_CLASSES = frozenset({G_LOAD, G_STORE, G_OTHER})
MEM_CLASSES = LDS_CLASSES | GLOBAL_CLASSES
COMPUTE_CLASSES = frozenset({MMA, DOT})

#: order used to print the mix table
CLASS_ORDER = [
    MMA, DOT, LDS_LOAD, LDS_STORE, LDS_OTHER, G_LOAD, G_STORE, G_OTHER,
    VALU, SALU, EXEC, BRANCH, WAIT, BARRIER, OTHER,
]

_EXEC_OPERAND_RE = re.compile(r"\bexec(_lo|_hi)?\b")


def opcode(line: str) -> str:
    """The mnemonic (first token) of an asm line, lowercased.

    For VOPD dual-issue lines (``v_dual_a ... :: v_dual_b ...``) this is the
    first mnemonic; the pair is still a single issued instruction.
    """
    s = line.strip()
    return s.split(maxsplit=1)[0].lower() if s else ""


def classify(line: str) -> str:
    """Bucket one asm instruction into a canonical class (see constants)."""
    op = opcode(line)
    if not op:
        return OTHER
    # matrix / dot engines first (they are v_ ops too)
    if op.startswith(("v_wmma", "v_swmma", "v_mfma", "v_smfma")):
        return MMA
    if op.startswith("v_dot") or ("dot" in op and op.startswith("v_dual")):
        return DOT
    if any(t in op for t in ("dot2", "dot4", "dot8")):
        return DOT
    # LDS
    if op.startswith("ds_"):
        if "load" in op or "read" in op:
            return LDS_LOAD
        if "store" in op or "write" in op:
            return LDS_STORE
        return LDS_OTHER
    # VMEM: global / buffer / flat / scratch / (t)buffer / image
    if op.startswith(("global_", "buffer_", "flat_", "scratch_", "tbuffer_", "image_")):
        if "store" in op or "atomic" in op:
            return G_STORE
        if "load" in op or "sample" in op or "gather" in op:
            return G_LOAD
        return G_OTHER
    # scalar: waits, barriers, control, exec masking
    if op.startswith("s_wait"):
        return WAIT
    if op.startswith("s_barrier"):
        return BARRIER
    if op.startswith(("s_branch", "s_cbranch", "s_call", "s_setpc", "s_endpgm")):
        return BRANCH
    if "saveexec" in op:
        return EXEC
    if op.startswith("s_") and _EXEC_OPERAND_RE.search(line.lower()):
        return EXEC  # mask restore, e.g. `s_or_b32 exec_lo, exec_lo, s9`
    if op.startswith("s_"):
        return SALU
    if op.startswith("v_"):
        return VALU
    return OTHER


# ---------------------------------------------------------------------------
# Basic blocks
# ---------------------------------------------------------------------------


@dataclass
class Block:
    label: str | None = None
    insns: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.insns)

    @property
    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for ln in self.insns:
            k = classify(ln)
            c[k] = c.get(k, 0) + 1
        return c

    @property
    def role(self) -> str:
        c = self.counts
        n_mma = c.get(MMA, 0) + c.get(DOT, 0)
        n_lds = sum(c.get(k, 0) for k in LDS_CLASSES)
        n_glb = sum(c.get(k, 0) for k in GLOBAL_CLASSES)
        n_mem = n_lds + n_glb
        if n_mma:
            return "mma+mem" if n_mem else "mma"
        if n_glb:
            return "global"
        if n_lds:
            return "lds"
        # a small block that only branches / restores exec is glue
        if self.size and c.get(BRANCH, 0) + c.get(EXEC, 0) == self.size:
            return "control"
        if c.get(VALU, 0) >= c.get(SALU, 0) and c.get(VALU, 0):
            return "valu"
        if c.get(SALU, 0):
            return "salu"
        return "control"


def parse_blocks(lines: list[str]) -> list[Block]:
    """Split a label-preserving instruction stream into true basic blocks.

    A boundary is inserted (i) before every label and (ii) after every branch
    terminator, which is the textbook basic-block definition.  ``#`` comment
    lines (e.g. LLVM-MCA markers) and blanks are dropped.
    """
    blocks: list[Block] = []
    cur = Block()

    def flush() -> None:
        nonlocal cur
        if cur.label is not None or cur.insns:
            blocks.append(cur)
        cur = Block()

    for raw in lines:
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        m = mca._LABEL_RE.match(ln)
        if m:
            flush()
            cur.label = m.group("name")
            continue
        cur.insns.append(ln.split(";")[0].rstrip())
        if classify(ln) == BRANCH:
            flush()
    flush()
    return blocks


# ---------------------------------------------------------------------------
# Region extraction (reuses claudebolt.mca so it matches the MCA tab)
# ---------------------------------------------------------------------------


def kernel_labels(asm_text: str) -> list[str]:
    """Real (non ``.L``) function entry labels above the metadata note."""
    lines = asm_text.split("\n")
    meta_at = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith(".amdgpu_metadata")),
        len(lines),
    )
    out = []
    for i, ln in enumerate(lines[:meta_at]):
        m = mca._LABEL_RE.match(ln)
        if m and not m.group("name").startswith("."):
            out.append(m.group("name"))
    return out


def region_stream(asm_text: str, kernel: str | None, region: str) -> tuple[list[str], dict[str, Any]]:
    """Return ``(instruction_lines, info)`` for the requested region.

    ``region`` is one of ``auto`` (markers > mainloop > kernel, matching
    ``mca._detect_regions``), ``mainloop``, ``kernel``, or ``marker:NAME``.
    Labels are stripped — this is the linear stream MCA would see.
    """
    if region.startswith("marker:"):
        want = region.split(":", 1)[1]
        for name, body, info in mca.extract_mca_markers(asm_text, kernel=kernel):
            if name == want:
                return [l for l in body.splitlines() if l.strip()], info
        raise SystemExit(f"no MCA marker named {want!r} in this kernel")
    if region == "kernel":
        body = mca.extract_kernel_body(asm_text, kernel)
        return [l for l in body.splitlines() if l.strip()], {"kind": "kernel"}
    if region == "mainloop":
        body, info = mca.extract_mainloop(asm_text, kernel)
        return [l for l in body.splitlines() if l.strip()], {"kind": "mainloop", **info}
    # auto
    markers = mca.extract_mca_markers(asm_text, kernel=kernel)
    if markers:
        name, body, info = markers[0]
        return [l for l in body.splitlines() if l.strip()], info
    body, info = mca.extract_mainloop(asm_text, kernel)
    if body.strip():
        return [l for l in body.splitlines() if l.strip()], {"kind": "mainloop", **info}
    body = mca.extract_kernel_body(asm_text, kernel)
    return [l for l in body.splitlines() if l.strip()], {"kind": "kernel"}


# ---------------------------------------------------------------------------
# The four analyses
# ---------------------------------------------------------------------------


def _summ(xs: list[int | float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "min": min(xs),
        "median": round(statistics.median(xs), 2),
        "mean": round(statistics.fmean(xs), 2),
        "p95": round(_percentile(xs, 95), 2),
        "max": max(xs),
    }


def _percentile(xs: list[int | float], p: float) -> float:
    s = sorted(xs)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def bb_stats(blocks: list[Block]) -> dict[str, Any]:
    """(a) basic-block inventory."""
    nonempty = [b for b in blocks if b.size]
    sizes = [b.size for b in nonempty]
    roles: dict[str, int] = {}
    for b in nonempty:
        roles[b.role] = roles.get(b.role, 0) + 1
    largest = sorted(nonempty, key=lambda b: b.size, reverse=True)[:8]
    return {
        "n_blocks": len(blocks),
        "n_nonempty": len(nonempty),
        "size": _summ(sizes),
        "roles": roles,
        "mma_bearing": sum(1 for b in nonempty if b.role in ("mma", "mma+mem")),
        "mma_plus_mem": roles.get("mma+mem", 0),
        "mma_only": roles.get("mma", 0),
        "largest": [
            {"label": b.label, "size": b.size, "role": b.role} for b in largest
        ],
    }


def branch_inventory(stream: list[str]) -> dict[str, int]:
    """(b) branch / EXEC-mask condition checks in a region."""
    inv = {
        "cbranch_execz": 0, "cbranch_execnz": 0,
        "cbranch_vccz": 0, "cbranch_vccnz": 0,
        "cbranch_scc0": 0, "cbranch_scc1": 0,
        "branch_uncond": 0, "cbranch_other": 0,
        "saveexec": 0, "exec_restore": 0,
    }
    for ln in stream:
        op = opcode(ln)
        cls = classify(ln)
        if cls == BRANCH:
            if op == "s_branch":
                inv["branch_uncond"] += 1
            elif op == "s_cbranch_execz":
                inv["cbranch_execz"] += 1
            elif op == "s_cbranch_execnz":
                inv["cbranch_execnz"] += 1
            elif op == "s_cbranch_vccz":
                inv["cbranch_vccz"] += 1
            elif op == "s_cbranch_vccnz":
                inv["cbranch_vccnz"] += 1
            elif op == "s_cbranch_scc0":
                inv["cbranch_scc0"] += 1
            elif op == "s_cbranch_scc1":
                inv["cbranch_scc1"] += 1
            elif op.startswith("s_cbranch"):
                inv["cbranch_other"] += 1
        elif cls == EXEC:
            if "saveexec" in op:
                inv["saveexec"] += 1
            else:
                inv["exec_restore"] += 1
    inv["total_branches"] = sum(
        inv[k] for k in inv
        if k.startswith(("cbranch", "branch"))
    )
    inv["exec_guards"] = inv["saveexec"]  # one per divergent if(cond){...}
    return inv


def class_mix(stream: list[str]) -> dict[str, Any]:
    """(c) instruction-class mix for a region."""
    counts: dict[str, int] = {}
    for ln in stream:
        k = classify(ln)
        counts[k] = counts.get(k, 0) + 1
    total = sum(counts.values()) or 1
    return {
        "total": sum(counts.values()),
        "counts": {k: counts.get(k, 0) for k in CLASS_ORDER if counts.get(k, 0)},
        "lds": sum(counts.get(k, 0) for k in LDS_CLASSES),
        "global": sum(counts.get(k, 0) for k in GLOBAL_CLASSES),
        "mma": counts.get(MMA, 0) + counts.get(DOT, 0),
        "mma_pct": round(100.0 * (counts.get(MMA, 0) + counts.get(DOT, 0)) / total, 1),
        "mem_pct": round(100.0 * sum(counts.get(k, 0) for k in MEM_CLASSES) / total, 1),
    }


def interleaving(stream: list[str], window: int = 4) -> dict[str, Any]:
    """(d) MMA<->memory adjacency, monolithic runs, and the drain tail."""
    classes = [classify(ln) for ln in stream]
    mma_idx = [i for i, c in enumerate(classes) if c in COMPUTE_CLASSES]
    lds_idx = [i for i, c in enumerate(classes) if c in LDS_CLASSES]
    glb_idx = [i for i, c in enumerate(classes) if c in GLOBAL_CLASSES]

    def nearest(idx_list: list[int]) -> dict[str, Any]:
        if not mma_idx or not idx_list:
            return {"n": 0}
        dists = []
        for i in mma_idx:
            dists.append(min(abs(i - j) for j in idx_list))
        s = _summ(dists)
        s["frac_within_window"] = round(
            sum(1 for d in dists if d <= window) / len(dists), 3
        )
        return s

    # longest run of MMA ops uninterrupted by a memory op (compute-only stalls
    # such as VALU/SALU/WAIT/EXEC/BRANCH do not break the run)
    runs: list[int] = []
    cur = 0
    for c in classes:
        if c in COMPUTE_CLASSES:
            cur += 1
        elif c in MEM_CLASSES:
            if cur:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)

    # drain tail: everything after the last MMA op
    tail = {"lds": 0, "global": 0, "valu": 0, "salu": 0, "branch": 0, "exec": 0, "total": 0}
    if mma_idx:
        for c in classes[mma_idx[-1] + 1:]:
            tail["total"] += 1
            if c in LDS_CLASSES:
                tail["lds"] += 1
            elif c in GLOBAL_CLASSES:
                tail["global"] += 1
            elif c == VALU:
                tail["valu"] += 1
            elif c == SALU:
                tail["salu"] += 1
            elif c == BRANCH:
                tail["branch"] += 1
            elif c == EXEC:
                tail["exec"] += 1

    return {
        "n_mma": len(mma_idx),
        "nearest_lds": nearest(lds_idx),
        "nearest_global": nearest(glb_idx),
        "longest_mma_run": max(runs) if runs else 0,
        "n_mma_runs": len(runs),
        "mean_mma_run": round(statistics.fmean(runs), 2) if runs else 0,
        "tail_after_last_mma": tail,
        "window": window,
    }


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------


def _read_asm(path: Path) -> str:
    if path.is_dir():
        s = path / "stage_final.s"
        if not s.is_file():
            raise SystemExit(f"{path} has no stage_final.s")
        return s.read_text()
    return path.read_text()


def analyze_asm(asm_text: str, kernel: str | None, region: str, window: int) -> dict[str, Any]:
    """Full (a)-(d) analysis of one assembly text."""
    labels = kernel_labels(asm_text)
    if kernel is None and labels:
        kernel = labels[0]
    body_lines = mca._kernel_region_lines(asm_text, kernel)
    blocks = parse_blocks(body_lines)
    stream, region_info = region_stream(asm_text, kernel, region)
    return {
        "kernel": kernel,
        "n_kernels_in_tu": len(labels),
        "region": region_info,
        "bb": bb_stats(blocks),
        "branches": branch_inventory(stream),
        "mix": class_mix(stream),
        "interleave": interleaving(stream, window),
    }


def analyze_mca_json(path: Path, window: int) -> dict[str, Any]:
    """(b)-(d) straight off an mca.json (no BB structure available)."""
    data = json.loads(path.read_text())
    stream = [i.get("text", "") for i in data.get("instructions", [])]
    return {
        "kernel": None,
        "region": {"kind": "mca.json", "label": data.get("region", {}).get("label")},
        "bb": {"note": "basic-block structure needs stage_final.s (mca.json is linear)"},
        "branches": branch_inventory(stream),
        "mix": class_mix(stream),
        "interleave": interleaving(stream, window),
    }


def analyze_input(path: Path, kernel: str | None, region: str, window: int) -> dict[str, Any]:
    if path.is_file() and path.suffix == ".json":
        return analyze_mca_json(path, window)
    return analyze_asm(_read_asm(path), kernel, region, window)


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------


def _fmt_summ(s: dict[str, Any]) -> str:
    if not s.get("n"):
        return "n=0"
    return (f"n={s['n']} min={s['min']} median={s['median']} "
            f"mean={s['mean']} p95={s['p95']} max={s['max']}")


def report(res: dict[str, Any], src: str) -> str:
    L = [f"# {src}"]
    if res.get("kernel"):
        L.append(f"kernel: {res['kernel']}")
    if res.get("n_kernels_in_tu"):
        L.append(f"kernels in TU: {res['n_kernels_in_tu']}")
    r = res["region"]
    L.append(f"region: {r.get('kind')} "
             f"label={r.get('label')} instrs={r.get('instructions', '?')}")

    bb = res["bb"]
    L.append("\n(a) basic blocks")
    if "note" in bb:
        L.append(f"    {bb['note']}")
    else:
        L.append(f"    blocks={bb['n_blocks']} nonempty={bb['n_nonempty']}  "
                 f"size: {_fmt_summ(bb['size'])}")
        L.append(f"    roles: " + ", ".join(f"{k}={v}" for k, v in sorted(bb["roles"].items())))
        L.append(f"    mma-bearing blocks={bb['mma_bearing']} "
                 f"(mma-only={bb['mma_only']}, mma+mem={bb['mma_plus_mem']})")
        L.append("    largest blocks:")
        for b in bb["largest"][:5]:
            L.append(f"      {b['size']:>4}  {b['role']:<8} {b['label']}")

    inv = res["branches"]
    L.append("\n(b) branch / EXEC-mask checks in region")
    L.append(f"    saveexec(if-guards)={inv['saveexec']} exec_restore={inv['exec_restore']}")
    L.append(f"    cbranch_execz={inv['cbranch_execz']} cbranch_execnz={inv['cbranch_execnz']} "
             f"vccz={inv['cbranch_vccz']} vccnz={inv['cbranch_vccnz']} "
             f"scc0={inv['cbranch_scc0']} scc1={inv['cbranch_scc1']}")
    L.append(f"    uncond_branch={inv['branch_uncond']} other_cbranch={inv['cbranch_other']} "
             f"total_branches={inv['total_branches']}")

    mix = res["mix"]
    L.append("\n(c) region instruction-class mix")
    L.append(f"    total={mix['total']}  mma={mix['mma']} ({mix['mma_pct']}%)  "
             f"lds={mix['lds']} global={mix['global']}  mem={mix['mem_pct']}%")
    L.append("    " + ", ".join(f"{k}={v}" for k, v in mix["counts"].items()))

    il = res["interleave"]
    L.append("\n(d) MMA<->memory interleaving")
    L.append(f"    n_mma={il['n_mma']}  longest_mma_run={il['longest_mma_run']} "
             f"(runs={il['n_mma_runs']}, mean={il['mean_mma_run']})")
    L.append(f"    nearest LDS:    {_fmt_summ(il['nearest_lds'])}"
             + (f"  within{il['window']}={il['nearest_lds'].get('frac_within_window')}"
                if il['nearest_lds'].get('n') else ""))
    L.append(f"    nearest GLOBAL: {_fmt_summ(il['nearest_global'])}"
             + (f"  within{il['window']}={il['nearest_global'].get('frac_within_window')}"
                if il['nearest_global'].get('n') else ""))
    t = il["tail_after_last_mma"]
    L.append(f"    drain tail after last MMA: total={t['total']} "
             f"(lds={t['lds']}, global={t['global']}, valu={t['valu']}, "
             f"salu={t['salu']}, branch={t['branch']}, exec={t['exec']})")
    return "\n".join(L)


def _delta(a: Any, b: Any) -> str:
    try:
        d = b - a
        return f"{a} -> {b} ({d:+})"
    except TypeError:
        return f"{a} -> {b}"


def report_compare(ra: dict[str, Any], rb: dict[str, Any], na: str, nb: str) -> str:
    L = [f"# compare  A={na}  B={nb}", ""]
    ba, bb = ra["bb"], rb["bb"]
    if "note" not in ba and "note" not in bb:
        L.append("(a) basic blocks")
        L.append(f"    blocks:        {_delta(ba['n_nonempty'], bb['n_nonempty'])}")
        L.append(f"    max BB size:   {_delta(ba['size'].get('max'), bb['size'].get('max'))}")
        L.append(f"    mma+mem blocks:{_delta(ba['mma_plus_mem'], bb['mma_plus_mem'])}")
        L.append(f"    mma-only blocks:{_delta(ba['mma_only'], bb['mma_only'])}")
    ia, ib = ra["branches"], rb["branches"]
    L.append("(b) condition checks in region")
    L.append(f"    saveexec guards: {_delta(ia['saveexec'], ib['saveexec'])}")
    L.append(f"    cbranch_execz:   {_delta(ia['cbranch_execz'], ib['cbranch_execz'])}")
    L.append(f"    total branches:  {_delta(ia['total_branches'], ib['total_branches'])}")
    ma, mb = ra["mix"], rb["mix"]
    L.append("(c) region mix")
    L.append(f"    instrs:  {_delta(ma['total'], mb['total'])}")
    L.append(f"    lds:     {_delta(ma['lds'], mb['lds'])}")
    L.append(f"    global:  {_delta(ma['global'], mb['global'])}")
    L.append(f"    mma:     {_delta(ma['mma'], mb['mma'])}")
    xa, xb = ra["interleave"], rb["interleave"]
    L.append("(d) interleaving")
    L.append(f"    longest_mma_run: {_delta(xa['longest_mma_run'], xb['longest_mma_run'])}")
    L.append(f"    nearest-LDS median:    "
             f"{_delta(xa['nearest_lds'].get('median'), xb['nearest_lds'].get('median'))}")
    L.append(f"    nearest-GLOBAL median: "
             f"{_delta(xa['nearest_global'].get('median'), xb['nearest_global'].get('median'))}")
    L.append(f"    drain tail total:      "
             f"{_delta(xa['tail_after_last_mma']['total'], xb['tail_after_last_mma']['total'])}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="run dir(s), stage_final.s, or mca.json")
    ap.add_argument("--kernel", help="mangled kernel label to scope to (default: first)")
    ap.add_argument("--region", default="auto",
                    help="auto | mainloop | kernel | marker:NAME (default auto)")
    ap.add_argument("--window", type=int, default=4, help="adjacency window in instrs")
    ap.add_argument("--compare", action="store_true", help="diff exactly two inputs")
    ap.add_argument("--list-kernels", action="store_true", help="list kernel labels and exit")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = ap.parse_args(argv)

    if args.list_kernels:
        for inp in args.inputs:
            asm = _read_asm(Path(inp))
            print(f"# {inp}")
            for k in kernel_labels(asm):
                print(f"  {k}")
        return 0

    if args.compare:
        if len(args.inputs) != 2:
            ap.error("--compare needs exactly two inputs")
        ra = analyze_input(Path(args.inputs[0]), args.kernel, args.region, args.window)
        rb = analyze_input(Path(args.inputs[1]), args.kernel, args.region, args.window)
        if args.json:
            print(json.dumps({"A": ra, "B": rb}, indent=2))
        else:
            print(report_compare(ra, rb, args.inputs[0], args.inputs[1]))
        return 0

    results = {inp: analyze_input(Path(inp), args.kernel, args.region, args.window)
               for inp in args.inputs}
    if args.json:
        print(json.dumps(results if len(results) > 1 else next(iter(results.values())), indent=2))
    else:
        for inp, res in results.items():
            print(report(res, inp))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
