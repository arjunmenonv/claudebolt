"""Parse LLVM's pre-RA machine-scheduler debug trace into a viewer artifact.

The trace comes from ``llc -debug-only=machine-scheduler`` run on a run's
existing ``stage_final.ll`` (no recompile from source).  It is *large* — tens of
megabytes for one templated conv kernel — so the parser is a line-oriented
stream: it never holds the whole trace in memory, only the regions it keeps.

Two halves, mirroring ``mca.py``:

* the **parser** (`parse_trace`, `scope_regions`, `verify_schedule`, ...) is
  pure-stdlib and imports no toolchain, so it round-trips a checked-in fixture
  in the test suite with no ROCm present;
* the **collector** (`collect`, `find_llc`) shells out to an *assertions-enabled*
  ``llc`` — release builds strip ``-debug-only`` — and is only reached when the
  user opts in.  If no such ``llc`` resolves, collection is skipped, never fatal.

The scheduler runs over the *whole* kernel; regions are then scoped to the code
bracketed by the ``# LLVM-MCA-BEGIN`` / ``-END`` inline-asm markers (the same
markers the MCA tab uses), so the tab shows exactly the mainloop under study.

Because the shipped ``stage_final.s`` was produced by the *release* compiler and
this trace by a *different* (assertions) ``llc`` build, `verify_schedule`
records how closely the debug schedule matches the shipped mainloop, so the
viewer can label the assembly correlation trustworthy or skewed instead of
pretending they are identical.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Trace grammar
# ---------------------------------------------------------------------------

REGION_MARK = "********** MI Scheduling **********"
# pre-RA prints "ScheduleDAGMILive::schedule picking next node", post-RA
# "ScheduleDAGMI::schedule picking next node" -- match the common tail
_PICK_NEXT = "::schedule picking next node"
_FINAL_MARK = "*** Final schedule for %bb."

# `kernel:%bb.N` optionally followed by the IR block name, which an
# assertions-enabled clang keeps (`kernel:%bb.5 for.body52`).
_KBB_RE = re.compile(r"^(?P<kernel>\S+):%bb\.(?P<bb>\d+)(?:\s+\S.*)?\s*$")
_RINSTRS_RE = re.compile(r"^\s*RegionInstrs:\s*(?P<n>\d+)")
_SU_RE = re.compile(r"^SU\((?P<id>\d+)\):\s+(?P<mi>.*\S)\s*$")
_INT_FIELD_RE = re.compile(
    r"^\s+(?P<key>Latency|Depth|Height|# preds left|# succs left|# rdefs left)"
    r"\s*:\s*(?P<val>-?\d+)"
)
# a Predecessors/Successors edge line, e.g.
#   SU(5): Data Latency=20 Reg=%1
#   ExitSU: Ord  Latency=4 Artificial
_EDGE_RE = re.compile(
    r"^\s+(?:SU\((?P<su>\d+)\)|(?P<special>ExitSU|EntrySU)):\s+"
    r"(?P<kind>\w+)\s*(?:Latency=(?P<lat>-?\d+))?(?:\s+Reg=(?P<reg>\S+))?"
    r"(?P<art>\s+Artificial)?"
)
_RPDIFF_RE = re.compile(r"^\s+Pressure Diff\s*:\s*(?P<val>.*?)\s*$")
_MAXP_RE = re.compile(r"^\s*Max Pressure:\s*(?P<val>.*\S)\s*$")
_RRP_RE = re.compile(r"^\s*Region register pressure:\s*(?P<val>.*\S)\s*$")
_LIMITS_RE = re.compile(r"VGPRCriticalLimit\s*=\s*(?P<vc>\d+).*?SGPRCriticalLimit\s*=\s*(?P<sc>\d+)")
_SCHED_HDR_RE = re.compile(r"^\*\*\* Final schedule for %bb\.(?P<bb>\d+) \*\*\*")
_SCHED_SU_RE = re.compile(r"^SU\((?P<id>\d+)\):")

_CAND_RE = re.compile(r"Cand SU\((?P<su>\d+)\)\s+(?P<reason>[A-Z0-9_-]+)")
_PICKING_RE = re.compile(r"^Picking:\s+Cand SU\((?P<su>\d+)\)\s+(?P<reason>\S+)")
_SCHEDULING_RE = re.compile(r"^Scheduling SU\((?P<su>\d+)\)")
_QUEUE_RE = re.compile(r"^Queue (?P<q>[\w.]+):\s*(?P<ids>[\d ]*)\s*$")
_PREFER_RE = re.compile(r"^Prefer:\s+SU\((?P<su>\d+)\)")
# model issue cycle of the SU just scheduled ("  Ready @12c") and which boundary
# picked it ("Pick Top TOP-PATH [post-RA]" / "Picking from Bot:")
_READY_RE = re.compile(r"^\s+Ready @(?P<cyc>\d+)c")
_PICKSIDE_RE = re.compile(r"^(?:Pick (?P<a>Top|Bot)\b|Picking from (?P<b>Top|Bot):)")
_CRITPATH_RE = re.compile(r"^Critical Path: \((?P<how>[^)]*)\)\s*(?P<n>\d+)")

# a "file:line:col" token inside the appended source annotation
_FLC_RE = re.compile(r"([^\s@\[\];:]+(?::[^\s@\[\];:]+)*:\d+:\d+)")
# operand/flag tokens to skip when hunting for the opcode mnemonic
_MI_FLAGS = frozenset(
    {
        "undef", "dead", "killed", "implicit", "implicit-def", "renamable",
        "internal", "early-clobber", "debug-use", "nsw", "nuw", "nnan", "ninf",
        "nsz", "arcp", "contract", "afn", "reassoc", "exact", "samesign",
        "disjoint", "nofpexcept", "nneg", "tbaa",
    }
)

_MCA_BEGIN = "LLVM-MCA-BEGIN"
_MCA_END = "LLVM-MCA-END"
_MCA_NAME_RE = re.compile(r"LLVM-MCA-(?:BEGIN|END)\s*(?P<name>[^\"]*)")


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def parse_loc(mi: str) -> tuple[str | None, list[str]]:
    """Pull the innermost source loc and its inline (``@[...]``) stack from an MI.

    The MIR printer appends ``; file:line:col @[ caller:line:col @[ ... ] ]``.
    Returns ``(innermost, [caller, ...])`` or ``(None, [])`` when the
    instruction carries no debug location.
    """
    m = re.search(r";\s*([^;]*:\d+:\d+.*)$", mi)
    if not m:
        return None, []
    locs = _FLC_RE.findall(m.group(1))
    if not locs:
        return None, []
    return locs[0], locs[1:]


def opcode(mi: str) -> str:
    """Best-effort MIR opcode mnemonic (``S_MUL_I32``, ``GLOBAL_LOAD_DWORDX2``)."""
    core = mi.split(";", 1)[0].split("::", 1)[0]
    rhs = core.split("=", 1)[1] if "=" in core else core
    for tok in rhs.split():
        t = tok.strip(",")
        if not t or t in _MI_FLAGS:
            continue
        if t[0] in "%$!@" or t.startswith("dead"):
            continue
        return t
    return ""


def _truncate(mi: str, width: int = 90) -> str:
    mi = mi.split(";", 1)[0].strip()
    return mi if len(mi) <= width else mi[: width - 1] + "\u2026"


# ---------------------------------------------------------------------------
# Streaming parser
# ---------------------------------------------------------------------------

def parse_trace(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse a machine-scheduler trace into a list of region dicts.

    Each region: ``{kernel, bb, region_instrs, pressure{...}, sus[], edges[],
    decisions[], schedule[], markers[]}``.  ``sus`` entries carry
    ``{id, mi, opcode, latency, depth, height, preds, succs, rp_diff, loc,
    stack}``.  The input is any iterable of lines (a file object streams).
    """
    regions: list[dict[str, Any]] = []
    reg: dict[str, Any] | None = None
    su: dict[str, Any] | None = None
    mode = "idle"          # idle | header | sus | decisions | final
    edge_dir: str | None = None   # 'succs' | 'preds' while inside an SU block
    dec: dict[str, Any] | None = None

    def close_su() -> None:
        nonlocal su, edge_dir
        su = None
        edge_dir = None

    def close_dec() -> None:
        nonlocal dec
        if dec is not None and reg is not None and (
            dec["scheduled"] is not None or dec["cands"] or dec["ready"]
        ):
            reg["decisions"].append(dec)
        dec = None

    for raw in lines:
        line = raw.rstrip("\n")

        if line.strip() == REGION_MARK:
            close_dec()
            if reg is not None:
                regions.append(reg)
            reg = {
                "kernel": "", "bb": None, "region_instrs": None,
                "pressure": {}, "sus": [], "edges": [], "decisions": [],
                "schedule": [], "markers": [], "critpath": None,
            }
            su = None
            dec = None
            mode = "header"
            continue

        if reg is None:
            continue

        if mode == "header":
            if reg["kernel"] == "" and (m := _KBB_RE.match(line)):
                reg["kernel"] = m.group("kernel").strip()
                reg["bb"] = int(m.group("bb"))
                continue
            if m := _RINSTRS_RE.match(line):
                reg["region_instrs"] = int(m.group("n"))
                continue
            if m := _RRP_RE.match(line):
                reg["pressure"]["region"] = m.group("val")
                continue
            if m := _MAXP_RE.match(line):
                reg["pressure"]["max"] = m.group("val")
                continue
            if m := _LIMITS_RE.search(line):
                reg["pressure"]["vgpr_crit"] = int(m.group("vc"))
                reg["pressure"]["sgpr_crit"] = int(m.group("sc"))
                continue
            if _SU_RE.match(line) and line.startswith("SU("):
                mode = "sus"
                # fall through to SU handling below

        if mode == "sus":
            if m := _CRITPATH_RE.match(line):
                reg["critpath"] = int(m.group("n"))
                continue
            if _FINAL_MARK in line:
                pass  # handled by final branch below
            elif _PICK_NEXT in line or line.startswith(("Queue ", "Cand ", "Pick")):
                close_su()
                mode = "decisions"
            else:
                if (m := _SU_RE.match(line)) and line.startswith("SU("):
                    close_su()
                    loc, stack = parse_loc(m.group("mi"))
                    is_marker = _MCA_BEGIN in line or _MCA_END in line
                    su = {
                        "id": int(m.group("id")),
                        "mi": m.group("mi"),
                        "short": _truncate(m.group("mi")),
                        "opcode": opcode(m.group("mi")),
                        "latency": None, "depth": None, "height": None,
                        "preds": 0, "succs": 0, "rp_diff": "",
                        "loc": loc, "stack": stack,
                        "marker": is_marker,
                    }
                    reg["sus"].append(su)
                    if is_marker:
                        nm = _MCA_NAME_RE.search(line)
                        reg["markers"].append({
                            "kind": "begin" if _MCA_BEGIN in line else "end",
                            "name": (nm.group("name").strip() if nm else ""),
                            "su": su["id"],
                        })
                    continue
                if su is not None:
                    if line.strip() == "Predecessors:":
                        edge_dir = "preds"
                        continue
                    if line.strip() == "Successors:":
                        edge_dir = "succs"
                        continue
                    if m := _INT_FIELD_RE.match(line):
                        key = m.group("key")
                        val = int(m.group("val"))
                        if key in ("Latency", "Depth", "Height"):
                            su[key.lower()] = val
                        elif key == "# preds left":
                            su["preds"] = val
                        elif key == "# succs left":
                            su["succs"] = val
                        continue
                    if m := _RPDIFF_RE.match(line):
                        su["rp_diff"] = m.group("val") or ""
                        continue
                    if edge_dir and (m := _EDGE_RE.match(line)):
                        other = m.group("su")
                        special = m.group("special")
                        node = int(other) if other is not None else special
                        edge = {
                            "kind": m.group("kind"),
                            "latency": int(m.group("lat")) if m.group("lat") else 0,
                            "reg": m.group("reg") or "",
                            "artificial": bool(m.group("art")),
                        }
                        if edge_dir == "succs":
                            edge["src"], edge["dst"] = su["id"], node
                        else:
                            edge["src"], edge["dst"] = node, su["id"]
                        reg["edges"].append(edge)
                        continue
                    # anything else ends the field block but stays in sus mode
                    continue

        if mode in ("sus", "decisions") and (m := _CRITPATH_RE.match(line)):
            reg["critpath"] = int(m.group("n"))
            continue

        if mode == "decisions":
            if _FINAL_MARK in line:
                pass  # handled below
            else:
                if _PICK_NEXT in line:
                    close_dec()
                    dec = {"ready": {}, "cands": [], "pick": None, "scheduled": None, "cycle": None, "side": None}
                    continue
                if dec is None:
                    dec = {"ready": {}, "cands": [], "pick": None, "scheduled": None, "cycle": None, "side": None}
                if m := _QUEUE_RE.match(line):
                    ids = [int(x) for x in m.group("ids").split()]
                    dec["ready"][m.group("q")] = ids
                    continue
                if m := _PICKING_RE.match(line):
                    dec["pick"] = {"su": int(m.group("su")), "reason": m.group("reason")}
                    continue
                if m := _SCHEDULING_RE.match(line):
                    dec["scheduled"] = int(m.group("su"))
                    continue
                if m := _READY_RE.match(line):
                    if dec.get("scheduled") is not None and dec.get("cycle") is None:
                        dec["cycle"] = int(m.group("cyc"))
                    continue
                if m := _PICKSIDE_RE.match(line):
                    dec["side"] = (m.group("a") or m.group("b")).lower()
                    continue
                if m := _CAND_RE.search(line):
                    cand = {"su": int(m.group("su")), "reason": m.group("reason")}
                    if cand not in dec["cands"]:
                        dec["cands"].append(cand)
                    continue
                continue

        if _FINAL_MARK in line:
            close_su()
            close_dec()
            mode = "final"
            continue

        if mode == "final":
            if m := _SCHED_SU_RE.match(line):
                reg["schedule"].append(int(m.group("id")))
                continue
            # blank line or "Pressure after scheduling" ends the schedule list
            if line.strip() and not line.startswith("SU("):
                if line.lstrip().startswith("Pressure after"):
                    reg["pressure"]["after"] = line.split(":", 1)[-1].strip()
                mode = "idle"
                continue

    close_dec()
    if reg is not None:
        regions.append(reg)
    return regions


# ---------------------------------------------------------------------------
# Region scoping — keep only what the MCA markers bracket
# ---------------------------------------------------------------------------

def scope_regions(
    regions: list[dict[str, Any]],
    kernels: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the regions that lie inside a ``# LLVM-MCA-BEGIN/-END`` bracket.

    Markers are inline-asm barriers, so they land on region boundaries; a
    running depth over the regions (in program order) marks every region from a
    BEGIN up to its matching END as in-scope.  When ``kernels`` is given, only
    those regions are considered.  If the trace carries no markers at all, falls
    back to the single largest region per kernel (the mainloop heuristic the MCA
    tab uses) so the tab is never empty.
    """
    frags = list(kernels) if kernels else None
    considered = [
        r for r in regions
        if r["sus"] and (frags is None or any(f in r["kernel"] for f in frags))
    ]
    has_markers = any(r["markers"] for r in considered)
    if not has_markers:
        by_kernel: dict[str, dict[str, Any]] = {}
        for r in considered:
            k = r["kernel"]
            if k not in by_kernel or (r["region_instrs"] or 0) > (
                by_kernel[k]["region_instrs"] or 0
            ):
                by_kernel[k] = r
        for r in by_kernel.values():
            r["in_mca"] = True
            r["mca_region"] = "mainloop (auto: largest region)"
        return list(by_kernel.values())

    kept: list[dict[str, Any]] = []
    depth = 0
    name = ""
    for r in considered:
        begins = [m for m in r["markers"] if m["kind"] == "begin"]
        ends = [m for m in r["markers"] if m["kind"] == "end"]
        in_scope = depth > 0 or bool(begins)
        if begins:
            name = begins[-1]["name"] or name
        if in_scope:
            r["in_mca"] = True
            r["mca_region"] = name
            kept.append(r)
        depth = max(0, depth + len(begins) - len(ends))

    # The GCN scheduler re-schedules each region over several stages (initial,
    # then occupancy-driven); every stage reprints the same (kernel, bb).  Keep
    # only the last occurrence so the tab shows the *final* schedule that was
    # actually emitted, not the intermediate attempts.
    final: dict[tuple[str, int | None], dict[str, Any]] = {}
    for r in kept:
        final[(r["kernel"], r["bb"])] = r
    return [_trim_to_markers(r) for r in final.values()]


def _trim_to_markers(r: dict[str, Any]) -> dict[str, Any]:
    """Cut a marker-carrying region down to the SUs inside the bracket.

    ``asm volatile("# LLVM-MCA-BEGIN")`` is an ordering barrier but NOT a
    scheduling-region boundary, so the region that contains the BEGIN marker
    also holds everything straight-line *before* it (on a branch-free kernel
    that can be the whole prologue), and the END region holds what follows.
    Keep only the SUs scheduled after BEGIN / before END; record how many
    were dropped so the viewer can say so.
    """
    if not r.get("markers"):
        return r
    order = r["schedule"] or [su["id"] for su in r["sus"]]
    pos = {su: i for i, su in enumerate(order)}
    # Pair BEGIN/END markers with a stack in schedule order so two sequential
    # pairs (BEGIN A ... END A ... BEGIN B ... END B) union their interiors
    # instead of inverting lo > hi and dropping every SU.
    marker_events = sorted(
        ((pos[m["su"]], m["kind"]) for m in r["markers"] if m["su"] in pos),
        key=lambda t: t[0],
    )
    depth = 0
    keep_ids: set[int] = set()
    for i, su in enumerate(order):
        # Advance through any marker at this position
        ev_kinds = [k for p, k in marker_events if p == i]
        if ev_kinds:
            for k in ev_kinds:
                if k == "begin":
                    depth += 1
                else:
                    depth = max(0, depth - 1)
            continue
        if depth > 0:
            keep_ids.add(su)
    if not keep_ids:
        r = dict(r)
        r["marker_warning"] = "no SUs inside marker bracket; showing untrimmed region"
        return r
    if len(keep_ids) == len(r["sus"]):
        return r
    r = dict(r)
    r["sus"] = [su for su in r["sus"] if su["id"] in keep_ids]
    r["edges"] = [e for e in r["edges"] if e["src"] in keep_ids and e["dst"] in keep_ids]
    r["schedule"] = [su for su in order if su in keep_ids]
    r["decisions"] = [d for d in r["decisions"] if d.get("scheduled") in keep_ids]
    r["trimmed"] = len(order) - len(keep_ids)
    return r


# ---------------------------------------------------------------------------
# Verification — does the debug schedule match the shipped asm?
# ---------------------------------------------------------------------------

def _mainloop_asm_opcodes(asm_text: str, kernel: str | None = None) -> list[str]:
    if kernel:
        from . import mca as mca_mod

        markers = mca_mod.extract_mca_markers(asm_text, kernel=kernel)
        if markers:
            out: list[str] = []
            for _, body, _ in markers:
                for ln in body.split("\n"):
                    s = ln.strip()
                    if s and not s.startswith((".", ";", "//")) and not s.endswith(":"):
                        out.append(s.split()[0].lower())
            return out
    out = []
    on = False
    for ln in asm_text.split("\n"):
        s = ln.strip()
        if _MCA_BEGIN in s:
            on = True
            continue
        if _MCA_END in s and on:
            on = False
            continue
        if not on or not s:
            continue
        if s.startswith((".", ";", "//")) or s.endswith(":"):
            continue
        out.append(s.split()[0].lower())
    return out


def verify_schedule(
    debug_asm_text: str, shipped_asm_text: str, kernel: str | None = None
) -> dict[str, Any]:
    """Gauge how far the assertions ``llc`` drifts from the release compiler.

    The pre-RA scheduler's SU list is *not* directly comparable to final
    assembly (waitcnt/delay/hazard instructions and register allocation come
    later), so the honest proxy is: does the debug ``llc`` emit the *same final
    assembly* in the mainloop as the shipped ``stage_final.s``?  Both are final
    asm, compared as an opcode sequence between the MCA markers.

    A high ``ratio`` means the assertions build schedules the mainloop like the
    release one, so the SU-to-assembly correlation shown in the tab is
    trustworthy; a low ratio tells the viewer to flag that direction as skewed.
    Returns ``{available, ratio, n_debug, n_shipped, method, note}``.
    """
    shipped = _mainloop_asm_opcodes(shipped_asm_text, kernel=kernel)
    debug = _mainloop_asm_opcodes(debug_asm_text, kernel=kernel)
    if not shipped or not debug:
        return {
            "available": False,
            "reason": "no MCA-marked mainloop in one of the assemblies",
            "n_debug": len(debug), "n_shipped": len(shipped),
        }
    ratio = difflib.SequenceMatcher(a=shipped, b=debug).ratio()
    return {
        "available": True,
        "ratio": round(ratio, 4),
        "n_debug": len(debug),
        "n_shipped": len(shipped),
        "method": "mainloop opcode-sequence (difflib)",
        "note": (
            "debug-llc final asm vs shipped stage_final.s mainloop; the two "
            "compiler builds differ, so a ratio below 1.0 is expected"
        ),
    }


# ---------------------------------------------------------------------------
# Building the viewer artifact
# ---------------------------------------------------------------------------

def _src_resolver(corr_keys: Iterable[str] | None):
    """Map a trace loc (``relpath:line:col``) to a ``correlation.json`` key.

    The MIR printer emits *relative* paths (``include/conv_kernel.hpp``) while
    the Correlate index is keyed by the DWARF-resolved *absolute* source path.
    Matching by ``(basename, line)`` and disambiguating on the path suffix ties
    the two together exactly, so an SU joins the same source line the IR/asm do.
    When no correlation keys are supplied (parser-only tests), the relative
    ``path:line`` is returned so the SU still shows its origin.
    """
    by_tail: dict[tuple[str, str], list[str]] = {}
    for k in corr_keys or ():
        path, _, line = k.rpartition(":")
        base = path.rsplit("/", 1)[-1]
        by_tail.setdefault((base, line), []).append(k)

    def resolve(loc: str | None) -> str | None:
        if not loc:
            return None
        path, _, _col = loc.rpartition(":")     # strip column
        file, _, line = path.rpartition(":")
        if not line.isdigit() or not file:
            return None
        base = file.rsplit("/", 1)[-1]
        cands = by_tail.get((base, line))
        if not cands:
            return f"{file}:{line}"
        if len(cands) == 1:
            return cands[0]
        for k in cands:
            kpath = k.rpartition(":")[0]
            if kpath.endswith(file) or kpath.endswith("/" + file):
                return k
        return cands[0]

    return resolve


def build_artifact(
    kept_regions: list[dict[str, Any]],
    verification: dict[str, Any],
    *,
    arch: str,
    llc: str,
    corr_keys: Iterable[str] | None = None,
    max_decisions_per_region: int = 200,
) -> dict[str, Any]:
    """Assemble the ``scheduler.json`` payload from parsed, scoped regions.

    SU source locations are resolved to the same ``path:line`` keys the
    Correlate tab uses (dropping the column), so ``src_index`` joins straight
    into ``correlation.json`` — hovering an SU lights up source, IR, asm and MCA
    with no parallel index.  Each SU also gets a globally-unique ``gid`` so the
    index can point at nodes across regions.
    """
    srckey = _src_resolver(corr_keys)

    src_index: dict[str, list[str]] = {}
    kernels: dict[str, dict[str, Any]] = {}

    for ri, r in enumerate(kept_regions):
        kname = r["kernel"]
        kentry = kernels.setdefault(kname, {"kernel": kname, "regions": []})
        # model issue cycle per SU from the decision log ("Ready @Nc"); for
        # bottom-up picks the clock counts from the region END (side == "bot")
        cyc = {d["scheduled"]: (d.get("cycle"), d.get("side"))
               for d in r["decisions"] if d.get("scheduled") is not None}
        sus_out = []
        for su in r["sus"]:
            gid = f"{ri}:{su['id']}"
            c, side = cyc.get(su["id"], (None, None))
            key = srckey(su["loc"])
            if key is not None:
                src_index.setdefault(key, []).append(gid)
            sus_out.append({
                "id": su["id"],
                "gid": gid,
                "mi": su["short"],
                "opcode": su["opcode"],
                "latency": su["latency"],
                "depth": su["depth"],
                "height": su["height"],
                "rp_diff": su["rp_diff"],
                "cycle": c,
                "side": side,
                "src": key,
                "stack": [k for k in (srckey(s) for s in su["stack"]) if k],
                "marker": su["marker"],
            })
        decisions = r["decisions"][:max_decisions_per_region]
        kentry["regions"].append({
            "bb": r["bb"],
            "mca_region": r.get("mca_region", ""),
            "region_instrs": r["region_instrs"],
            "pressure": r["pressure"],
            "critpath": r.get("critpath"),
            "trimmed": r.get("trimmed", 0),
            "sus": sus_out,
            "edges": r["edges"],
            "decisions": decisions,
            "n_decisions": len(r["decisions"]),
            "schedule": r["schedule"],
        })

    return {
        "available": True,
        "arch": arch,
        "llc": llc,
        "verification": verification,
        "kernels": list(kernels.values()),
        "src_index": src_index,
        "n_regions": len(kept_regions),
        "n_sus": sum(len(r["sus"]) for r in kept_regions),
    }


# ---------------------------------------------------------------------------
# Collector — shells out to an assertions-enabled llc
# ---------------------------------------------------------------------------

#: opt-in via this env var; the release ROCm llc has no `-debug-only`
LLC_ENV = "CLAUDEBOLT_SCHED_LLC"


def find_llc(explicit: str | None = None) -> str | None:
    """Resolve an ``llc`` to use: explicit arg, ``$CLAUDEBOLT_SCHED_LLC``, PATH.

    Returns ``None`` when nothing resolves — the caller then skips scheduler
    collection rather than failing the whole run.  Whether the resolved ``llc``
    actually has assertions (and thus ``-debug-only``) is discovered at run time
    by an empty trace, which is reported structurally.
    """
    from .mca import find_tool

    if explicit:
        return explicit if Path(explicit).is_file() else None
    env = os.environ.get(LLC_ENV)
    if env and Path(env).is_file():
        return env
    return find_tool("llc")


def run_llc(
    llc: str, ll_path: Path | str, arch: str, timeout: int = 1800,
    extra_args: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], str, int]:
    """Run ``llc -debug-only=machine-scheduler`` and stream-parse its trace.

    The multi-megabyte trace on stderr is fed straight into `parse_trace` line
    by line — it never touches disk.  The (small) scheduled assembly from ``-o``
    is captured to a temp file for `verify_schedule`, then removed.
    ``extra_args`` are backend flags (e.g. ``-amdgpu-sched-strategy=max-ilp``)
    that must match the ones the shipped binary was built with.
    Returns ``(regions, debug_asm_text, returncode)``.
    """
    fd, asm_path = tempfile.mkstemp(suffix=".s", prefix="claudebolt_sched_")
    os.close(fd)
    cmd = [
        llc, "-mtriple=amdgcn-amd-amdhsa", f"-mcpu={arch}", "-O3",
        "-debug-only=machine-scheduler", *(extra_args or ()),
        str(ll_path), "-o", asm_path,
    ]
    import threading

    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    regions_box: list[list[dict[str, Any]]] = [[]]

    def _reader() -> None:
        assert proc.stderr is not None
        try:
            regions_box[0] = parse_trace(proc.stderr)
        except Exception:
            regions_box[0] = []

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    t.join(timeout=5)
    regions = regions_box[0]
    debug_asm = ""
    try:
        debug_asm = Path(asm_path).read_text(errors="replace")
    except OSError:
        pass
    finally:
        try:
            os.unlink(asm_path)
        except OSError:
            pass
    return regions, debug_asm, proc.returncode or 0


_VER_RE = re.compile(r"(?:clang|LLVM) version (?P<ver>(?P<major>\d+)\.(?P<minor>\d+)[\w.]*)")
_HASH_RE = re.compile(r"\b(?P<h>[0-9a-f]{40})\b")


def tool_version(path: str) -> dict[str, Any]:
    """``<tool> --version`` reduced to {path, version, major, hash, raw}.

    Works for hipcc/clang ("AMD clang version 23.0.0git (<url> <hash>+PATCHED:…)")
    and llc ("LLVM version 24.0.0git" with an optional "Source ID"/hash line).
    Missing fields are ``None``; the call never raises.
    """
    out: dict[str, Any] = {"path": path, "version": None, "major": None, "hash": None, "raw": ""}
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
        raw = (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        out["raw"] = f"({exc})"
        return out
    out["raw"] = " ".join(raw.split())[:300]
    if m := _VER_RE.search(raw):
        out["version"] = m.group("ver")
        out["major"] = int(m.group("major"))
    if m := _HASH_RE.search(raw):
        out["hash"] = m.group("h")
    return out


def _parse_version_string(raw: str | None, path: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"path": path, "version": None, "major": None, "hash": None, "raw": raw or ""}
    if raw:
        if m := _VER_RE.search(raw):
            out["version"] = m.group("ver")
            out["major"] = int(m.group("major"))
        if m := _HASH_RE.search(raw):
            out["hash"] = m.group("h")
    return out


def toolchain_check(compiler: str | None, llc: str,
                    compiler_version: str | None = None) -> dict[str, Any]:
    """Compare the LLVM of the compiler that built the binary with the debug llc.

    The scheduler trace is only representative of the shipped code if both are
    the same LLVM; an asm-similarity ratio alone cannot prove that. ``major_match``
    is the hard criterion (same LLVM major), ``hash_match`` the ideal one (same
    source commit; ``None`` when either tool prints no commit hash).
    """
    # prefer the version string recorded at collection time (the compiler may
    # live in a container the analysis host cannot run)
    c = _parse_version_string(compiler_version, compiler) if compiler_version else (
        tool_version(compiler) if compiler else _parse_version_string(None, None))
    l = tool_version(llc)
    major_match = (c["major"] is not None and l["major"] is not None and c["major"] == l["major"])
    hash_match = (c["hash"] == l["hash"]) if (c["hash"] and l["hash"]) else None
    return {"compiler": c, "llc": l, "major_match": major_match, "hash_match": hash_match}


def toolchain_summary(t: dict[str, Any]) -> str:
    """One-line human verdict for the CLI."""
    if not t:
        return "toolchain: unknown"
    c, l = t.get("compiler", {}), t.get("llc", {})
    verdict = ("same LLVM commit" if t.get("hash_match") else
               "same LLVM major, commit differs/unknown" if t.get("major_match") else
               "LLVM VERSION MISMATCH -- trace is not representative of the shipped code")
    return (f"toolchain: compiler LLVM {c.get('version')} ({(c.get('hash') or '?')[:12]}) vs "
            f"debug llc LLVM {l.get('version')} ({(l.get('hash') or '?')[:12]}): {verdict}")


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def build(
    run_dir: Path | str,
    llc: str | None = None,
    arch: str | None = None,
    kernels: Iterable[str] | None = None,
    llc_args: Iterable[str] | None = None,
    require_match: bool = False,
) -> dict[str, Any]:
    """Produce the ``scheduler.json`` payload for an existing run directory.

    Reads the run's ``stage_final.ll`` (never recompiles from source), runs the
    machine scheduler with the assertions ``llc``, scopes to the MCA-marked
    mainloop, verifies against the shipped ``stage_final.s`` and returns the
    artifact.  Every failure mode is a structured ``{"available": False,
    "reason": ...}`` — collection is optional and must never abort a run.
    """
    run_dir = Path(run_dir)
    ll_path = run_dir / "stage_final.ll"
    if not ll_path.is_file():
        return _unavailable("run has no stage_final.ll to schedule")

    llc = find_llc(llc)
    if not llc:
        return _unavailable(
            f"no assertions-enabled llc found (set ${LLC_ENV} to one; the "
            "release ROCm llc lacks -debug-only)"
        )

    meta: dict[str, Any] = {}
    run_json = run_dir / "run.json"
    if run_json.is_file():
        try:
            meta = json.loads(run_json.read_text()).get("meta", {})
        except json.JSONDecodeError:
            meta = {}
    arch = arch or meta.get("flags", {}).get("arch") or "gfx1201"

    toolchain = toolchain_check(meta.get("flags", {}).get("compiler"), llc,
                                compiler_version=meta.get("compiler_version"))
    if require_match and not toolchain["major_match"]:
        return _unavailable(
            "LLVM version mismatch: compiler "
            f"{toolchain['compiler']['version']} vs debug llc {toolchain['llc']['version']} "
            "(--require-matching-llc)")

    llc_args = list(llc_args or [])
    regions, debug_asm, rc = run_llc(llc, ll_path, arch, extra_args=llc_args)
    if not regions:
        return _unavailable(
            f"llc produced no machine-scheduler trace (rc={rc}); the build is "
            "likely a release/no-asserts llc without -debug-only"
        )

    kept = scope_regions(regions, kernels)
    if not kept:
        return _unavailable("no MCA-marked regions in the scheduler trace")

    shipped_asm = ""
    asm_path = run_dir / "stage_final.s"
    if asm_path.is_file():
        shipped_asm = asm_path.read_text(errors="replace")
    target_kernel = kept[0]["kernel"] if kept else None
    verification = verify_schedule(debug_asm, shipped_asm, kernel=target_kernel)

    corr_keys: list[str] = []
    corr_path = run_dir / "correlation.json"
    if corr_path.is_file():
        corr_keys = list(json.loads(corr_path.read_text()).get("map", {}).keys())

    data = build_artifact(
        kept, verification, arch=arch, llc=llc, corr_keys=corr_keys,
    )
    data["llc_args"] = llc_args
    data["toolchain"] = toolchain
    return data


def collect(
    run_dir: Path | str,
    llc: str | None = None,
    arch: str | None = None,
    kernels: Iterable[str] | None = None,
    write: bool = True,
    make_viewer: bool = True,
    llc_args: Iterable[str] | None = None,
    require_match: bool = False,
) -> dict[str, Any]:
    """`build` then persist ``scheduler.json`` and refresh the viewer.

    Also folds ``src_index`` into ``correlation.json`` as ``su_index`` so the
    existing Correlate machinery can pivot from a source line to SU nodes.
    """
    run_dir = Path(run_dir)
    data = build(run_dir, llc=llc, arch=arch, kernels=kernels, llc_args=llc_args,
                 require_match=require_match)
    if not write:
        return data

    (run_dir / "scheduler.json").write_text(json.dumps(data) + "\n")

    if data.get("available") and data.get("src_index"):
        corr_path = run_dir / "correlation.json"
        if corr_path.is_file():
            corr = json.loads(corr_path.read_text())
            corr["su_index"] = data["src_index"]
            corr_path.write_text(json.dumps(corr) + "\n")

    if make_viewer:
        from . import viewer

        viewer.generate(run_dir)
    return data


def main(argv: list[str] | None = None) -> int:
    """CLI: retrospectively add scheduler data to an already-collected run."""
    ap = argparse.ArgumentParser(
        prog="python -m claudebolt.scheduler",
        description="Run the LLVM machine scheduler over a run's stage_final.ll "
        "and write scheduler.json (needs an assertions-enabled llc).",
    )
    ap.add_argument("run_dir", help="path to an artifacts/<run> directory")
    ap.add_argument("--llc", help=f"assertions llc (else ${LLC_ENV}, else PATH)")
    ap.add_argument("--arch", help="override target (else run.json, else gfx1201)")
    ap.add_argument("--keep", action="append", default=None,
                    help="restrict to a kernel (mangled substring); repeatable")
    ap.add_argument("--no-viewer", action="store_true", help="skip viewer refresh")
    ap.add_argument("--require-matching-llc", action="store_true",
                    help="refuse to collect when the debug llc's LLVM major differs from the compiler's")
    ap.add_argument("--llc-arg", action="append", default=[], metavar="FLAG",
                    help="extra llc backend flag (repeatable), e.g. "
                         "-amdgpu-sched-strategy=max-ilp; must match the build")
    args = ap.parse_args(argv)

    data = collect(
        args.run_dir, llc=args.llc, arch=args.arch, kernels=args.keep,
        make_viewer=not args.no_viewer, llc_args=args.llc_arg,
        require_match=args.require_matching_llc,
    )
    if not data.get("available"):
        print(f"scheduler: skipped — {data.get('reason')}", file=sys.stderr)
        return 1
    v = data.get("verification", {})
    ratio = f"{v.get('ratio')}" if v.get("available") else "n/a"
    print(
        f"scheduler.json: {data['n_regions']} regions, {data['n_sus']} SUs, "
        f"asm-match ratio {ratio} -> {Path(args.run_dir) / 'scheduler.json'}"
    )
    print(toolchain_summary(data.get("toolchain", {})), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
