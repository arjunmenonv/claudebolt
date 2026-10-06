"""Generate the self-contained HTML viewer for one artifact directory.

Backend-agnostic: everything it renders comes from ``run.json`` (IR levels,
stage list) plus the ``NNN_<level>_<pass>.<ext>`` / ``stage_final.*`` files, so
the same viewer serves the HIP and Triton backends.

The output has **no external network dependencies** — all CSS and JS are
inlined, because the tool is normally viewed through an SSH tunnel into a
container with no outbound access.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from .backends.base import ClaudeboltError
from .collect import STAGE_LABELS, STAGE_ORDER, sort_stages  # noqa: F401  (STAGE_ORDER re-exported via __all__)
from .pipeline import HARDWARE_PHASES, PHASE_LABELS, PHASES, classify

# `\d{3,}`: a real kernel runs well past 999 passes, and those files must not be dropped
_PASS_FILE_RE = re.compile(r"^(?P<order>\d{3,})_(?P<level>[a-z0-9]+)_(?P<name>.+)\.(?P<ext>\w+)$")

#: lines of ``// Key: value`` header `parse_passes` writes before each body
_HEADER_LINES = 10

#: above this much pass text, bodies are fetched on demand instead of inlined
DEFAULT_EMBED_BUDGET = 8 * 1024 * 1024

#: above this, correlation.json is fetched on demand rather than inlined
CORRELATION_INLINE_BYTES = 2 * 1024 * 1024

LEVEL_LABELS = {
    "llvm": "LLVM IR",
    "mir": "Machine IR",
    "ttir": "TTIR",
    "ttgir": "TTGIR",
    "tileir": "TileIR",
    "llir": "LLIR",
}


def _read_header(text: str) -> tuple[dict[str, str], str]:
    """Split a pass file into its ``// Key: value`` header and its body."""
    meta: dict[str, str] = {}
    lines = text.split("\n")
    body_start = 0  # no separator found -> treat the whole text as the body
    for i, line in enumerate(lines):
        if line.startswith("// ====="):
            body_start = i + 1
            break
        if line.startswith("// ") and ": " in line:
            key, _, val = line[3:].partition(": ")
            meta[key.strip().lower()] = val.strip()
    return meta, "\n".join(lines[body_start:]).strip("\n")


def pass_file_paths(run_dir: Path) -> list[Path]:
    """Every ``NNN_<level>_<pass>.<ext>`` file in `run_dir`, name-ordered."""
    return sorted(p for p in run_dir.iterdir() if p.is_file() and _PASS_FILE_RE.match(p.name))


def read_pass_files(run_dir: Path, with_content: bool = True) -> list[dict[str, Any]]:
    """Load every ``NNN_<level>_<pass>.<ext>`` file, in order.

    With `with_content` false only the ``// Pass:`` headers are read, which is
    what lazy mode needs (see `build_model`).
    """
    out: list[dict[str, Any]] = []
    for path in pass_file_paths(run_dir):
        m = _PASS_FILE_RE.match(path.name)
        assert m is not None
        if with_content:
            meta, body = _read_header(path.read_text(errors="replace"))
        else:
            with path.open(errors="replace") as fh:
                head = "".join(next(fh, "") for _ in range(_HEADER_LINES))
            meta, _ = _read_header(head)
            body = None
        entry = {
            "filename": path.name,
            "order": int(meta.get("order", m.group("order"))),
            "level": meta.get("stage", m.group("level")),
            "pass_name": meta.get("pass", m.group("name")),
            "scope": meta.get("scope", ""),
            "changed": meta.get("changed", "yes").lower() != "no",
        }
        # older runs predate the header, so fall back to classifying by name
        entry["pipeline"] = meta.get("pipeline") or classify(
            entry["pass_name"], entry["level"], meta.get("arg", "")
        )
        if with_content:
            entry["content"] = body
        out.append(entry)
    out.sort(key=lambda d: d["order"])
    return out


def read_sources(run_dir: Path, lazy: bool = False) -> dict[str, Any]:
    """Load ``sources.json`` and, unless `lazy`, the source text itself.

    Source text is small next to the IR, so it is inlined even for runs whose
    pass bodies are not - the Source tab should open instantly.
    """
    path = run_dir / "sources.json"
    if not path.is_file():
        return {"files": [], "asm_counts": {}}
    try:
        index = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"files": [], "asm_counts": {}}

    for entry in index.get("files", []):
        artifact = entry.get("artifact")
        if not artifact:
            continue
        src = run_dir / "sources" / artifact
        entry["url"] = f"sources/{artifact}"
        if not lazy and src.is_file():
            entry["text"] = src.read_text(errors="replace")
    return index


def stage_file_paths(run_dir: Path) -> dict[str, Path]:
    """``stage_final.*`` artifacts in `run_dir`, keyed by extension."""
    return {
        p.suffix.lstrip("."): p for p in run_dir.glob("stage_final.*") if p.is_file()
    }


def read_stages(run_dir: Path, with_content: bool = True) -> list[dict[str, str]]:
    """Load the ``stage_final.*`` artifacts present in `run_dir`."""
    found = stage_file_paths(run_dir)
    out = []
    for ext in sort_stages(list(found)):
        entry = {
            "ext": ext,
            "label": STAGE_LABELS.get(ext, ext.upper()),
            "file": found[ext].name,
        }
        if with_content:
            entry["content"] = found[ext].read_text(errors="replace")
        out.append(entry)
    return out


def _json_for_script(obj: Any) -> str:
    """Serialise for embedding in a ``<script>`` block."""
    return (
        json.dumps(obj, ensure_ascii=False, default=str)
        .replace("</script>", r"<\/script>")
        .replace("</Script>", r"<\/Script>")
        .replace("<!--", r"<\u0021--")
    )


def build_model(run_dir: Path, embed_budget: int = DEFAULT_EMBED_BUDGET) -> dict[str, Any]:
    """Assemble everything the front-end needs from an artifact directory.

    Small runs are fully inlined so ``viewer.html`` works over ``file://``.  A
    real kernel can produce ~1,800 passes and >100 MB of IR, which no browser
    will open, so past `embed_budget` the bodies are left on disk and fetched
    on demand from the run directory (that is what `serve.py` is for).
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ClaudeboltError(f"artifact directory not found: {run_dir}")

    run_json = run_dir / "run.json"
    run: dict[str, Any] = json.loads(run_json.read_text()) if run_json.is_file() else {}

    total = sum(p.stat().st_size for p in pass_file_paths(run_dir))
    total += sum(p.stat().st_size for p in stage_file_paths(run_dir).values())
    lazy = total > embed_budget
    passes = read_pass_files(run_dir, with_content=not lazy)
    stages = read_stages(run_dir, with_content=not lazy)

    # Module-scope printing repeats the whole module for every pass, so an
    # LLVM dump of a real kernel has hundreds of near-identical bodies.  Intern
    # them: the viewer only ever needs one copy of each distinct text.
    pool: dict[str, int] = {}
    contents: list[str] = []
    if not lazy:
        for p in passes:
            text = p.pop("content")
            idx = pool.get(text)
            if idx is None:
                idx = pool[text] = len(contents)
                contents.append(text)
            p["ci"] = idx

    levels = run.get("ir_levels") or sorted({p["level"] for p in passes})
    # never advertise a level that produced nothing
    present = {p["level"] for p in passes}
    levels = [lv for lv in levels if lv in present] or levels

    resources = {}
    res_path = run_dir / "resources.json"
    if res_path.is_file():
        try:
            resources = json.loads(res_path.read_text())
        except json.JSONDecodeError:
            resources = {}

    mca = None
    mca_path = run_dir / "mca.json"
    if mca_path.is_file():
        try:
            mca = json.loads(mca_path.read_text())
        except json.JSONDecodeError:
            mca = None

    # The machine-scheduler trace (opt-in, needs an assertions llc) is written
    # by scheduler.py; the tab simply renders it, so the viewer stays toolchain-
    # free.  It carries its own src_index for the click-to-Correlate pivot.
    scheduler = None
    sched_path = run_dir / "scheduler.json"
    if sched_path.is_file():
        try:
            scheduler = json.loads(sched_path.read_text())
        except json.JSONDecodeError:
            scheduler = None

    passes_txt = ""
    p = run_dir / "COMPILER_PASSES.txt"
    if p.is_file():
        passes_txt = p.read_text(errors="replace")

    log = ""
    p = run_dir / "compile_log.txt"
    if p.is_file():
        log = p.read_text(errors="replace")

    # Selectable kernel variants for the Stages tab's function filter: one per
    # template instantiation, carrying the mangled symbol used to slice the IR /
    # assembly / disassembly and the demangled spelling shown to the user.
    variants = [
        {
            "sym": k["name"],
            "label": k.get("short") or k.get("demangled") or k["name"],
            "demangled": k.get("demangled") or k["name"],
        }
        for k in (resources.get("kernels") or [])
        if k.get("name")
    ]

    sources = read_sources(run_dir, lazy=lazy)

    # The correlation index carries snippets for every attributed source line,
    # so on a big kernel it is megabytes; only inline it when it is small.
    corr_path = run_dir / "correlation.json"
    correlation: dict[str, Any] | None = None
    corr_url = ""
    if corr_path.is_file():
        if corr_path.stat().st_size <= CORRELATION_INLINE_BYTES:
            try:
                correlation = json.loads(corr_path.read_text())
            except json.JSONDecodeError:
                correlation = None
        if correlation is None:
            corr_url = corr_path.name

    return {
        "backend": run.get("backend", "unknown"),
        "base_dir": (run.get("meta") or {}).get("base_dir", ""),
        "kernel": run.get("kernel_name", run_dir.name),
        "run_name": run_dir.name,
        "timestamp": run.get("timestamp", ""),
        "levels": levels,
        "level_labels": {lv: LEVEL_LABELS.get(lv, lv.upper()) for lv in levels},
        "phases": [ph for ph in PHASES if ph in {p["pipeline"] for p in passes}],
        "phase_labels": PHASE_LABELS,
        "default_phases": HARDWARE_PHASES,
        "passes": passes,
        "contents": contents,
        "lazy": lazy,
        "artifact_bytes": total,
        "stages": stages,
        "variants": variants,
        "resources": resources,
        "mca": mca,
        "scheduler": scheduler,
        "sources": sources,
        "correlation": correlation,
        "correlation_url": corr_url,
        "passes_txt": passes_txt,
        "compile_log": log,
        "flags": (run.get("meta") or {}).get("flags", {}),
    }


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

_CSS = """
:root{--bg:#1e1e2e;--bg2:#181825;--surf:#313244;--hover:#45475a;--fg:#cdd6f4;
--fg2:#a6adc8;--muted:#6c7086;--blue:#89b4fa;--green:#a6e3a1;--red:#f38ba8;
--yellow:#f9e2af;--mauve:#cba6f7;--teal:#94e2d5;--peach:#fab387;--border:#45475a;
--add:rgba(166,227,161,.13);--del:rgba(243,139,168,.13);--sidebar:340px}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'JetBrains Mono','Fira Code',Consolas,monospace;background:var(--bg);
color:var(--fg);height:100vh;overflow:hidden;font-size:13px}
.app{display:flex;height:100vh}
.sidebar{width:var(--sidebar);min-width:var(--sidebar);background:var(--bg2);
border-right:1px solid var(--border);display:flex;flex-direction:column;overflow:hidden}
.sidebar-header{padding:14px 16px;border-bottom:1px solid var(--border)}
.sidebar-header h1{font-size:14px;color:var(--blue);margin-bottom:3px}
.sidebar-header .sub{font-size:11px;color:var(--muted)}
.filter-bar{padding:10px 12px;border-bottom:1px solid var(--border);
display:flex;flex-wrap:wrap;gap:6px}
.chip{padding:3px 9px;border-radius:11px;border:1px solid var(--border);background:transparent;
color:var(--fg2);font:inherit;font-size:11px;cursor:pointer}
.chip.on{background:var(--surf);color:var(--fg);border-color:var(--blue)}
.chip.lv-llvm.on{border-color:var(--blue)}.chip.lv-mir.on{border-color:var(--peach)}
.chip.lv-ttir.on{border-color:var(--green)}.chip.lv-ttgir.on{border-color:var(--mauve)}
.chip.lv-llir.on{border-color:var(--teal)}.chip.lv-tileir.on{border-color:var(--yellow)}
#search{width:100%;padding:6px 8px;background:var(--bg);color:var(--fg);
border:1px solid var(--border);border-radius:4px;font:inherit;font-size:12px}
.search-wrap{padding:10px 12px;border-bottom:1px solid var(--border)}
.pass-list{flex:1;overflow-y:auto}
.pass{padding:7px 12px;border-bottom:1px solid rgba(69,71,90,.4);cursor:pointer;
display:flex;gap:8px;align-items:baseline}
.pass:hover{background:var(--hover)}
.pass.sel{background:var(--surf);border-left:3px solid var(--blue);padding-left:9px}
.pass .num{color:var(--muted);font-size:10px;min-width:26px}
.pass .nm{flex:1;font-size:11.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pass.unchanged .nm{color:var(--muted)}
.badge{font-size:9px;padding:1px 5px;border-radius:8px;background:var(--surf);color:var(--fg2)}
.badge.chg{background:rgba(166,227,161,.18);color:var(--green)}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.tabs{display:flex;background:var(--bg2);border-bottom:1px solid var(--border)}
.tab{padding:9px 16px;cursor:pointer;color:var(--fg2);border-bottom:2px solid transparent;
font-size:12px}
.tab:hover{background:var(--hover)}
.tab.on{color:var(--blue);border-bottom-color:var(--blue)}
.banner{display:flex;flex-wrap:wrap;gap:14px;padding:8px 16px;background:var(--bg2);
border-bottom:1px solid var(--border);font-size:11px}
.banner .kv{display:flex;gap:5px}
.banner .k{color:var(--muted)}.banner .v{color:var(--fg)}
.banner .v.warn{color:var(--yellow)}.banner .v.bad{color:var(--red)}
.warnbar{padding:7px 16px;background:rgba(249,226,175,.1);color:var(--yellow);
border-bottom:1px solid var(--border);font-size:11px}
.panel{flex:1;overflow:auto;display:none}
.panel.on{display:block}
.diff{display:grid;grid-template-columns:1fr 1fr;height:100%}
.diff.uni{grid-template-columns:1fr}
.pane{overflow:auto;border-right:1px solid var(--border)}
.pane h3{position:sticky;top:0;background:var(--bg2);padding:6px 12px;font-size:11px;
color:var(--fg2);border-bottom:1px solid var(--border);z-index:1}
pre{padding:6px 0;font-size:11.5px;line-height:1.45;white-space:pre;tab-size:4}
.ln{display:block;padding:0 12px}
.ln.add{background:var(--add)}.ln.del{background:var(--del)}
.ln .g{color:var(--muted);display:inline-block;min-width:44px;user-select:none}
.empty{padding:30px;color:var(--muted);text-align:center}
table.res{border-collapse:collapse;margin:12px 16px;font-size:11.5px}
table.res th,table.res td{border:1px solid var(--border);padding:4px 9px;text-align:right}
table.res th{background:var(--bg2);color:var(--fg2)}
table.res td.l,table.res th.l{text-align:left}
.section-title{margin:16px 16px 4px;color:var(--blue);font-size:12px}
.hint{padding:6px 16px;color:var(--muted);font-size:10.5px;border-top:1px solid var(--border);
background:var(--bg2)}
.chipsep{display:inline-block;width:1px;height:14px;margin:0 6px -2px;background:var(--border)}
.chip.ph{font-variant-numeric:tabular-nums}
/* debug-loc correlation: every line carrying the same file:line lights up */
.ln.locsel{background:var(--hover);box-shadow:inset 2px 0 0 var(--blue)}
.ln .sg{color:var(--purple);display:inline-block;min-width:38px;text-align:right;
padding-right:8px;user-select:none;font-variant-numeric:tabular-nums}
.srcline{display:block;white-space:pre-wrap;color:var(--green);background:var(--bg2);
border-top:1px solid var(--border);padding:1px 0;opacity:.85}
.srcrow{display:block}
.srcrow .cnt{color:var(--peach);display:inline-block;min-width:40px;text-align:right;
padding-right:6px;font-variant-numeric:tabular-nums;user-select:none}
.srcrow .barcell{display:inline-block;width:60px;padding-right:10px;vertical-align:middle}
.srcrow .bar{display:inline-block;height:7px;background:var(--peach);opacity:.55;
border-radius:2px;vertical-align:middle}
.srcrow.hot{background:rgba(250,179,135,.05)}
.srcrow:hover{background:var(--hover);cursor:pointer}
.srcrow.pin{background:var(--hover);box-shadow:inset 2px 0 0 var(--blue)}
.muted{color:var(--muted)}
details.warnbar summary{cursor:pointer;user-select:none}
details.warnbar summary::marker{color:var(--peach)}
.wlist{max-height:320px;overflow:auto;margin-top:6px;border-top:1px solid var(--border);
padding-top:6px}
.wrow{padding:2px 0;color:var(--fg2);font-size:11px;display:flex;gap:10px}
.wrow .wk{color:var(--blue);flex:0 0 46%;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap;direction:rtl;text-align:left}
/* source | LLVM IR | GCN, side by side and independently scrollable */
.tri{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1px;background:var(--border);
height:calc(100vh - 190px)}
.tripane{background:var(--bg);display:flex;flex-direction:column;min-width:0;overflow:hidden}
.tripane h3{margin:0;padding:6px 12px;font-size:11px;font-weight:normal;color:var(--blue);
background:var(--bg2);border-bottom:1px solid var(--border);white-space:nowrap;overflow:hidden;
text-overflow:ellipsis}
.tripane pre{margin:0;flex:1;overflow:auto;padding:4px 0}
.corrrow{display:block;cursor:pointer}
.corrrow .cnt{color:var(--peach);display:inline-block;min-width:40px;text-align:right;
padding-right:10px;font-variant-numeric:tabular-nums;user-select:none}
.corrrow.has{background:rgba(250,179,135,.05)}
.corrrow:hover{background:var(--hover)}
.corrrow.sel{background:var(--hover);box-shadow:inset 2px 0 0 var(--blue)}
/* Correlate IR/GCN panes: matched lines highlighted in place */
.tripane .hitline{background:rgba(137,180,250,.16);box-shadow:inset 2px 0 0 var(--blue)}
/* every generated line is a pivot point back to its source line */
.tripane .corrgen{display:block;cursor:pointer}
.tripane .corrgen:hover{background:var(--hover)}
.corr-hint{padding:5px 12px;background:var(--bg2);border-bottom:1px solid var(--border);
font-size:11px;color:var(--muted)}
.pane-toggles{display:flex;align-items:center;gap:6px;padding:6px 12px;background:var(--bg2);
border-bottom:1px solid var(--border);font-size:11px}
.pane-toggles .ptog{padding:2px 10px;border-radius:11px;border:1px solid var(--border);
background:transparent;color:var(--muted);font:inherit;font-size:11px;cursor:pointer}
.pane-toggles .ptog.on{background:var(--surf);color:var(--fg);border-color:var(--blue)}
.tripane .corrsep{display:block;color:var(--muted);text-align:center;opacity:.5;
user-select:none;padding:2px 0}
.corr-nav{display:flex;align-items:center;gap:4px;padding:3px 8px;background:var(--bg2);
border-bottom:1px solid var(--border);font-size:10px}
.corr-nav button{background:transparent;border:1px solid var(--border);color:var(--fg2);
border-radius:3px;padding:1px 8px;cursor:pointer;font:inherit;font-size:10px}
.corr-nav button:hover{background:var(--hover)}
.corr-nav .pos{color:var(--muted);min-width:60px;text-align:center}
/* a templated instantiation is 200+ chars; keep it on one line, full text on hover */
.kname{display:inline-block;max-width:62ch;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap;vertical-align:bottom;direction:rtl;text-align:left}
/* Stages tab: pick a single template instantiation to slice the IR/asm down to */
.variant-bar{display:flex;align-items:center;gap:8px;padding:7px 16px;background:var(--bg2);
border-bottom:1px solid var(--border);font-size:11px}
.variant-bar label{color:var(--muted)}
.variant-bar select{max-width:70ch;background:var(--bg);color:var(--fg);border:1px solid var(--border);
border-radius:4px;padding:4px 8px;font:inherit;font-size:11px}
/* MCA per-instruction execution-unit map: an instruction per row, a hardware
   unit per column, pressure shown as a heat cell — the GPU analogue of a CPU
   port-pressure table */
.mca-wrap{overflow:auto;max-height:70vh;border:1px solid var(--border);border-radius:6px}
table.mca{border-collapse:collapse;font-size:11px;width:100%}
table.mca th,table.mca td{padding:2px 8px;white-space:nowrap;text-align:right;
font-variant-numeric:tabular-nums}
table.mca thead th{position:sticky;top:0;background:var(--bg2);border-bottom:1px solid var(--border);
color:var(--blue);z-index:1}
table.mca td.ins{text-align:left;color:var(--fg);max-width:52ch;overflow:hidden;text-overflow:ellipsis}
table.mca td.n{color:var(--muted)}
table.mca tbody tr:hover td{background:var(--hover)}
table.mca .port{color:var(--muted)}
table.mca th.port{writing-mode:vertical-rl;transform:rotate(180deg);height:70px;
padding:6px 2px;text-align:left}
.mca-region{padding:7px 16px;background:var(--bg2);border-bottom:1px solid var(--border);
font-size:11px;color:var(--fg)}
.mca-region .muted{color:var(--muted)}
.info-i{cursor:help;color:var(--blue);font-style:normal;margin-left:3px}
/* ---- resize handles ---- */
.resize-h{width:5px;cursor:col-resize;background:var(--border);flex:0 0 5px;z-index:10;
transition:background .15s}.resize-h:hover,.resize-h.active{background:var(--blue)}
.sidebar{min-width:180px;max-width:60vw}
.tri{grid-template-columns:var(--tri-c1,1fr) var(--tri-c2,1fr) var(--tri-c3,1fr)}
/* ---- per-pane search overlay ---- */
.pane-search{position:sticky;top:0;z-index:20;display:none;padding:4px 8px;
background:var(--bg2);border-bottom:1px solid var(--border);gap:6px;align-items:center}
.pane-search.open{display:flex}
.pane-search input{flex:1;padding:4px 8px;background:var(--bg);color:var(--fg);
border:1px solid var(--border);border-radius:4px;font:inherit;font-size:11px}
.pane-search .count{color:var(--muted);font-size:10px;white-space:nowrap}
.pane-search button{background:transparent;border:1px solid var(--border);color:var(--fg2);
border-radius:3px;padding:2px 7px;cursor:pointer;font:inherit;font-size:10px}
.pane-search button:hover{background:var(--hover)}
::highlight(pane-find){background:rgba(249,226,175,.35);color:inherit}
/* ---- Scheduler tab ---- */
.sched-banner{display:flex;flex-wrap:wrap;gap:16px;padding:8px 16px;background:var(--bg2);
border-bottom:1px solid var(--border);font-size:11px;align-items:center}
.sched-ratio{font-weight:bold}
.sched-ratio.good{color:var(--green)}.sched-ratio.mid{color:var(--yellow)}
.sched-ratio.bad{color:var(--red)}
.sched-actions{margin-left:auto;display:flex;gap:8px}
.sched-actions button{background:transparent;border:1px solid var(--border);color:var(--fg2);
border-radius:4px;padding:3px 10px;cursor:pointer;font:inherit;font-size:11px}
.sched-actions button:hover{background:var(--hover);color:var(--fg)}
.sched-cols{display:grid;grid-template-columns:var(--sched-left,50%) 6px minmax(0,1fr);background:var(--border);
height:calc(100vh - 210px)}
.sched-split{cursor:col-resize;background:var(--border);position:relative}
.sched-split:hover,.sched-split.drag{background:var(--blue)}
.sched-split::after{content:"\22ee";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:var(--muted);font-size:12px}
.sched-cols.dragging{user-select:none;cursor:col-resize}
.sched-col{background:var(--bg);display:flex;flex-direction:column;min-width:0;overflow:hidden}
.sched-col h3{margin:0;padding:6px 12px;font-size:11px;font-weight:normal;color:var(--blue);
background:var(--bg2);border-bottom:1px solid var(--border)}
.sched-col .body{flex:1;overflow:auto}
table.sched{border-collapse:collapse;font-size:11px;width:100%}
table.sched th,table.sched td{padding:2px 8px;white-space:nowrap;text-align:right;
font-variant-numeric:tabular-nums;border-bottom:1px solid rgba(69,71,90,.4)}
table.sched thead th{position:sticky;top:0;background:var(--bg2);color:var(--fg2);z-index:1}
table.sched td.op,table.sched th.op{text-align:left;color:var(--fg)}
table.sched td.mi{text-align:left;color:var(--fg2);max-width:44ch;overflow:hidden;
text-overflow:ellipsis}
table.sched td.crit{color:var(--peach)}
table.sched tr.su:hover td{background:var(--hover)}
table.sched tr.su.hascorr{cursor:pointer}
table.sched tr.su.hascorr td.op{color:var(--blue);text-decoration:underline dotted}
table.sched tr.su.selrow td{background:rgba(137,180,250,.16);box-shadow:inset 2px 0 0 var(--blue)}
table.sched tr.su.marker td{color:var(--mauve);font-style:italic}
.sched-dot{white-space:pre;font-size:11px;padding:8px 12px;line-height:1.4}
.sched-dot .a{color:var(--blue)}.sched-dot .l{color:var(--muted)}
.info{display:inline-block;width:12px;height:12px;line-height:12px;border-radius:50%;border:1px solid var(--muted);color:var(--muted);font-size:9px;text-align:center;cursor:help;position:relative;vertical-align:middle;font-weight:normal}
/* the tip is position:fixed and placed by JS so it is never clipped by the
   pane's overflow:auto / the column boundary */
.info .tip{display:none;position:fixed;z-index:200;width:380px;max-width:calc(100vw - 24px);white-space:normal;text-align:left;font-size:11px;line-height:1.45;padding:8px 10px;border-radius:6px;background:var(--surf);color:var(--fg);border:1px solid var(--border);box-shadow:0 4px 14px rgba(0,0,0,.5);font-weight:normal;cursor:default}
.info.open .tip{display:block}
.sched-graph-bar{padding:6px 10px;display:flex;gap:6px;align-items:center;flex-wrap:wrap;font-size:11px}
.sched-graph-bar button.on{font-weight:bold;border-color:var(--blue)}
.echip{cursor:pointer;padding:1px 6px;border-radius:4px;border:1px solid transparent;display:inline-flex;align-items:center;gap:5px}
.echip .info{color:var(--muted);border-color:var(--muted)}
.echip:hover{border-color:var(--border)}.echip.on{border-color:var(--yellow);background:var(--surf)}
.sched-svg{overflow:auto;background:var(--bg);border-top:1px solid var(--border)}
.sched-svg svg{display:block}
.dec{border-bottom:1px solid rgba(69,71,90,.4);padding:5px 12px;font-size:11px}
.dec .step{color:var(--muted)}
.dec .pick{color:var(--green)}
.dec .cand{color:var(--fg2)}
.dec .cand .why{color:var(--peach)}
.dec .rq{color:var(--muted)}
.sched-info{padding:7px 16px;background:var(--bg2);border-bottom:1px solid var(--border);
font-size:11px;color:var(--fg)}
.sched-info .muted{color:var(--muted)}
"""

_JS = r"""
const M = window.__CB__;
let sel = 0, hideUnchanged = false, split = true, query = "", showSrc = false;
// A final .s for 144 kernel instantiations is ~19 MB; one <span> per line would
// wedge the browser, so long artifacts are shown head-first with a raw link.
const MAX_RENDER_LINES = 5000;
const activeLevels = new Set(M.levels);
// Default to the hardware-relevant phases: a real compile runs ~1,800 passes and
// the frontend/middle-end ones say nothing about the generated machine code.
const defaultPhases = M.default_phases.filter(p => M.phases.includes(p));
const activePhases = new Set(defaultPhases.length ? defaultPhases : M.phases);

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
// Inlined runs intern their bodies (`ci` indexes M.contents).  Large runs are
// lazy: fetch the pass file next to viewer.html and strip its `// Pass:` header.
const bodyCache = new Map();

// Resolve against the document so it works under /latest/ and behind a proxy.
async function fetchArtifact(name){
  const url = new URL(encodeURIComponent(name), document.baseURI).href;
  try {
    const r = await fetch(url);
    if (r.ok) return await r.text();
    showLoadError(`${name}: HTTP ${r.status}`);
    return `could not load ${name} (HTTP ${r.status})`;
  } catch (e) {
    showLoadError(`${name}: ${e}. Large runs keep IR on disk — open this page ` +
                  `through \`python3 -m claudebolt.serve\`, not as a local file.`);
    return `could not load ${name}: ${e}`;
  }
}

function showLoadError(msg){
  const el = $("warnings");
  if (el && !el.querySelector(".loaderr"))
    el.insertAdjacentHTML("afterbegin", `<div class="warnbar loaderr">${esc(msg)}</div>`);
}
async function passBody(p){
  if (!M.lazy) return M.contents[p.ci] ?? "";
  if (bodyCache.has(p.filename)) return bodyCache.get(p.filename);
  let text = await fetchArtifact(p.filename);
  const sep = text.indexOf("// =====");
  if (sep >= 0) text = text.slice(text.indexOf("\n", sep) + 1);
  if (bodyCache.size > 40) bodyCache.delete(bodyCache.keys().next().value);
  bodyCache.set(p.filename, text);
  return text;
}

// ------------------------------------------------------------------ sources
// `sources.json` lists every file the debug info names, with a copy of each in
// <run>/sources/ so the page never has to read the user's tree.
const srcFiles = (M.sources && M.sources.files) || [];
const asmCounts = (M.sources && M.sources.asm_counts) || {};
const srcByPath = new Map(srcFiles.map(f => [f.path, f]));
const srcLines = new Map();   // path -> string[]
let locFiles = new Set();     // files seen in the pass currently on screen

function sourceLines(path){
  if (srcLines.has(path)) return srcLines.get(path);
  const f = srcByPath.get(path);
  const lines = f && f.text != null ? f.text.split("\n") : null;
  srcLines.set(path, lines);
  return lines;
}

function sourceLine(path, line){
  const lines = sourceLines(path);
  return lines && line >= 1 && line <= lines.length ? lines[line-1] : null;
}

async function ensureSource(f){
  if (f.text != null || !f.url) return f.text ?? null;
  f.text = await fetchArtifact(f.url);
  srcLines.delete(f.path);
  return f.text;
}

//: instructions attributed to each file, so the picker can lead with the
//: file that actually generated the code rather than the first header
function fileWeight(f){
  let n = 0;
  for (const [k, v] of Object.entries(asmCounts))
    if (k.slice(0, k.lastIndexOf(":")) === f.path) n += v;
  return n;
}

function visiblePasses(){
  return M.passes.filter(p =>
    activeLevels.has(p.level) &&
    activePhases.has(p.pipeline) &&
    (!hideUnchanged || p.changed) &&
    (!query || p.pass_name.toLowerCase().includes(query)));
}

function renderList(){
  const vis = visiblePasses();
  $("passList").innerHTML = vis.map(p => `
    <div class="pass ${p.changed?'':'unchanged'} ${p.order===sel?'sel':''}" data-o="${p.order}">
      <span class="num">${String(p.order).padStart(3,'0')}</span>
      <span class="nm" title="${esc(p.pass_name)}">${esc(p.pass_name)}</span>
      <span class="badge ${p.changed?'chg':''}" title="${esc(M.phase_labels[p.pipeline]||p.pipeline)}">${p.level}</span>
    </div>`).join("") || '<div class="empty">no passes match</div>';
  $("passCount").textContent = `${vis.length} / ${M.passes.length} passes`;
  $("passCount").title = M.phases.map(ph =>
    `${M.phase_labels[ph]||ph}: ${M.passes.filter(p=>p.pipeline===ph).length}`).join("\n");
  for (const el of $("passList").children)
    if (el.dataset) el.onclick = () => { sel = +el.dataset.o; renderList(); renderDiff(); };
  const cur = $("passList").querySelector(".sel");
  if (cur) cur.scrollIntoView({block:"nearest"});
}

// ---------------------------------------------------------------- debug loc
// `-gline-tables-only` puts `!dbg !N` on IR instructions and a `!N =
// !DILocation(...)` table at the bottom of every dump, which parse_passes
// keeps with the filtered function.  Resolving it here means the before/after
// panes can be lined up by *source* line rather than by text.
function parseLocs(text){
  const files = new Map(), scopeFile = new Map(), locs = new Map();
  for (const ln of text.split("\n")){
    if (ln.charCodeAt(0) !== 33) continue;             // fast path: not "!"
    let m = /^!(\d+) = !DIFile\(filename:\s*"([^"]*)"(?:,\s*directory:\s*"([^"]*)")?/.exec(ln);
    if (m){ files.set(+m[1], m[3] ? m[3] + "/" + m[2] : m[2]); continue; }
    m = /^!(\d+) = !DILocation\(line:\s*(\d+)(?:,\s*column:\s*(\d+))?(?:,\s*scope:\s*!(\d+))?/.exec(ln);
    if (m){ locs.set(+m[1], {line:+m[2], col:+(m[3]||0), scope:m[4]?+m[4]:null}); continue; }
    m = /^!(\d+) = (?:distinct )?!DI\w+\((.*)\)\s*$/.exec(ln);
    if (m){
      const f = /\bfile:\s*!(\d+)/.exec(m[2]);
      if (f) scopeFile.set(+m[1], +f[1]);
    }
  }
  const out = new Map();
  for (const [id, loc] of locs){
    const file = files.get(scopeFile.get(loc.scope)) || "";
    const path = canonPath(file);
    out.set(id, {file: path, line: loc.line, col: loc.col, key: path + ":" + loc.line});
  }
  return out;
}

// MIR prints its debug location already resolved, as a trailing comment:
//   ... debug-location !21; hip_runtime.h:253:58 @[ t.hip.cpp:3:11 ]
// That is the only reliable location info in a pass dump - a function-scope
// LLVM IR print has no metadata table at all, and the `!N` ids are renumbered
// from pass to pass, so a bare `!dbg !35` cannot be resolved after the fact.
const MIR_LOC_RE = /([^\s@\[\];:]+):(\d+):(\d+)/g;
function mirLoc(line){
  if (!line.includes("debug-location")) return null;
  const comment = line.slice(line.lastIndexOf(";") + 1);
  const found = [...comment.matchAll(MIR_LOC_RE)];
  if (!found.length) return null;
  const [, path, ln, col] = found[0];
  const file = canonPath(path);
  // the last link of the inline chain is the user's own code
  const root = found[found.length-1];
  return {file, line:+ln, col:+col, key: file + ":" + ln,
          rootKey: canonPath(root[1]) + ":" + root[2]};
}

//: per line of `lines`, the source location it carries (or null)
function lineLocs(lines, locs){
  return lines.map(ln => {
    const mir = mirLoc(ln);
    if (mir) return mir;
    const m = /!dbg !(\d+)/.exec(ln);
    return m ? (locs.get(+m[1]) || null) : null;
  });
}

// Mirror of `debuginfo.canonical_path`: the compiler spells the same file both
// absolutely and relatively, and the two must collapse to one source entry.
function canonPath(p){
  if (!p) return p;
  const full = p.startsWith("/") || !M.base_dir ? p : M.base_dir + "/" + p;
  const out = [];
  for (const part of full.split("/")){
    if (part === ".." ) out.pop();
    else if (part !== "." && (part !== "" || !out.length)) out.push(part);
  }
  return out.join("/") || "/";
}

// Classic LCS diff over lines; `al`/`bl` are the parallel location arrays and
// ride along so the rendered rows keep their source attribution.
function diffLines(a, b, al, bl){
  const n = a.length, m = b.length, MAXC = 4000;
  const L = (arr, i) => (arr && arr[i]) || null;
  if (n > MAXC || m > MAXC){
    return {left:a.map((l,i)=>[l,'',L(al,i)]), right:b.map((l,i)=>[l,'',L(bl,i)])};
  }
  const dp = Array.from({length:n+1}, () => new Uint32Array(m+1));
  for (let i=n-1;i>=0;i--) for (let j=m-1;j>=0;j--)
    dp[i][j] = a[i]===b[j] ? dp[i+1][j+1]+1 : Math.max(dp[i+1][j], dp[i][j+1]);
  const left=[], right=[];
  let i=0,j=0;
  while(i<n && j<m){
    if(a[i]===b[j]){ left.push([a[i],'',L(al,i)]); right.push([b[j],'',L(bl,j)]); i++; j++; }
    else if(dp[i+1][j] >= dp[i][j+1]){ left.push([a[i],'del',L(al,i)]); right.push(['','',null]); i++; }
    else { left.push(['','',null]); right.push([b[j],'add',L(bl,j)]); j++; }
  }
  while(i<n){ left.push([a[i],'del',L(al,i)]); right.push(['','',null]); i++; }
  while(j<m){ left.push(['','',null]); right.push([b[j],'add',L(bl,j)]); j++; }
  return {left,right};
}

function paneHTML(title, rows){
  let no = 0, lastKey = null;
  const body = rows.map(([txt,cls,loc]) => {
    const g = txt === '' && cls === '' ? '' : String(++no);
    let head = "";
    if (showSrc && loc && loc.key !== lastKey){
      const src = sourceLine(loc.file, loc.line);
      if (src !== null)
        head = `<span class="srcline" title="${esc(loc.file)}:${loc.line}">` +
               `<span class="g">${loc.line}</span>${esc(src.trim())}</span>`;
    }
    if (loc) lastKey = loc.key;
    const root = loc && loc.rootKey && loc.rootKey !== loc.key ? loc.rootKey : "";
    const attrs = loc
      ? ` data-loc="${esc(loc.key)}"${root ? ` data-root="${esc(root)}"` : ""}` +
        ` title="${esc(loc.file)}:${loc.line}:${loc.col}` +
        `${root ? ` (inlined into ${esc(root)})` : ""}"`
      : "";
    const sg = showSrc ? `<span class="sg">${loc ? loc.line : ''}</span>` : "";
    return head + `<span class="ln ${cls}"${attrs}><span class="g">${g}</span>${sg}${esc(txt)}</span>`;
  }).join("");
  return `<div class="pane"><h3>${esc(title)}</h3><pre>${body}</pre></div>`;
}

// Hovering an instruction lights up every line from the same source location,
// in both panes - the cheapest possible before/after correlation.
function bindLocHover(root){
  root.onmouseover = e => {
    const el = e.target.closest(".ln[data-loc]");
    highlightLoc(el ? (el.dataset.root || el.dataset.loc) : null);
  };
  root.onmouseleave = () => highlightLoc(activeLoc);
}

let activeLoc = null;
// Matching `data-root` too means clicking a line of the user's kernel also
// lights up the instructions that were inlined into it from a header - which
// on a HIP kernel is most of them.
function highlightLoc(key){
  for (const el of document.querySelectorAll(".ln.locsel")) el.classList.remove("locsel");
  if (!key) return;
  const k = CSS.escape(key);
  for (const el of document.querySelectorAll(`.ln[data-loc="${k}"],.ln[data-root="${k}"]`))
    el.classList.add("locsel");
}

let diffToken = 0;
async function renderDiff(){
  const idx = M.passes.findIndex(p => p.order === sel);
  if (idx < 0){ $("diff").innerHTML = '<div class="empty">no pass selected</div>'; return; }
  const cur = M.passes[idx], prev = idx > 0 ? M.passes[idx-1] : null;
  $("passTitle").textContent = `${String(cur.order).padStart(3,'0')} · ${cur.pass_name}`;
  $("passMeta").textContent =
    `${cur.level}${cur.scope ? ' · ' + cur.scope : ''} · ${cur.changed ? 'changed' : 'unchanged'}`;
  const token = ++diffToken;
  if (M.lazy) $("diff").innerHTML = '<div class="empty">loading…</div>';
  const [prevText, curText] = await Promise.all([
    prev ? passBody(prev) : Promise.resolve(""), passBody(cur)]);
  if (token !== diffToken) return;  // a newer selection won
  const a = prevText.split("\n").slice(0, MAX_RENDER_LINES);
  const b = curText.split("\n").slice(0, MAX_RENDER_LINES);
  const al = lineLocs(a, parseLocs(prevText)), bl = lineLocs(b, parseLocs(curText));
  locFiles = new Set([...al, ...bl].filter(Boolean).map(l => l.file));
  // On a lazy run the source text is not embedded, so the interleave would
  // silently render nothing; fetch what this pass needs, then draw again.
  if (showSrc){
    const need = [...locFiles].map(p => srcByPath.get(p))
                              .filter(x => x && x.text == null && x.url);
    if (need.length){
      Promise.all(need.map(ensureSource))
             .then(() => { if (token === diffToken) renderDiff(); });
    }
  }
  // An LLVM IR pass printed at function scope carries `!dbg !N` with no
  // metadata table, and the ids are renumbered every pass, so they cannot be
  // resolved after the fact.  Say so instead of showing a blank gutter.
  $("srcNote").innerHTML =
    (srcFiles.length && !locFiles.size && /!dbg !\d+/.test(curText))
      ? '<div class="warnbar">no source locations in this pass — LLVM IR is printed ' +
        'at function scope, which omits the <code>!DILocation</code> table. ' +
        'Re-run with <code>--module-scope</code> for IR-level correlation; ' +
        'MIR passes and the Source tab correlate either way.</div>'
      : "";
  if (!split){
    $("diff").className = "diff uni";
    $("diff").innerHTML = paneHTML(`After ${cur.pass_name}`, b.map((l,i)=>[l,'',bl[i]]));
  } else {
    $("diff").className = "diff";
    const d = diffLines(a, b, al, bl);
    // Frontend/middle-end bodies are not saved by default, so the previous
    // *shown* pass is not always the previous pass that ran.  Say which one
    // this is actually diffed against.
    const gap = prev ? cur.order - prev.order - 1 : 0;
    const title = prev
      ? `Before (after ${prev.pass_name})` + (gap ? ` — ${gap} unsaved pass${gap===1?'':'es'} between` : "")
      : "Before (initial)";
    $("diff").innerHTML = paneHTML(title, d.left) + paneHTML(`After ${cur.pass_name}`, d.right);
  }
  bindLocHover($("diff"));
  highlightLoc(activeLoc);
}

const stageCache = new Map();
async function stageBody(s){
  if (!M.lazy) return s.content ?? "";
  if (stageCache.has(s.file)) return stageCache.get(s.file);
  const text = await fetchArtifact(s.file);
  stageCache.set(s.file, text);
  return text;
}

// Slice a whole-module stage artifact down to a single kernel instantiation.
// The variants come from resources.json, so `sym` is the exact mangled symbol
// the IR (`define ... @sym(`), assembly (`sym:` .. `.Lfunc_endN:`) and
// disassembly (`<addr> <sym>:` section) all use.
const VARIANT_FILTERABLE = new Set(["ll", "s", "disasm"]);
function filterVariant(text, ext, sym){
  if (!sym || !VARIANT_FILTERABLE.has(ext)) return text;
  const lines = text.split("\n");
  if (ext === "ll"){
    const out = [];
    for (const l of lines){  // keep the module header for context
      if (l.startsWith(";") || l.startsWith("source_filename") ||
          l.startsWith("target datalayout") || l.startsWith("target triple")) out.push(l);
      else if (l.trim() === "") continue;
      else break;
    }
    if (out.length) out.push("");
    const hit = l => l.startsWith("define") &&
      (l.includes("@" + sym + "(") || l.includes('@"' + sym + '"('));
    const braces = l => (l.split("{").length - 1) - (l.split("}").length - 1);
    let cap = false, depth = 0;
    for (const l of lines){
      if (!cap){ if (hit(l)){ cap = true; depth = braces(l); out.push(l); if (depth <= 0) cap = false; } continue; }
      out.push(l); depth += braces(l); if (depth <= 0) cap = false;
    }
    return out.length ? out.join("\n") : text;
  }
  if (ext === "s"){
    const out = []; let cap = false;
    for (const l of lines){
      if (!cap){ if (l.startsWith(sym + ":")){ cap = true; out.push(l); } continue; }
      out.push(l);
      if (/^\.Lfunc_end\d+:/.test(l)) break;
    }
    return out.length ? out.join("\n") : text;
  }
  // disasm: llvm-objdump prints `<addr> <sym>:` then the section until the next one
  const out = []; let cap = false; const hdr = /^[0-9a-fA-F]+ <(.+)>:$/;
  for (const l of lines){
    const m = l.match(hdr);
    if (m){ cap = (m[1] === sym); if (cap) out.push(l); continue; }
    if (cap) out.push(l);
  }
  return out.length ? out.join("\n") : text;
}

let stageVariant = "";  // mangled symbol, or "" for the whole module
function renderStages(){
  if (!M.stages.length){ $("stages").innerHTML = '<div class="empty">no stage artifacts</div>'; return; }
  let cur = 0;
  const variants = M.variants || [];
  const tabs = () => `<div class="tabs">${M.stages.map((s,i)=>
    `<div class="tab ${i===cur?'on':''}" data-i="${i}">${esc(s.label)}</div>`).join("")}</div>`;
  const picker = () => {
    if (variants.length < 2 || !VARIANT_FILTERABLE.has(M.stages[cur].ext)) return "";
    const opts = [`<option value="">All variants (${variants.length})</option>`]
      .concat(variants.map(v =>
        `<option value="${esc(v.sym)}" title="${esc(v.demangled)}" ` +
        `${v.sym===stageVariant?"selected":""}>${esc(v.label)}</option>`));
    return `<div class="variant-bar"><label>function</label>` +
           `<select id="variantSel">${opts.join("")}</select></div>`;
  };
  const bind = () => {
    $("stages").querySelectorAll(".tab").forEach(t =>
      t.onclick = () => { cur = +t.dataset.i; draw(); });
    const sv = $("variantSel");
    if (sv) sv.onchange = () => { stageVariant = sv.value; draw(); };
  };
  const draw = async () => {
    $("stages").innerHTML = tabs() + picker() + '<div class="empty">loading…</div>';
    bind();
    const want = cur;
    const s = M.stages[cur];
    let text = await stageBody(s);
    if (want !== cur) return;
    text = filterVariant(text, s.ext, stageVariant);
    const all = text.split("\n");
    const shown = all.slice(0, MAX_RENDER_LINES);
    const note = all.length > shown.length
      ? `<div class="warnbar">showing the first ${MAX_RENDER_LINES.toLocaleString()} of ` +
        `${all.length.toLocaleString()} lines — ` +
        `<a href="${encodeURIComponent(s.file)}">open ${esc(s.file)}</a> for the rest</div>`
      : "";
    $("stages").innerHTML = tabs() + picker() + note + `<pre>${shown.map((l,n)=>
      `<span class="ln"><span class="g">${n+1}</span>${esc(l)}</span>`).join("")}</pre>`;
    bind();
  };
  draw();
}

// ---------------------------------------------------------------- source tab
// Nsight Compute's source view, minus the profiler: each source line sits
// beside the number of machine instructions the compiler attributed to it via
// the DWARF `.loc` directives in the final assembly.
let srcCur = null;
function renderSource(){
  const el = $("source");
  if (!srcFiles.length){
    el.innerHTML = '<div class="empty">no debug line info — ' +
      'compile with -gline-tables-only (claudebolt adds it by default)</div>';
    return;
  }
  const ordered = srcFiles.slice().sort((a,b) => fileWeight(b) - fileWeight(a));
  if (srcCur === null) srcCur = ordered[0].path;

  const tabs = `<div class="tabs">${ordered.map(f => {
    const w = fileWeight(f);
    return `<div class="tab ${f.path===srcCur?'on':''}" data-p="${esc(f.path)}" ` +
           `title="${esc(f.path)}">${esc(f.name)}${w ? ` <span class="muted">${w}</span>` : ""}</div>`;
  }).join("")}</div>`;

  const f = srcByPath.get(srcCur);
  const bind = () => el.querySelectorAll(".tab").forEach(t =>
    t.onclick = () => { srcCur = t.dataset.p; renderSource(); });

  if (!f){ el.innerHTML = tabs; bind(); return; }
  if (f.missing){
    el.innerHTML = tabs + `<div class="warnbar">${esc(f.path)}: ${esc(f.missing)}</div>`;
    bind(); return;
  }

  const draw = all => {
    const lines = all.slice(0, MAX_RENDER_LINES);
    const clipped = all.length - lines.length;
    // line 0 is the compiler-generated bucket and has no row; letting it into
    // the scale would flatten every real bar against it
    const max = Math.max(1, ...Object.entries(asmCounts)
      .filter(([k]) => k.slice(0, k.lastIndexOf(":")) === f.path
                    && k.slice(k.lastIndexOf(":") + 1) !== "0")
      .map(([,v]) => v));
    const rows = lines.map((txt, i) => {
      const n = i + 1, key = f.path + ":" + n;
      const c = asmCounts[key] || 0;
      const bar = c ? `<span class="bar" style="width:${Math.round(100*c/max)}%"></span>` : "";
      return `<span class="ln srcrow ${c?'hot':''}" data-loc="${esc(key)}">` +
             `<span class="g">${n}</span>` +
             `<span class="cnt" title="${c} machine instruction${c===1?'':'s'}">${c||''}</span>` +
             `<span class="barcell">${bar}</span>${esc(txt)}</span>`;
    }).join("");
    // DWARF line 0 means "compiler-generated, no source line" — real
    // instructions that belong to no row and would otherwise vanish.
    const zero = asmCounts[f.path + ":0"] || 0;
    const total = fileWeight(f);
    el.innerHTML = tabs +
      `<div class="hint">${total.toLocaleString()} machine instructions from the DWARF ` +
      `<code>.loc</code> directives in <code>stage_final.s</code>` +
      (zero ? `, of which ${zero.toLocaleString()} are compiler-generated (line 0)` : "") +
      `; click a line to pin it in the pass diff` +
      (clipped ? ` &mdash; showing the first ${MAX_RENDER_LINES.toLocaleString()} of ` +
                 `${all.length.toLocaleString()} lines` : "") +
      `</div><pre>${rows}</pre>`;
    bind();
    el.querySelectorAll(".srcrow").forEach(r => r.onclick = () => {
      activeLoc = activeLoc === r.dataset.loc ? null : r.dataset.loc;
      el.querySelectorAll(".srcrow.pin").forEach(x => x.classList.remove("pin"));
      if (activeLoc) r.classList.add("pin");
      highlightLoc(activeLoc);
    });
  };

  const lines = sourceLines(f.path);
  if (lines) draw(lines);
  else {
    el.innerHTML = tabs + '<div class="empty">loading…</div>';
    bind();
    ensureSource(f).then(() => {
      const l = sourceLines(f.path);
      if (f.path !== srcCur) return;
      if (l) draw(l);
      else { el.innerHTML = tabs + '<div class="empty">source unavailable</div>'; bind(); }
    });
  }
}

// ------------------------------------------------------- correlate tab
// Nsight Compute's source/SASS view: pick a line of the kernel and see the
// LLVM IR and GCN instructions it became.  correlation.json records which
// *final* .ll / .s line numbers a source line maps to (precomputed because the
// artifacts are tens of MB); the pane then shows those lines highlighted inside
// a few lines of real context pulled from stage_final.{ll,s}, so the scheduler
// interleaving and register allocation around them stay visible.
let corrCur = null, corrFile = null, corrData = null, corrPending = null;
let corrVariant = "";        // mangled symbol to restrict the IR/GCN panes to, or ""
// pane layout, persisted across re-renders: column fractions and hide flags for
// [Source, LLVM IR, GCN].  Drag the handles to resize; toggle chips to hide.
let corrFracs = [1, 1, 1];
let corrHidden = [false, false, false];
const corrStageLines = {};   // ext -> string[] of the whole stage artifact
const corrRangeCache = {};   // "ext\0sym" -> [[start,end],...] line ranges of that symbol

// Line ranges (1-based, inclusive) that a single kernel instantiation occupies
// in the whole .ll / .s, so a source line's matches can be filtered down to the
// picked variant.  Mirrors filterVariant's boundary logic.
function symbolRanges(all, ext, sym){
  const ck = ext + "\u0000" + sym;
  if (corrRangeCache[ck]) return corrRangeCache[ck];
  const ranges = [];
  if (ext === "ll"){
    const hit = l => l.startsWith("define") &&
      (l.includes("@" + sym + "(") || l.includes('@"' + sym + '"('));
    const braces = l => (l.split("{").length - 1) - (l.split("}").length - 1);
    let depth = 0, start = -1;
    for (let i = 0; i < all.length; i++){
      const l = all[i];
      if (start < 0){
        if (hit(l)){ start = i + 1; depth = braces(l); if (depth <= 0){ ranges.push([start, i + 1]); start = -1; } }
      } else { depth += braces(l); if (depth <= 0){ ranges.push([start, i + 1]); start = -1; } }
    }
  } else if (ext === "s"){
    let start = -1;
    for (let i = 0; i < all.length; i++){
      const l = all[i];
      if (start < 0){ if (l.startsWith(sym + ":")) start = i + 1; }
      else if (/^\.Lfunc_end\d+:/.test(l)){ ranges.push([start, i + 1]); start = -1; }
    }
    if (start >= 0) ranges.push([start, all.length]);
  }
  return (corrRangeCache[ck] = ranges);
}
const inRanges = (n, ranges) => ranges.some(([a, b]) => n >= a && n <= b);

function loadCorrelation(){
  if (corrData) return Promise.resolve(corrData);
  if (M.correlation){ corrData = M.correlation; return Promise.resolve(corrData); }
  if (!M.correlation_url) return Promise.resolve(null);
  if (!corrPending)
    corrPending = fetch(M.correlation_url).then(r => r.ok ? r.json() : null)
                                          .then(d => (corrData = d));
  return corrPending;
}

// The whole .ll / .s, split into lines and cached, so a window can be cut
// around any matched line number.  Reuses the Stages tab's fetch + cache.
function stageLinesByExt(ext){
  if (corrStageLines[ext]) return Promise.resolve(corrStageLines[ext]);
  const s = (M.stages || []).find(x => x.ext === ext);
  if (!s) return Promise.resolve(null);
  return Promise.resolve(stageBody(s)).then(t => (corrStageLines[ext] = t.split("\n")));
}

function renderCorrelate(){
  const el = $("correlate");
  if (!srcFiles.length || (!M.correlation && !M.correlation_url)){
    el.innerHTML = '<div class="empty">no debug line info to correlate</div>';
    return;
  }
  const ordered = srcFiles.filter(f => !f.missing)
                          .sort((a,b) => fileWeight(b) - fileWeight(a));
  if (!ordered.length){ el.innerHTML = '<div class="empty">no source available</div>'; return; }
  if (corrFile === null) corrFile = ordered[0].path;
  const f = srcByPath.get(corrFile);

  const tabs = `<div class="tabs">${ordered.map(f2 =>
    `<div class="tab ${f2.path===corrFile?'on':''}" data-p="${esc(f2.path)}" ` +
    `title="${esc(f2.path)}">${esc(f2.name)}</div>`).join("")}</div>`;

  const variants = M.variants || [];
  const picker = () => {
    if (variants.length < 2) return "";
    const opts = [`<option value="">All variants (${variants.length})</option>`]
      .concat(variants.map(v =>
        `<option value="${esc(v.sym)}" title="${esc(v.demangled)}" ` +
        `${v.sym===corrVariant?"selected":""}>${esc(v.label)}</option>`));
    return `<div class="variant-bar"><label>kernel</label>` +
           `<select id="corrVariantSel">${opts.join("")}</select>` +
           `<span class="muted">restricts the IR / GCN panes to one instantiation</span></div>`;
  };

  const paneToggles = () =>
    `<div class="pane-toggles"><span class="muted">panes</span>` +
    ["Source", "LLVM IR", "GCN"].map((nm, i) =>
      `<button class="ptog${corrHidden[i] ? "" : " on"}" data-i="${i}">${nm}</button>`).join("") +
    `<span class="muted">drag the dividers to resize</span></div>`;

  const shell = srcBody =>
    `${tabs}${picker()}${paneToggles()}` +
    `<div class="corr-hint">Click any line — Source, LLVM IR or GCN — to correlate the ` +
    `other two. Reverse directions need the full IR / GCN, so pick a kernel above on a ` +
    `multi-variant run.</div>` +
    `<div class="tri">` +
    `<div class="tripane"><h3>Source &mdash; ${esc(f.name)}</h3>` +
      `<pre id="corrSrc">${srcBody}</pre></div>` +
    `<div class="tripane"><h3 id="corrLlHead">LLVM IR</h3>` +
      `<div class="corr-nav"><button onclick="corrNavStep('corrLl',-1)">Prev</button>` +
      `<span class="pos"></span><button onclick="corrNavStep('corrLl',1)">Next</button></div>` +
      `<pre id="corrLl"></pre></div>` +
    `<div class="tripane"><h3 id="corrSHead">GCN assembly</h3>` +
      `<div class="corr-nav"><button onclick="corrNavStep('corrS',-1)">Prev</button>` +
      `<span class="pos"></span><button onclick="corrNavStep('corrS',1)">Next</button></div>` +
      `<pre id="corrS"></pre></div></div>`;

  const bindTabs = () => {
    el.querySelectorAll(".tab").forEach(t =>
      t.onclick = () => { corrFile = t.dataset.p; corrCur = null; renderCorrelate(); });
    const sv = $("corrVariantSel");
    if (sv) sv.onchange = () => { corrVariant = sv.value; showCorrPanes(); };
    // hide / show a pane; never let the last visible one be hidden
    el.querySelectorAll(".ptog").forEach(b => b.onclick = () => {
      const i = +b.dataset.i, hiding = !corrHidden[i];
      if (hiding && corrHidden.filter(h => !h).length <= 1) return;
      corrHidden[i] = hiding;
      b.classList.toggle("on", !hiding);
      initTriResize();
    });
    initTriResize();  // (re)insert the drag handles + apply the saved layout
  };

  const lines = sourceLines(f.path);
  if (!lines || !corrData){
    el.innerHTML = shell('loading…');
    bindTabs();
    Promise.all([ensureSource(f), loadCorrelation()])
           .then(() => { if (f.path === corrFile) renderCorrelate(); });
    return;
  }

  const shown = lines.slice(0, MAX_RENDER_LINES);
  const src = shown.map((txt, i) => {
    const n = i + 1, key = f.path + ":" + n;
    const c = asmCounts[key] || 0;
    const hit = corrData.map[key];
    return `<span class="ln corrrow ${hit?'has':''} ${key===corrCur?'sel':''}" ` +
           `data-key="${esc(key)}"><span class="g">${n}</span>` +
           `<span class="cnt">${c||''}</span>${esc(txt)}</span>`;
  }).join("");

  el.innerHTML = shell(src);
  bindTabs();
  // Clicking a source line pivots the whole tab to it (source -> IR / GCN).
  el.querySelectorAll(".corrrow").forEach(r => r.onclick = () => {
    const key = r.dataset.key;
    pivotToKey((corrCur === key) ? null : key);
  });
  showCorrPanes();
}

const CORR_NONE = '<span class="ln muted">select a line in any pane</span>';
const CORR_GAP =
  '<span class="ln muted">no instructions here — this line was optimised away, ' +
  'folded into another, or inlined so its code is attributed to the callee</span>';
const CORR_VARIANT_GAP =
  '<span class="ln muted">no instructions for the selected kernel here — this line ' +
  'maps into other instantiations; pick "All variants" to see them</span>';

function showCorrPanes(){
  const hit = corrCur ? (corrData.map || {})[corrCur] : null;
  updateCorrHeads(hit);
  fillCorrPane("corrLl", "ll", hit);
  fillCorrPane("corrS", "s", hit);
}

// per-pane navigation state for prev/next on highlighted matches
const _corrNav = {};

// The reverse index: which source line a generated (IR / GCN) line came from.
// keys[] interns the "path:line" strings so the per-line maps stay small.
function srcKeyForGen(ext, n){
  if (!corrData) return null;
  const idxMap = ext === "ll" ? corrData.ll_index : corrData.s_index;
  if (!idxMap) return null;
  const idx = idxMap[n];
  if (idx === undefined || idx === null) return null;
  return (corrData.keys || [])[idx] || null;
}

// Re-anchor the whole tab on a source line `key` ("path:line"), regardless of
// which pane the click came from.  Everything is anchored on the source line,
// so this single pivot drives all six directions (src<->ll<->s).
function pivotToKey(key, opts){
  opts = opts || {};
  if (key){
    const path = key.slice(0, key.lastIndexOf(":"));
    if (path && path !== corrFile && srcByPath.has(path)){
      // the line belongs to another source file: switch to its tab, then
      // renderCorrelate repaints the source pane and calls showCorrPanes
      corrCur = key;
      corrFile = path;
      renderCorrelate();
      requestAnimationFrame(() => syncSourceSel(true));
      return;
    }
  }
  corrCur = key;
  syncSourceSel(opts.scrollSource);
  showCorrPanes();
}

// Move the source pane's selection highlight to corrCur without re-rendering it
// (so its scroll position is preserved on same-file pivots).
function syncSourceSel(scroll){
  const srcEl = $("corrSrc");
  if (!srcEl) return;
  srcEl.querySelectorAll(".corrrow.sel").forEach(x => x.classList.remove("sel"));
  if (!corrCur) return;
  const row = [...srcEl.querySelectorAll(".corrrow")].find(r => r.dataset.key === corrCur);
  if (row){
    row.classList.add("sel");
    if (scroll) row.scrollIntoView({block: "center", behavior: "smooth"});
  }
}

// Make every generated line clickable: clicking pivots back to its source line.
function bindGenClicks(el, ext){
  el.querySelectorAll(".corrgen").forEach(row => row.onclick = () => {
    const key = srcKeyForGen(ext, +row.dataset.n);
    if (key) pivotToKey(key, {scrollSource: true});
  });
}

function fillCorrPane(id, ext, hit){
  const el = $(id);
  if (!el) return;
  const nums = hit ? (hit[ext] || []).map(x => x[0]) : [];
  const varFilter = corrVariant && VARIANT_FILTERABLE.has(ext);
  // Nothing to anchor on and no variant to bound the size: prompt for a pick.
  // (Rendering the whole unfiltered .ll / .s would be tens of MB of DOM.)
  if (!corrCur && !varFilter){ el.innerHTML = CORR_NONE; _corrNav[id] = null; return; }
  stageLinesByExt(ext).then(all => {
    if ($(id) !== el) return;
    if (!all){
      // full stage text not shipped: fall back to the matched snippets
      if (!corrCur){ el.innerHTML = CORR_NONE; _corrNav[id] = null; return; }
      if (!nums.length){ el.innerHTML = CORR_GAP; _corrNav[id] = null; return; }
      el.innerHTML = hit[ext].map(([n, text]) =>
          `<span class="ln hitline corrgen" data-n="${n}"><span class="g">${n}</span>` +
          `${esc(text)}</span>`).join("");
      bindGenClicks(el, ext);
      return;
    }
    let use = nums;
    if (varFilter){
      const rg = symbolRanges(all, ext, corrVariant);
      use = nums.filter(n => inRanges(n, rg));
    }
    // A pivot is active but nothing here maps to it: explain the gap rather
    // than dumping the whole (possibly tens-of-MB) stage into the DOM.
    if (corrCur && !use.length){
      el.innerHTML = varFilter ? CORR_VARIANT_GAP : CORR_GAP;
      _corrNav[id] = null;
      return;
    }
    // the render window: the picked variant's line range, else the whole file
    // (only reached without a pivot when a variant bounds the size)
    let rangeStart = 1, rangeEnd = all.length;
    if (varFilter){
      const rg = symbolRanges(all, ext, corrVariant);
      if (rg.length){ rangeStart = rg[0][0]; rangeEnd = rg[rg.length-1][1]; }
    }
    // render the range, highlighting the correlated lines; every line is a
    // pivot point (.corrgen) so the reverse directions work from here
    const hits = new Set(use);
    let rows = "";
    for (let n = rangeStart; n <= rangeEnd; n++)
      rows += `<span class="ln corrgen${hits.has(n)?' hitline':''}" data-n="${n}">` +
              `<span class="g">${n}</span>${esc(all[n-1] ?? "")}</span>`;
    el.innerHTML = rows;
    bindGenClicks(el, ext);
    // set up prev/next navigation over the highlighted matches
    const sorted = [...hits].sort((a,b) => a - b);
    _corrNav[id] = {sorted, cur: -1, el};
    if (sorted.length) corrNavJump(id, 0);
  });
}

function corrNavJump(id, idx){
  const nav = _corrNav[id];
  if (!nav || !nav.sorted.length) return;
  nav.cur = Math.max(0, Math.min(idx, nav.sorted.length - 1));
  const n = nav.sorted[nav.cur];
  const row = nav.el.querySelector(`[data-n="${n}"]`);
  if (row) row.scrollIntoView({block:"center", behavior:"smooth"});
  // update the nav bar counter in the pane header
  const counter = nav.el.closest(".tripane")?.querySelector(".corr-nav .pos");
  if (counter) counter.textContent = `${nav.cur+1} / ${nav.sorted.length}`;
}

function corrNavStep(id, dir){
  const nav = _corrNav[id];
  if (!nav) return;
  corrNavJump(id, nav.cur + dir);
}

function updateCorrHeads(hit){
  const head = (id, label, kept, total) => {
    const e = $(id);
    if (!e) return;
    e.innerHTML = !hit ? esc(label)
      : `${esc(label)} <span class="muted">${total.toLocaleString()} line` +
        `${total===1?'':'s'}${kept < total ? ` (first ${kept})` : ""}</span>`;
  };
  head("corrLlHead", "LLVM IR", hit ? hit.ll.length : 0, hit ? hit.ll_total : 0);
  head("corrSHead", "GCN assembly", hit ? hit.s.length : 0, hit ? hit.s_total : 0);
}

let mcaVariant = "";    // mangled symbol; empty = primary
let mcaRegionSel = "";  // marked-region label within a variant; empty = first

function renderMca(){
  const m = M.mca;
  const el = $("mca");
  if (!m){ el.innerHTML = '<div class="empty">llvm-mca was not run</div>'; return; }

  // per-variant picker
  const pv = m.per_variant || {};
  const syms = Object.keys(pv);
  const variants = M.variants || [];
  let picker = "";
  if (syms.length > 1){
    const opts = syms.map(s => {
      const v = variants.find(v => v.sym === s);
      const label = v ? v.label : s.slice(0, 60);
      const sel = (mcaVariant === s || (!mcaVariant && s === (M.mca.arch ? s : ""))) ? " selected" : "";
      return `<option value="${esc(s)}" title="${esc(v?.demangled || s)}"${sel}>${esc(label)}</option>`;
    });
    picker = `<div class="variant-bar"><label>kernel</label>` +
      `<select id="mcaVariantSel">${opts.join("")}</select></div>`;
  }

  // resolve which variant's data to show
  let variantData = mcaVariant ? pv[mcaVariant] : null;
  if (!variantData) variantData = pv[Object.keys(pv)[0]] || m;  // fallback to primary

  // a variant may carry several # LLVM-MCA-BEGIN regions; pick one to display
  const regions = variantData.regions || null;
  let cur = variantData, regPicker = "";
  if (regions && regions.length > 1){
    const labelOf = (r,i) => (r.region && (r.region.label || r.region.kind)) || `region ${i+1}`;
    let idx = regions.findIndex((r,i) => labelOf(r,i) === mcaRegionSel);
    if (idx < 0) idx = 0;
    cur = regions[idx];
    const opts = regions.map((r,i) =>
      `<option value="${esc(labelOf(r,i))}"${i===idx?" selected":""}>${esc(labelOf(r,i))}` +
      `${r.region && r.region.instructions!=null ? ` (${r.region.instructions} instr)` : ""}</option>`);
    regPicker = `<div class="variant-bar"><label>region</label>` +
      `<select id="mcaRegionSel">${opts.join("")}</select>` +
      `<span class="muted">marked # LLVM-MCA-BEGIN regions in this kernel</span></div>`;
  }
  const head = picker + regPicker;

  if (!cur.available){
    el.innerHTML = head +
      `<div class="warnbar">MCA model unavailable — ${esc(cur.reason||'')}</div>` +
      `<pre class="ln">${esc(cur.detail||'')}</pre>`;
    bindMcaPicker();
    return;
  }
  const s = cur.summary || {};
  const rows = Object.entries(s).map(([k,v]) =>
    `<tr><td class="l">${esc(k)}</td><td>${esc(String(v))}</td></tr>`).join("");
  el.innerHTML = head +
    mcaRegion(cur.region) +
    (cur.warnings||[]).map(w=>`<div class="warnbar">${esc(w)}</div>`).join("") +
    `<div class="section-title">Summary</div><table class="res">${rows}</table>` +
    mcaByInstruction(cur);
  bindMcaPicker();
}

function bindMcaPicker(){
  const sel = $("mcaVariantSel");
  if (sel) sel.onchange = () => { mcaVariant = sel.value; mcaRegionSel = ""; renderMca(); };
  const rsel = $("mcaRegionSel");
  if (rsel) rsel.onchange = () => { mcaRegionSel = rsel.value; renderMca(); };
}

// Describe which slice of code these numbers are for: the whole point of the
// tab is that it is the *mainloop*, not the whole kernel.
function mcaRegion(r){
  if (!r) return "";
  const warn = r.auto_detected
    ? `<div class="warnbar">Auto-selected region — may not correspond to the actual hot ` +
      `region. Add <code>asm volatile("# LLVM-MCA-BEGIN name")</code> / <code>LLVM-MCA-END</code> ` +
      `in your source to mark the region explicitly.</div>`
    : "";
  if (r.kind === "mca-marker")
    return `<div class="mca-region"><b>Marked region</b> <code>${esc(r.label||'?')}</code> ` +
      `&mdash; ${r.instructions} instructions ` +
      `<span class="muted">(from # LLVM-MCA-BEGIN / # LLVM-MCA-END in source)</span></div>`;
  if (r.kind === "mainloop")
    return warn + `<div class="mca-region"><b>Main loop</b> at <code>${esc(r.label||'?')}</code> ` +
      `&mdash; ${r.instructions} instructions, modelled as a steady-state block ` +
      `<span class="muted">(prologue/epilogue excluded)</span></div>`;
  return warn + `<div class="mca-region"><b>Whole kernel</b> ` +
    `<span class="muted">(no loop back-edge found — showing the full function)</span></div>`;
}

// The CPU-style port table: one row per instruction, one column per hardware
// unit, each cell a heat-shaded pressure so you can see at a glance which
// execution unit every instruction lands on and where the loop is bottlenecked.
function mcaByInstruction(m){
  const names = m.resource_names || (m.resources||[]).map(r=>r.name);
  const ins = m.instructions || [];
  if (!names.length || !ins.length){
    // fall back to the old aggregate view if the per-instruction table is absent
    const press = (m.resources||[]).map(r =>
      `<tr><td class="l">${esc(r.name)}</td><td>${r.pressure===null?'-':r.pressure}</td></tr>`).join("");
    return press ? `<div class="section-title">Resource pressure per iteration</div>
      <table class="res"><tr><th class="l">Unit</th><th>Pressure</th></tr>${press}</table>` : "";
  }
  // per-column max so the heat scale is meaningful for each unit independently
  const colMax = names.map((_,c) =>
    Math.max(0, ...ins.map(i => (i.pressure||[])[c] || 0)));
  const short = n => n.replace(/^HW/, "");
  const totals = (m.resources||[]).reduce((a,r)=>(a[r.name]=r.pressure,a),{});

  const head = `<thead><tr>
    <th class="n">#</th><th style="text-align:left">instruction</th>
    <th title="micro-ops">uOps</th><th title="latency (cycles)">Lat</th>
    <th title="reciprocal throughput">RThru</th>
    ${names.map(n=>`<th class="port" title="${esc(n)}">${esc(short(n))}</th>`).join("")}
  </tr></thead>`;

  const cell = (p, c) => {
    if (p === null || p === undefined) return `<td class="port">·</td>`;
    const a = colMax[c] ? Math.min(1, p/colMax[c])*0.65 : 0;
    return `<td class="port" style="background:rgba(137,180,250,${a.toFixed(3)});` +
           `color:var(--fg)">${p}</td>`;
  };
  const body = ins.map((i,n) => `<tr>
    <td class="n">${n+1}</td>
    <td class="ins" title="${esc(i.text)}">${esc(i.text)}</td>
    <td>${i.uops ?? ''}</td><td>${i.latency ?? ''}</td><td>${i.rthroughput ?? ''}</td>
    ${names.map((_,c)=>cell((i.pressure||[])[c], c)).join("")}
  </tr>`).join("");

  const foot = `<tr><td class="n"></td><td class="ins"><b>pressure / iteration</b></td>
    <td></td><td></td><td></td>
    ${names.map(n=>`<td class="port"><b>${totals[n]===null||totals[n]===undefined?'·':totals[n]}</b></td>`).join("")}
  </tr>`;

  return `<div class="section-title">Per-instruction execution-unit pressure</div>
    <div class="mca-wrap"><table class="mca">${head}<tbody>${body}${foot}</tbody></table></div>`;
}

function renderText(id, text){
  $(id).innerHTML = text
    ? `<pre>${text.split("\n").map((l,n)=>
        `<span class="ln"><span class="g">${n+1}</span>${esc(l)}</span>`).join("")}</pre>`
    : '<div class="empty">nothing to show</div>';
}

function renderBanner(){
  const k = (M.resources.kernels||[])[0];
  const kname = (k && k.short) || M.kernel;
  const parts = [`<div class="kv"><span class="k">backend</span><span class="v">${esc(M.backend)}</span></div>`,
                 `<div class="kv"><span class="k">kernel</span>` +
                 `<span class="v kname" title="${esc((k&&k.name)||M.kernel)}">${esc(kname)}</span></div>`];
  if (M.resources.arch)
    parts.push(`<div class="kv"><span class="k">arch</span><span class="v">${esc(M.resources.arch)}</span></div>`);
  if (k){
    const cap = (M.resources.limits||{}).vgpr_per_thread_cap || 255;
    const o = k.occupancy || {};
    parts.push(
      `<div class="kv"><span class="k">VGPR</span><span class="v ${k.vgpr>cap?'bad':''}">${k.vgpr}</span></div>`,
      `<div class="kv"><span class="k">AGPR</span><span class="v">${k.agpr}</span></div>`,
      `<div class="kv"><span class="k">SGPR</span><span class="v">${k.sgpr}</span></div>`,
      `<div class="kv"><span class="k" title="Static LDS from .amdgpu_metadata; extern __shared__ (dynamic) shows 0">LDS (static)</span><span class="v">${k.lds_bytes.toLocaleString()} B</span></div>`,
      `<div class="kv"><span class="k">scratch</span><span class="v ${k.scratch_bytes?'warn':''}">${k.scratch_bytes} B</span></div>`,
      `<div class="kv"><span class="k">spills</span><span class="v ${(k.vgpr_spills+k.sgpr_spills)?'bad':''}">${k.vgpr_spills}v/${k.sgpr_spills}s</span></div>`,
      `<div class="kv"><span class="k">waves/SIMD</span><span class="v ${o.waves_per_simd<2?'warn':''}">${o.waves_per_simd ?? '?'}</span></div>`,
      `<div class="kv"><span class="k">limited by</span><span class="v">${esc((o.limited_by||[]).join(', '))}</span></div>`);
  }
  $("banner").innerHTML = parts.join("");
  $("warnings").innerHTML = warningsHTML();
}

const WARN_LABELS = {
  spill: "kernels spill registers",
  over_vgpr_cap: "kernels exceed the VGPR encoding cap",
  no_metadata: "resource metadata missing",
};

// A 144-instantiation build produces ~300 per-kernel warnings.  Printed one
// per line they bury every tab, so group by kind and keep the detail one
// click away.
function warningsHTML(){
  let out = "";
  if (M.lazy)
    out += `<div class="warnbar">${(M.artifact_bytes/1e6).toFixed(0)} MB of IR in this run: ` +
      `pass and stage bodies are loaded on demand, so open this page through ` +
      `<code>python3 -m claudebolt.serve</code> rather than as a local file</div>`;

  const groups = new Map();
  for (const w of (M.resources.warnings||[])){
    // tolerate the older flat-string form
    const o = typeof w === "string" ? {kind:"other", kernel:"", text:w} : w;
    if (!groups.has(o.kind)) groups.set(o.kind, []);
    groups.get(o.kind).push(o);
  }
  for (const [kind, ws] of groups){
    const label = WARN_LABELS[kind];
    if (!label || ws.length === 1){
      out += ws.map(w => `<div class="warnbar">${esc(w.kernel ? w.kernel + ": " : "")}` +
                         `${esc(w.text)}</div>`).join("");
      continue;
    }
    const rows = ws.map(w =>
      `<div class="wrow"><span class="wk">${esc(w.kernel)}</span>${esc(w.text)}</div>`).join("");
    out += `<details class="warnbar"><summary>${ws.length} ${esc(label)}</summary>` +
           `<div class="wlist">${rows}</div></details>`;
  }
  return out;
}

function renderResources(){
  const ks = M.resources.kernels || [];
  if (!ks.length){ $("resources").innerHTML = '<div class="empty">no resource metadata</div>'; return; }
  const cols = ["vgpr","agpr","sgpr","lds_bytes","scratch_bytes","kernarg_bytes",
                "vgpr_spills","sgpr_spills","max_flat_workgroup_size"];
  const LDS_TIP = "This is the static LDS (group_segment_fixed_size from .amdgpu_metadata). " +
    "Kernels using extern __shared__ (dynamic LDS) will show 0 here — the actual " +
    "LDS size is set at launch and only visible in a runtime profile (rocprof).";
  const colLabels = {
    lds_bytes: `static LDS (B) <span class="info-i" title="${esc(LDS_TIP)}">&#9432;</span>`
  };
  const occ = ["warps_per_block","block_lim_regs","block_lim_sgpr","block_lim_lds",
               "block_lim_waves","blocks_per_wgp","warps_per_wgp","waves_per_simd"];
  // the mangled symbol is 200+ characters and identical for the first 60 of
  // them across instantiations; show the demangled short form, keep the
  // symbol in the tooltip
  const label = k => `<td class="l kname" title="${esc(k.name)}">`  +
                     `${esc(k.short || k.name)}</td>`;
  $("resources").innerHTML =
    `<div class="section-title">Kernel resources</div><table class="res">
      <tr><th class="l">kernel</th>${cols.map(c=>`<th>${colLabels[c]||c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr>${label(k)}${cols.map(c=>`<td>${esc(String(k[c]))}</td>`).join("")}</tr>`).join("")}
     </table>
     <div class="section-title">Static occupancy (per WGP)</div><table class="res">
      <tr><th class="l">kernel</th>${occ.map(c=>`<th>${c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr>${label(k)}${occ.map(c=>
         `<td>${esc(String((k.occupancy||{})[c] ?? '-'))}</td>`).join("")}</tr>`).join("")}
     </table>`;
}

// ------------------------------------------------------------- scheduler tab
// Renders scheduler.json: the LLVM machine scheduler's SU-DAG for the
// MCA-marked mainloop, the final in-order schedule with per-SU latency / depth
// / height (critical-path metrics), the pick-by-pick decision log, and a
// Graphviz export.  Data is produced offline by scheduler.py against an
// assertions llc; the viewer only draws it.
let schedK = 0, schedR = 0, schedRight = "edges", schedSel = null;
let schedSplit = null;   // left-column width in px (null = 50%), persists across re-renders

function schedRegion(){
  const s = M.scheduler;
  if (!s || !s.kernels || !s.kernels.length) return null;
  const k = s.kernels[Math.min(schedK, s.kernels.length - 1)];
  if (!k.regions.length) return null;
  return {k, r: k.regions[Math.min(schedR, k.regions.length - 1)]};
}

function schedOrder(r){
  const byId = new Map(r.sus.map(su => [su.id, su]));
  const order = (r.schedule && r.schedule.length) ? r.schedule : r.sus.map(su => su.id);
  return order.map(id => byId.get(id)).filter(Boolean);
}

// A Graphviz digraph of the region DAG: nodes labelled with opcode+latency,
// edges labelled with dependency kind/latency (dashed if artificial).  Paste
// into `dot -Tsvg` for a real picture — too heavy to lay out in-browser.
function schedDot(k, r){
  const byId = new Map(r.sus.map(su => [su.id, su]));
  let out = `digraph "bb.${r.bb}" {\n  rankdir=TB; node [shape=box,fontname="monospace"];\n`;
  for (const su of r.sus){
    const lbl = `SU${su.id}\\n${su.opcode||'?'}\\nlat=${su.latency??'?'} h=${su.height??'?'}`;
    out += `  ${su.id} [label="${lbl}"];\n`;
  }
  for (const e of r.edges){
    if (!byId.has(e.src) || !byId.has(e.dst)) continue;
    const style = e.artificial ? ",style=dashed" : "";
    out += `  ${e.src} -> ${e.dst} [label="${kindName(e.kind)}/${e.latency}"${style}];\n`;
  }
  return out + "}\n";
}

function copySchedDot(){
  const rg = schedRegion();
  if (!rg) return;
  const dot = schedDot(rg.k, rg.r);
  const done = () => { const b = $("schedDotBtn"); if (b){ b.textContent = "copied \u2713";
    setTimeout(() => b.textContent = "copy .dot", 1200); } };
  if (navigator.clipboard && navigator.clipboard.writeText)
    navigator.clipboard.writeText(dot).then(done, () => schedShowDot(dot));
  else schedShowDot(dot);
}
function schedShowDot(dot){
  const w = window.open("", "_blank");
  if (w){ w.document.write("<pre>" + esc(dot) + "</pre>"); w.document.close(); }
}

// ---- inline SVG rendering of the region DAG (no graphviz needed) ----------
// Two layouts over the same nodes/edges:
//   "sched": y = position in the FINAL schedule (same order as the table on
//            the left), x = instruction-class swimlane. Dependency edges are
//            drawn as curves; this is "the DAG edges on top of the schedule".
//   "dag":   classic layered DAG, layer = SU depth, x = schedule order within
//            the layer.
// Edge colour encodes the kind (Data / Out+Anti / Ord), dashed = artificial,
// stroke width grows with latency. Click a node to select it (+ highlight its
// edges); "save SVG"/"save PNG" export the picture.
let schedGraphMode = "sched";
// edge-category highlight (click a legend chip): null | "Data" | "Out" | "Anti" | "Ord" | "artificial"
let schedEdgeHL = null;
// LLVM's SDep kinds in hardware terms
const SCHED_KIND_NAME = {Data:"RAW", Out:"WAW", Anti:"WAR", Ord:"Ord"};
const kindName = k => SCHED_KIND_NAME[k] || k;
function schedEdgeInHL(e){
  if (!schedEdgeHL) return true;
  if (schedEdgeHL === "artificial") return !!e.artificial;
  return e.kind === schedEdgeHL;
}
const SCHED_LANES = ["WMMA", "LDS", "VMEM", "VALU", "SALU", "other"];
function schedClass(op){
  op = op || "";
  if (/^V_WMMA|^V_SWMMAC|^V_MFMA/.test(op)) return "WMMA";
  if (/^DS_/.test(op) || /^BUNDLE/.test(op)) return "LDS";
  if (/^(GLOBAL|BUFFER|FLAT|SCRATCH)_/.test(op)) return "VMEM";
  if (/^V_/.test(op)) return "VALU";
  if (/^S_/.test(op)) return "SALU";
  return "other";
}
// Palette: Okabe–Ito (colour-blind safe) on the viewer's Catppuccin-Mocha dark
// theme; hex constants rather than CSS vars so a saved SVG/PNG looks the same.
const SCHED_BG = "#1e1e2e", SCHED_LANE = ["#181825", "#313244"], SCHED_FG = "#cdd6f4", SCHED_MUTED = "#a6adc8";
const SCHED_COLORS = {WMMA:"#d55e00", LDS:"#56b4e9", VMEM:"#cc79a7", VALU:"#f0e442", SALU:"#009e73", other:"#9399b2"};
const SCHED_TEXT   = {WMMA:"#ffffff", LDS:"#11111b", VMEM:"#11111b", VALU:"#11111b", SALU:"#ffffff", other:"#11111b"};
// edge kinds differ in colour AND dash so they stay distinguishable without colour
const SCHED_EDGE = {Data:["#56b4e9", ""], Out:["#e69f00", "3 3"], Anti:["#e69f00", "3 3"], Ord:["#9399b2", "1 3"]};
const SCHED_SEL = "#f0e442";
function schedEdgeStyle(e){
  const [col, dash] = SCHED_EDGE[e.kind] || SCHED_EDGE.Ord;
  return [col, e.artificial ? "7 3" : dash];
}
function schedSvg(r, mode){
  const order = schedOrder(r);
  if (!order.length) return "";
  const pos = new Map(order.map((su, i) => [su.id, i]));
  const byId = new Map(r.sus.map(su => [su.id, su]));
  const rowH = 18, laneW = 150, pad = 40, labW = 230;
  let W, H, xy;
  const hasCycles = order.every(su => su.cycle != null && su.side !== "bot");
  if (mode === "time" && !hasCycles) mode = "sched";
  if (mode === "sched" || mode === "time"){
    const yOf = su => mode === "time" ? su.cycle : pos.get(su.id);
    const rows = mode === "time" ? Math.max(...order.map(su => su.cycle)) + 1 : order.length;
    const rh = mode === "time" ? 14 : rowH;
    W = pad + SCHED_LANES.length * laneW + labW; H = pad + rows * rh + pad;
    xy = su => [pad + SCHED_LANES.indexOf(schedClass(su.opcode)) * laneW + laneW / 2, pad + yOf(su) * rh + rh / 2];
    if (mode === "time"){
      // cycle ruler every 10 model cycles
      var ruler = "";
      for (let c = 0; c < rows; c += 10)
        ruler += `<line x1="${pad - 6}" x2="${pad + SCHED_LANES.length * laneW}" y1="${pad + c * rh}" y2="${pad + c * rh}" stroke="#45475a" stroke-width="0.6"/>` +
                 `<text x="${pad - 8}" y="${pad + c * rh + 3}" text-anchor="end" fill="${SCHED_MUTED}">${c}c</text>`;
    }
  } else {
    const layers = new Map();
    for (const su of order){ const d = su.depth ?? 0; if (!layers.has(d)) layers.set(d, []); layers.get(d).push(su); }
    const ds = [...layers.keys()].sort((a, b) => a - b);
    const maxW = Math.max(...ds.map(d => layers.get(d).length));
    const colW = 120, rowG = 70;
    W = pad * 2 + Math.max(maxW, 1) * colW; H = pad * 2 + ds.length * rowG;
    xy = su => { const d = su.depth ?? 0, L = layers.get(d); const i = L.indexOf(su);
      return [pad + (W - 2 * pad) * (i + 0.5) / L.length, pad + ds.indexOf(d) * rowG + rowG / 2]; };
  }
  const sel = schedSel;
  let s = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="monospace" font-size="10">` +
    `<rect width="100%" height="100%" fill="${SCHED_BG}"/>` +
    `<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
    `<path d="M0,0 L10,5 L0,10 z" fill="${SCHED_MUTED}"/></marker></defs>`;
  if (mode === "sched" || mode === "time"){
    SCHED_LANES.forEach((l, i) => { const x = pad + i * laneW;
      s += `<rect x="${x}" y="${pad - 14}" width="${laneW}" height="${H - pad - 20}" fill="${SCHED_LANE[i % 2]}"/>` +
           `<text x="${x + laneW / 2}" y="${pad - 18}" text-anchor="middle" fill="${SCHED_COLORS[l]}" font-weight="bold">${l}</text>`; });
    if (mode === "time") s += ruler;
  }
  // edges first (under the nodes)
  for (const e of r.edges){
    const a = byId.get(e.src), b = byId.get(e.dst); if (!a || !b) continue;
    const [x1, y1] = xy(a), [x2, y2] = xy(b);
    const hot = sel != null && (e.src === sel || e.dst === sel);
    const inHL = schedEdgeInHL(e);
    const w = hot || (schedEdgeHL && inHL) ? 2.5 : Math.min(3, 0.6 + (e.latency || 0) / 10);
    const [ecol, edash] = schedEdgeStyle(e);
    const dash = edash ? ` stroke-dasharray="${edash}"` : "";
    let op = sel != null && !hot ? 0.12 : (e.kind === "Data" ? 0.8 : 0.5);
    if (schedEdgeHL) op = inHL ? (sel != null && !hot ? 0.3 : 0.95) : 0.06;
    const dx = mode !== "dag" ? Math.max(40, Math.abs(y2 - y1) / 2) : 0;
    const d = mode !== "dag"
      ? `M${x1},${y1} C${x1 + dx},${y1} ${x2 + dx},${y2} ${x2},${y2}`
      : `M${x1},${y1} C${x1},${(y1 + y2) / 2} ${x2},${(y1 + y2) / 2} ${x2},${y2}`;
    s += `<path d="${d}" fill="none" stroke="${hot ? SCHED_SEL : ecol}" stroke-width="${w}" opacity="${op}"${dash} marker-end="url(#arr)">` +
         `<title>SU${e.src} \u2192 SU${e.dst}  ${kindName(e.kind)} lat=${e.latency}${e.reg ? ' ' + esc(e.reg) : ''}${e.artificial ? ' (artificial)' : ''}</title></path>`;
  }
  for (const su of order){
    const [x, y] = xy(su), c = schedClass(su.opcode), hot = sel === su.id;
    const w = mode !== "dag" ? 120 : 100;
    s += `<g class="nd" data-su="${su.id}" style="cursor:pointer">` +
      `<rect x="${x - w / 2}" y="${y - 7}" width="${w}" height="14" rx="${c === 'LDS' || c === 'VMEM' ? 7 : 2}" fill="${SCHED_COLORS[c]}" fill-opacity="${hot ? 1 : 0.9}" stroke="${hot ? SCHED_SEL : SCHED_BG}" stroke-width="${hot ? 2.5 : 1}"/>` +
      `<text x="${x}" y="${y + 3.5}" text-anchor="middle" fill="${SCHED_TEXT[c]}">` +
      `${esc((su.opcode || '?').replace(/_e(32|64)$|_gfx\d+$|_twoaddr$/, '').slice(0, 17))}</text>` +
      `<title>#${pos.get(su.id)} SU${su.id} ${esc(su.opcode || '')}\nlat=${su.latency} depth=${su.depth} height=${su.height}${su.cycle != null ? ' issue@' + su.cycle + 'c' + (su.side === 'bot' ? ' (from end)' : '') : ''}\n${esc(su.mi || '')}${su.src ? '\n' + esc(su.src) : ''}</title></g>`;
    if (mode !== "dag")
      s += `<text x="${pad + SCHED_LANES.length * laneW + 6}" y="${y + 3.5}" fill="${SCHED_MUTED}">#${pos.get(su.id)} SU${su.id}${su.cycle != null ? ' @' + su.cycle + 'c' : ''} lat${su.latency ?? '?'} h${su.height ?? '?'}</text>`;
  }
  return s + `</svg>`;
}
function schedGraphView(r){
  const order = schedOrder(r);
  const hasCycles = order.length && order.every(su => su.cycle != null && su.side !== "bot");
  const EDGE_HELP = {
    Data: "RAW (LLVM SDep::Data) \u2014 true dependence: the destination reads a register the source writes. Edge latency = the producer's model write latency (lat column), i.e. the cycles the consumer must wait. The only edge kind that carries values; RAW chains define d/h and the critical path.",
    Out:  "WAW (SDep::Output) \u2014 both nodes write the same register (e.g. consecutive WMMAs accumulating into the same d[ir][ikw], or physical-register reuse after RA). Latency 0/1: a pure ordering constraint, no data flows.",
    Anti: "WAR (SDep::Anti) \u2014 the destination overwrites a register the source still reads. Latency 0/1: pre-RA it comes from tied operands (two-address WMMA $vdst = $src2), post-RA from register reuse. Ordering only.",
    Ord:  "Ord (SDep::Order) \u2014 non-register ordering: memory dependences alias analysis cannot disprove (ds_store before a ds_load to possibly the same LDS address), barrier / waitcnt / volatile ordering (the LLVM-MCA asm markers), and the chain to the region exit. Not a resource conflict: resource contention is modelled per cycle (HWVALU/HWLGKM counts), not as edges.",
    artificial: "artificial \u2014 edges added by a DAG mutation rather than by the program: the IGroupLP sched_group_barrier / iglp_opt pipeline (forces the [DS, WMMA, VALU] grouping), load/store clustering (keeps adjacent memory ops together), AMDGPU's MFMA/WMMA shadow fill, etc. Drawn with the colour of their kind and a long dash.",
  };
  const chip = (key, label, col, dash) => `<span class="echip${schedEdgeHL===key?' on':''}" data-k="${key}" ` +
    `style="color:${col}" title="click: highlight only these edges (click again to clear)">` +
    `<svg width="26" height="8"><line x1="1" y1="4" x2="25" y2="4" stroke="${col}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ''}/></svg> ${label}` +
    `<span class="info" tabindex="0" data-noclick="1">i<span class="tip">${esc(EDGE_HELP[key] || "")}</span></span></span>`;
  const bar = `<div class="sched-graph-bar">` +
    `<button id="schedGmSched" class="${schedGraphMode==='sched'?'on':''}">schedule order</button>` +
    `<button id="schedGmTime" class="${schedGraphMode==='time'?'on':''}"${hasCycles ? '' : ' disabled title="no top-down model cycles for this region"'}>model cycles</button>` +
    `<button id="schedGmDag" class="${schedGraphMode==='dag'?'on':''}">layered DAG</button>` +
    `<button id="schedSvgSave">save SVG</button><button id="schedPngSave">save PNG</button>` +
    `<span class="muted">edges:</span> ` +
    chip("Data", "RAW", "#56b4e9", "") + chip("Out", "WAW", "#e69f00", "3 3") + chip("Anti", "WAR", "#e69f00", "3 3") +
    chip("Ord", "Ord", "#9399b2", "1 3") + chip("artificial", "artificial", SCHED_FG, "7 3") +
    `<span class="muted">width ~ latency; <span style="color:#f0e442">yellow</span> = selected node</span></div>`;
  return bar + `<div class="sched-svg" id="schedSvgBox">${schedSvg(r, schedGraphMode)}</div>`;
}
function schedSaveSvg(asPng){
  const box = $("schedSvgBox"); if (!box) return;
  const svgEl = box.querySelector("svg"); if (!svgEl) return;
  const rg = schedRegion(); const base = `sched_bb${rg ? rg.r.bb : 'x'}_${schedGraphMode}`;
  const xml = new XMLSerializer().serializeToString(svgEl);
  const dl = (href, name) => { const a = document.createElement("a"); a.href = href; a.download = name; document.body.appendChild(a); a.click(); a.remove(); };
  if (!asPng){ dl(URL.createObjectURL(new Blob([xml], {type: "image/svg+xml"})), base + ".svg"); return; }
  const img = new Image();
  img.onload = () => { const c = document.createElement("canvas"); const k = 2;
    c.width = svgEl.width.baseVal.value * k; c.height = svgEl.height.baseVal.value * k;
    const g = c.getContext("2d"); g.scale(k, k); g.drawImage(img, 0, 0);
    dl(c.toDataURL("image/png"), base + ".png"); };
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(xml);
}

function jumpToCorrelate(key){
  if (!key) return;
  const path = key.slice(0, key.lastIndexOf(":"));
  if (srcByPath.has(path)){ corrFile = path; corrCur = key; }
  selectTab("correlate");
  renderCorrelate();
}

function schedScheduleTable(r){
  const crit = r.pressure || {};
  const rows = schedOrder(r).map((su, i) => {
    const corr = su.src && (M.scheduler.src_index || {})[su.src];
    const cls = "su" + (su.marker ? " marker" : "") +
      (corr ? " hascorr" : "") + (schedSel === su.id ? " selrow" : "");
    const key = su.src ? ` data-key="${esc(su.src)}"` : "";
    return `<tr class="${cls}" data-su="${su.id}"${key}>` +
      `<td class="n">${i}</td><td class="n">SU${su.id}</td>` +
      `<td class="op" title="${esc(su.mi||'')}">${esc(su.opcode||'?')}</td>` +
      `<td>${su.latency??''}</td><td>${su.depth??''}</td>` +
      `<td class="crit">${su.height??''}</td>` +
      `<td title="model issue cycle${su.side==='bot'?' (bottom-up pick: counted from the region end)':''}">${su.cycle != null ? (su.side==='bot' ? '\u2212' : '') + su.cycle : ''}</td>` +
      `<td class="mi">${esc(su.rp_diff||'')}</td></tr>`;
  }).join("");
  const info = (txt) => `<span class="info" tabindex="0">i<span class="tip">${esc(txt)}</span></span>`;
  const T_LAT = "lat \u2014 write latency of this instruction in the subtarget scheduling model (SISchedule.td, GFX12SpeedModel): cycles after issue until a consumer may read the result. v_wmma = 5 (falls back to Write32Bit, same as v_add), ds_load = 20, global_load = 320, SALU = 2. This is the number the list scheduler uses to decide whether a dependent instruction 'would stall'.";
  const T_D   = "d (Depth) \u2014 longest latency-weighted path from the TOP of the region to this node through its predecessors. The top-down zone uses it as a tie-break (TOP-DEPTH; TOP-PATH when latency-limited). A node is on the critical path iff d + h == the region's critical path (shown in the region info); d alone is not a criticality measure.";
  const T_H   = "h (Height) \u2014 longest latency-weighted path from this node to the BOTTOM of the region through its successors. The bottom-up zone (where most GCN pre-RA picks come from) uses it as a tie-break (BOT-HEIGHT; BOT-PATH when latency-limited). Critical path = max(d + h). Note: MachineScheduler is a bidirectional cycle-driven list scheduler, not an ASAP/ALAP scheduler -- d/h only feed two of its tie-break rules.";
  const T_CYC = "cyc \u2014 model issue cycle of this node from the decision log ('Ready @Nc'): the zone clock when the scheduler placed it, counted from the region top for top-down picks and from the region END for bottom-up picks (shown negative). Model cycles only: no occupancy, no s_waitcnt, WMMA at latency 5.";
  const T_RP  = "rp\u0394 (Pressure Diff) \u2014 register-pressure delta applied when this node is scheduled, per pressure set: 'VGPR_32 -2' = it is the last use of a 2-VGPR value (frees 2), 'VGPR_32 4' = it defines a new 4-VGPR live value (a WMMA accumulator or an A fragment), 'SReg_32 -1' for scalar regs. Empty = neutral. Summed against VGPRCriticalLimit / Excess to trigger the REG-CRIT / REG-EXCESS tie-breaks.";
  return `<table class="sched"><thead><tr><th class="n">#</th><th class="n">node</th>` +
    `<th class="op">opcode</th><th>lat ${info(T_LAT)}</th>` +
    `<th>d ${info(T_D)}</th>` +
    `<th>h ${info(T_H)}</th>` +
    `<th>cyc ${info(T_CYC)}</th>` +
    `<th class="op">rp&#916; ${info(T_RP)}</th></tr></thead>` +
    `<tbody>${rows}</tbody></table>`;
}

function schedEdgesView(r){
  const byId = new Map(r.sus.map(su => [su.id, su]));
  const bySrc = new Map();
  for (const e of r.edges){ if (!bySrc.has(e.src)) bySrc.set(e.src, []); bySrc.get(e.src).push(e); }
  const rows = schedOrder(r).map(su => {
    const outs = (bySrc.get(su.id) || []).map(e => {
      const d = byId.get(e.dst);
      return `<span class="a">SU${e.dst}</span><span class="l">[${kindName(e.kind)}/${e.latency}` +
        `${e.artificial ? ",art" : ""}]</span>`;
    }).join(" ");
    return `<div>SU${su.id} <span class="l">${esc(su.opcode||'')}</span> \u2192 ` +
      (outs || '<span class="l">(leaf)</span>') + `</div>`;
  }).join("");
  return `<div class="sched-dot">${rows}</div>`;
}

function schedDecisionsView(r){
  if (!r.decisions || !r.decisions.length)
    return '<div class="empty">no decision log captured for this region</div>';
  const html = r.decisions.map((d, i) => {
    const rq = Object.entries(d.ready || {})
      .filter(([, v]) => v && v.length)
      .map(([q, v]) => `${q}:{${v.map(x => "SU" + x).join(",")}}`).join("  ");
    const cands = (d.cands || []).map(c =>
      `<span class="cand">SU${c.su}<span class="why"> ${esc(c.reason)}</span></span>`).join(", ");
    const pick = d.scheduled != null
      ? `<span class="pick">\u2192 scheduled SU${d.scheduled}` +
        `${d.pick && d.pick.reason ? " (" + esc(d.pick.reason) + ")" : ""}</span>` : "";
    return `<div class="dec"><span class="step">step ${i}</span> ` +
      `<span class="rq">${esc(rq)}</span><br>${cands} ${pick}</div>`;
  }).join("");
  const capped = r.n_decisions > r.decisions.length
    ? `<div class="hint">showing first ${r.decisions.length} of ${r.n_decisions} steps</div>` : "";
  return capped + html;
}

function schedInfo(k, r){
  const p = r.pressure || {};
  const parts = [`<b>bb.${r.bb}</b>`,
    r.mca_region ? `region <b>${esc(r.mca_region)}</b>` : "",
    `${r.sus.length} nodes`,
    r.region_instrs != null ? `${r.region_instrs} instrs` : "",
    r.critpath != null ? `<span class="muted">model critical path</span> ${r.critpath}c` : "",
    r.trimmed ? `<span class="muted" title="the LLVM-MCA marker is an ordering barrier but not a region boundary; the SUs of this region that were scheduled outside the BEGIN/END bracket (prologue / epilogue code) are hidden">${r.trimmed} SUs outside the markers hidden</span>` : "",
    p.max ? `<span class="muted">peak</span> ${esc(p.max)}` : ""];
  return `<div class="sched-info">` + parts.filter(Boolean).join(" &middot; ") + `</div>`;
}

function schedBanner(s){
  const v = s.verification || {};
  let ratio = "", cls = "";
  if (v.available){
    const pct = Math.round(v.ratio * 100);
    cls = v.ratio >= 0.9 ? "good" : v.ratio >= 0.6 ? "mid" : "bad";
    ratio = `<span class="kv"><span class="k">debug-vs-shipped asm match</span> ` +
      `<span class="sched-ratio ${cls}" title="${esc(v.note||'')}">${pct}%</span></span>`;
  } else if (v.reason){
    ratio = `<span class="kv muted">verification: ${esc(v.reason)}</span>`;
  }
  let tc = "";
  const t = s.toolchain;
  if (t && t.llc){
    const c = t.compiler || {}, l = t.llc || {};
    const cls = t.hash_match ? "good" : t.major_match ? "mid" : "bad";
    const verdict = t.hash_match ? "same LLVM commit" : t.major_match ? "same LLVM major, different build/commit"
                  : "LLVM VERSION MISMATCH \u2014 schedule is NOT the shipped compiler's";
    tc = `<span class="kv"><span class="k">toolchain</span> <span class="sched-ratio ${cls}" ` +
      `title="compiler: ${esc(c.raw||'?')}\nllc: ${esc(l.raw||'?')}">` +
      `hipcc LLVM ${esc(c.version||'?')} vs llc LLVM ${esc(l.version||'?')} \u2014 ${verdict}</span></span>`;
  }
  return `<div class="sched-banner">` +
    `<span class="kv"><span class="k">arch</span> <span class="v">${esc(s.arch||'?')}</span></span>` +
    tc + ratio +
    `<span class="kv muted" title="${esc(s.llc||'')}">via assertions llc</span>` +
    `<span class="sched-actions">` +
    `<button id="schedTogEdges" class="${schedRight==='edges'?'':''}">` +
      `${schedRight==='edges'?'\u25cf':'\u25cb'} edges</button>` +
    `<button id="schedTogDec">${schedRight==='decisions'?'\u25cf':'\u25cb'} decisions</button>` +
    `<button id="schedTogGraph">${schedRight==='graph'?'\u25cf':'\u25cb'} graph</button>` +
    `<button id="schedDotBtn">copy .dot</button></span></div>`;
}

function renderScheduler(){
  const el = $("scheduler");
  const s = M.scheduler;
  if (!s){ el.innerHTML = '<div class="empty">the machine-scheduler pass was not run — ' +
    're-run with <code>--debug-machine-scheduler</code> (needs an assertions-enabled llc, ' +
    'see <code>CLAUDEBOLT_SCHED_LLC</code>)</div>'; return; }
  if (!s.available){ el.innerHTML = `<div class="empty">scheduler data unavailable — ${esc(s.reason||'')}</div>`; return; }
  const rg = schedRegion();
  if (!rg){ el.innerHTML = '<div class="empty">no scheduled regions</div>'; return; }
  const {k, r} = rg;

  // kernel + region pickers
  let pickers = "";
  if (s.kernels.length > 1){
    const opts = s.kernels.map((kk, i) => {
      const v = (M.variants || []).find(v => v.sym === kk.kernel);
      const label = v ? v.label : kk.kernel.slice(0, 60);
      return `<option value="${i}"${i===schedK?" selected":""} title="${esc(kk.kernel)}">${esc(label)}</option>`;
    });
    pickers += `<div class="variant-bar"><label>kernel</label>` +
      `<select id="schedKSel">${opts.join("")}</select></div>`;
  }
  if (k.regions.length > 1){
    const opts = k.regions.map((rr, i) =>
      `<option value="${i}"${i===schedR?" selected":""}>bb.${rr.bb} (${rr.sus.length} nodes)</option>`);
    pickers += `<div class="variant-bar"><label>region</label>` +
      `<select id="schedRSel">${opts.join("")}</select>` +
      `<span class="muted">basic blocks inside the marked mainloop</span></div>`;
  }

  const right = schedRight === "decisions" ? schedDecisionsView(r)
              : schedRight === "graph" ? schedGraphView(r) : schedEdgesView(r);
  const rightTitle = schedRight === "decisions"
    ? "Scheduler decisions (ready queue \u2192 candidates \u2192 pick)"
    : schedRight === "graph" ? "DAG dependency edges drawn over the final schedule"
    : "DAG dependency edges (successors)";
  el.innerHTML = schedBanner(s) + pickers + schedInfo(k, r) +
    `<div class="sched-cols" id="schedCols"${schedSplit ? ` style="--sched-left:${schedSplit}px"` : ""}>` +
    `<div class="sched-col"><h3>Final schedule (top \u2192 bottom = issue order)</h3>` +
      `<div class="body">${schedScheduleTable(r)}</div></div>` +
    `<div class="sched-split" id="schedSplit" title="drag to resize"></div>` +
    `<div class="sched-col"><h3>${rightTitle}</h3>` +
      `<div class="body">${right}</div></div></div>`;

  // bindings
  const ks = $("schedKSel");
  if (ks) ks.onchange = () => { schedK = +ks.value; schedR = 0; schedSel = null; renderScheduler(); };
  const rs = $("schedRSel");
  if (rs) rs.onchange = () => { schedR = +rs.value; schedSel = null; renderScheduler(); };
  $("schedTogEdges").onclick = () => { schedRight = "edges"; renderScheduler(); };
  $("schedTogDec").onclick = () => { schedRight = "decisions"; renderScheduler(); };
  $("schedTogGraph").onclick = () => { schedRight = "graph"; renderScheduler(); };
  $("schedDotBtn").onclick = copySchedDot;
  const gm = (id, m) => { const b = $(id); if (b) b.onclick = () => { schedGraphMode = m; renderScheduler(); }; };
  gm("schedGmSched", "sched"); gm("schedGmDag", "dag"); gm("schedGmTime", "time");
  el.querySelectorAll(".echip").forEach(c => { c.onclick = ev => {
    if (ev.target.closest(".info")) return;          // the (i) icon toggles its tooltip only
    schedEdgeHL = schedEdgeHL === c.dataset.k ? null : c.dataset.k; renderScheduler(); }; });
  if ($("schedSvgSave")) $("schedSvgSave").onclick = () => schedSaveSvg(false);
  if ($("schedPngSave")) $("schedPngSave").onclick = () => schedSaveSvg(true);
  el.querySelectorAll("g.nd").forEach(g => { g.onclick = () => { schedSel = +g.dataset.su; renderScheduler(); }; });
  // draggable splitter between the two panes
  const cols = $("schedCols"), split = $("schedSplit");
  if (cols && split){
    split.onmousedown = ev => {
      ev.preventDefault();
      const rect = cols.getBoundingClientRect();
      cols.classList.add("dragging"); split.classList.add("drag");
      const move = e => {
        const w = Math.min(rect.width - 240, Math.max(240, e.clientX - rect.left));
        schedSplit = Math.round(w);
        cols.style.setProperty("--sched-left", schedSplit + "px");
      };
      const up = () => { cols.classList.remove("dragging"); split.classList.remove("drag");
        window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up); };
      window.addEventListener("mousemove", move); window.addEventListener("mouseup", up);
    };
    split.ondblclick = () => { schedSplit = null; cols.style.removeProperty("--sched-left"); };
  }
  // (i) tooltips: position:fixed, placed next to the icon, clamped to the viewport
  el.querySelectorAll(".info").forEach(ic => {
    const tip = ic.querySelector(".tip");
    const show = () => {
      ic.classList.add("open");
      const r = ic.getBoundingClientRect();
      tip.style.top = (r.bottom + 6) + "px";
      let left = r.left - 40;
      left = Math.max(12, Math.min(left, window.innerWidth - tip.offsetWidth - 12));
      tip.style.left = left + "px";
    };
    const hide = () => ic.classList.remove("open");
    ic.onmouseenter = show; ic.onmouseleave = hide; ic.onfocus = show; ic.onblur = hide;
    ic.onclick = ev => { ev.stopPropagation(); ic.classList.contains("open") ? hide() : show(); };
  });
  el.querySelectorAll("tr.su").forEach(tr => {
    tr.onclick = () => {
      schedSel = +tr.dataset.su;
      if (tr.classList.contains("hascorr") && tr.dataset.key) jumpToCorrelate(tr.dataset.key);
      else renderScheduler();
    };
  });
}

function selectTab(name){
  document.querySelectorAll("#mainTabs .tab").forEach(t =>
    t.classList.toggle("on", t.dataset.p === name));
  document.querySelectorAll(".panel").forEach(p =>
    p.classList.toggle("on", p.id === name));
}

// ============================================================ pane search
// Ctrl+F (or ⌘F) inside any scrollable pane: highlights matches, prev/next
// navigation, and Escape to close.  Each pane tracks its own state.
const _psState = new WeakMap();
function paneSearch(container){
  if (!container) return;
  let s = _psState.get(container);
  // reuse the existing bar unless a re-render detached it (e.g. renderMca
  // rebuilds #mca.innerHTML on a variant/region change), in which case rebuild
  if (s && s.bar.isConnected) { s.bar.classList.add("open"); s.inp.focus(); s.inp.select(); return; }
  if (s) _psState.delete(container);
  const bar = document.createElement("div");
  bar.className = "pane-search open";
  bar.innerHTML = `<input placeholder="find…"><span class="count"></span>` +
    `<button class="prev">▲</button><button class="next">▼</button><button class="close">✕</button>`;
  // search a <pre> when the pane has one (Stages, Correlate); otherwise search
  // the whole panel so table views (the MCA tab) are covered too
  const pre = container.querySelector("pre");
  container.insertBefore(bar, pre || container.firstChild);
  const inp = bar.querySelector("input"), cnt = bar.querySelector(".count");
  s = {bar, inp, hits:[], cur:-1};
  _psState.set(container, s);
  function doSearch(){
    s.hits = []; s.cur = -1;
    const q = inp.value;
    if (!q){ cnt.textContent = ""; return; }
    const target = pre || container;
    if (!target){ cnt.textContent = ""; return; }
    // skip the search bar's own text (its buttons / counter) when walking the
    // whole panel, so those never show up as matches
    const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT, {
      acceptNode: n => bar.contains(n) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
    });
    const ql = q.toLowerCase();
    const ranges = [];
    while (walker.nextNode()){
      const nd = walker.currentNode, txt = nd.textContent.toLowerCase();
      let idx = 0;
      while ((idx = txt.indexOf(ql, idx)) !== -1){
        const r = document.createRange();
        r.setStart(nd, idx); r.setEnd(nd, idx + q.length);
        ranges.push(r); idx += q.length;
      }
    }
    if (!ranges.length){ cnt.textContent = "0 / 0"; return; }
    s.hits = ranges; s.cur = 0;
    // paint every match via the CSS Custom Highlight API where supported;
    // scrollToHit outlines the current one regardless, so older browsers still
    // navigate matches, just without the persistent tint
    if (window.CSS && CSS.highlights)
      CSS.highlights.set("pane-find", new Highlight(...ranges));
    cnt.textContent = `1 / ${ranges.length}`;
    scrollToHit(s);
  }
  function scrollToHit(s){
    if (s.cur < 0 || s.cur >= s.hits.length) return;
    const r = s.hits[s.cur];
    const el = r.startContainer.parentElement;
    if (el) el.scrollIntoView({block:"center", behavior:"smooth"});
    cnt.textContent = `${s.cur+1} / ${s.hits.length}`;
    // highlight current match with a temporary outline
    document.querySelectorAll(".search-cur-mark").forEach(e => e.remove());
    const rect = r.getBoundingClientRect();
    if (rect.width){
      const mark = document.createElement("span");
      mark.className = "search-cur-mark";
      mark.style.cssText = `position:fixed;left:${rect.left}px;top:${rect.top}px;` +
        `width:${rect.width}px;height:${rect.height}px;outline:2px solid var(--yellow);` +
        `background:rgba(249,226,175,.3);pointer-events:none;z-index:999;border-radius:2px`;
      document.body.appendChild(mark);
      setTimeout(() => mark.remove(), 1200);
    }
  }
  inp.oninput = doSearch;
  inp.onkeydown = e => {
    if (e.key === "Enter"){ e.shiftKey ? nav(-1) : nav(1); e.preventDefault(); }
    if (e.key === "Escape"){ bar.classList.remove("open"); e.stopPropagation(); }
  };
  function nav(dir){ if (!s.hits.length) return; s.cur = (s.cur + dir + s.hits.length) % s.hits.length; scrollToHit(s); }
  bar.querySelector(".prev").onclick = () => nav(-1);
  bar.querySelector(".next").onclick = () => nav(1);
  bar.querySelector(".close").onclick = () => bar.classList.remove("open");
  inp.focus();
}

// Ctrl+F / ⌘F opens pane search in the focused or active panel
document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key === "f"){
    // find the scrollable pane under the mouse or the active panel
    const active = document.querySelector(".panel.on");
    if (!active) return;
    e.preventDefault();
    // prefer a tripane if Correlate is active
    const tri = active.querySelector(".tripane:hover") || active.querySelector(".tripane");
    const target = tri || active.querySelector(".pane:hover") || active.querySelector(".pane") || active;
    paneSearch(target);
  }
});

// ============================================================ resize handles
// Drag-to-resize: sidebar ↔ main, and between the three correlate panes.
function initSidebarResize(){
  const sidebar = document.querySelector(".sidebar");
  const handle = document.createElement("div");
  handle.className = "resize-h";
  handle.title = "drag to resize sidebar";
  sidebar.parentElement.insertBefore(handle, sidebar.nextSibling);
  let startX, startW;
  handle.onmousedown = e => {
    e.preventDefault(); startX = e.clientX; startW = sidebar.offsetWidth;
    handle.classList.add("active");
    const move = ev => { sidebar.style.width = Math.max(180, startW + ev.clientX - startX) + "px";
                         sidebar.style.minWidth = sidebar.style.width; };
    const up = () => { document.removeEventListener("mousemove", move);
                       document.removeEventListener("mouseup", up); handle.classList.remove("active"); };
    document.addEventListener("mousemove", move);
    document.addEventListener("mouseup", up);
  };
}
initSidebarResize();

function initTriResize(){
  // (Re)build the correlate layout: hide the panes flagged in corrHidden, and
  // put a drag handle between each pair of consecutive *visible* panes.  Column
  // fractions live in corrFracs so both survive a renderCorrelate() repaint.
  const tri = document.querySelector(".tri");
  if (!tri) return;
  const panes = Array.from(tri.querySelectorAll(".tripane"));
  if (!panes.length) return;
  tri.querySelectorAll(".resize-h").forEach(h => h.remove());

  panes.forEach((p, i) => { p.style.display = corrHidden[i] ? "none" : ""; });
  const vis = panes.map((_, i) => i).filter(i => !corrHidden[i]);

  // in-flow children are the visible panes plus the handles between them, so
  // the column template lists one fr per visible pane, 5px handles interleaved
  const applyCols = () =>
    tri.style.gridTemplateColumns = vis.map(i => corrFracs[i] + "fr").join(" 5px ");

  for (let k = 0; k < vis.length - 1; k++){
    const a = vis[k], b = vis[k + 1];
    const handle = document.createElement("div");
    handle.className = "resize-h";
    handle.style.height = "100%";
    handle.title = "drag to resize";
    panes[a].after(handle);  // hidden panes between a and b are display:none
    handle.onmousedown = e => {
      e.preventDefault();
      handle.classList.add("active");
      const totalW = tri.clientWidth - 5 * (vis.length - 1);
      const startX = e.clientX;
      const sumFr = vis.reduce((s, i) => s + corrFracs[i], 0);
      const startA = corrFracs[a], startB = corrFracs[b];
      const move = ev => {
        const dFrac = (ev.clientX - startX) / totalW * sumFr;
        corrFracs[a] = Math.max(0.1, startA + dFrac);
        corrFracs[b] = Math.max(0.1, startB - dFrac);
        applyCols();
      };
      const up = () => { document.removeEventListener("mousemove", move);
                         document.removeEventListener("mouseup", up); handle.classList.remove("active"); };
      document.addEventListener("mousemove", move);
      document.addEventListener("mouseup", up);
    };
  }
  applyCols();
}

function init(){
  const count = ph => M.passes.filter(p => p.pipeline === ph).length;
  $("chips").innerHTML =
    M.levels.map(l =>
      `<button class="chip lv-${l} on" data-l="${l}">${esc(M.level_labels[l]||l)}</button>`).join("") +
    (M.phases.length > 1 ? `<span class="chipsep"></span>` + M.phases.map(ph =>
      `<button class="chip ph ${activePhases.has(ph)?'on':''}" data-ph="${ph}"` +
      ` title="pipeline phase">${esc(M.phase_labels[ph]||ph)} ${count(ph)}</button>`).join("") : "") +
    `<span class="chipsep"></span>` +
    `<button class="chip" id="hideBtn">hide unchanged</button>` +
    `<button class="chip on" id="splitBtn">split</button>` +
    (srcFiles.length ? `<button class="chip" id="srcBtn" ` +
      `title="interleave the source line each instruction came from">source</button>` : "");
  $("chips").querySelectorAll("[data-l]").forEach(c => c.onclick = () => {
    const l = c.dataset.l;
    if (activeLevels.has(l)) activeLevels.delete(l); else activeLevels.add(l);
    c.classList.toggle("on"); renderList();
  });
  $("chips").querySelectorAll("[data-ph]").forEach(c => c.onclick = () => {
    const ph = c.dataset.ph;
    if (activePhases.has(ph)) activePhases.delete(ph); else activePhases.add(ph);
    c.classList.toggle("on"); renderList();
    const vis = visiblePasses();
    if (vis.length && !vis.some(p => p.order === sel)){ sel = vis[0].order; renderList(); renderDiff(); }
  });
  $("hideBtn").onclick = e => { hideUnchanged = !hideUnchanged; e.target.classList.toggle("on"); renderList(); };
  if ($("srcBtn"))
    $("srcBtn").onclick = e => { showSrc = !showSrc; e.target.classList.toggle("on"); renderDiff(); };
  $("splitBtn").onclick = e => { split = !split; e.target.classList.toggle("on"); renderDiff(); };
  $("search").oninput = e => { query = e.target.value.toLowerCase(); renderList(); };
  document.querySelectorAll("#mainTabs .tab").forEach(t => t.onclick = () => selectTab(t.dataset.p));

  document.onkeydown = e => {
    if (e.target.tagName === "INPUT") return;
    const vis = visiblePasses();
    const at = vis.findIndex(p => p.order === sel);
    if (e.key === "j" || e.key === "ArrowDown"){ if (at < vis.length-1) sel = vis[at+1].order; }
    else if (e.key === "k" || e.key === "ArrowUp"){ if (at > 0) sel = vis[at-1].order; }
    else if (e.key === "H"){ hideUnchanged = !hideUnchanged; $("hideBtn").classList.toggle("on"); }
    else if (e.key === "s" || e.key === "d"){ split = !split; $("splitBtn").classList.toggle("on"); renderDiff(); return; }
    else if (e.key === "c"){ showSrc = !showSrc;
      if ($("srcBtn")) $("srcBtn").classList.toggle("on"); renderDiff(); return; }
    else if (e.key === "/"){ e.preventDefault(); $("search").focus(); return; }
    else return;
    e.preventDefault(); renderList(); renderDiff();
  };

  const vis0 = visiblePasses();
  if (vis0.length) sel = vis0[0].order;
  else if (M.passes.length) sel = M.passes[0].order;
  renderBanner(); renderList(); renderDiff(); renderStages(); renderSource();
  renderCorrelate(); initTriResize(); renderMca(); renderScheduler(); renderResources();
  renderText("passtable", M.passes_txt);
  renderText("log", M.compile_log);
  selectTab(M.passes.length ? "passes" : (M.stages.length ? "stages" : "resources"));
}
init();
"""


def render_html(model: dict[str, Any]) -> str:
    """Render the complete, self-contained viewer document."""
    title = f"Claudebolt · {model['backend']} · {model['kernel']}"
    tabs = [
        ("passes", f"Passes ({len(model['passes'])})"),
        ("stages", "Stages"),
        ("source", "Source"),
        ("correlate", "Correlate"),
        ("mca", "MCA"),
        ("scheduler", "Scheduler"),
        ("resources", "Resources"),
        ("passtable", "Pass table"),
        ("log", "Compile log"),
    ]
    tab_html = "".join(f'<div class="tab" data-p="{k}">{html.escape(v)}</div>' for k, v in tabs)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>{_CSS}</style>
</head><body>
<div class="app">
  <div class="sidebar">
    <div class="sidebar-header">
      <h1>Claudebolt</h1>
      <div class="sub">{html.escape(model['backend'])} &middot;
        {html.escape(model['kernel'])} &middot;
        <span id="passCount"></span></div>
    </div>
    <div class="filter-bar" id="chips"></div>
    <div class="search-wrap"><input id="search" placeholder="filter passes  (/)"></div>
    <div class="pass-list" id="passList"></div>
    <div class="hint">j/k move &middot; s split &middot; c source &middot; H hide unchanged</div>
  </div>
  <div class="main">
    <div class="tabs" id="mainTabs">{tab_html}</div>
    <div class="banner" id="banner"></div>
    <div id="warnings"></div>
    <div class="panel" id="passes">
      <div class="banner"><div class="kv"><span class="v" id="passTitle"></span></div>
        <div class="kv"><span class="k" id="passMeta"></span></div></div>
      <div id="srcNote"></div>
      <div class="diff" id="diff"></div>
    </div>
    <div class="panel" id="stages"></div>
    <div class="panel" id="source"></div>
    <div class="panel" id="correlate"></div>
    <div class="panel" id="mca"></div>
    <div class="panel" id="scheduler"></div>
    <div class="panel" id="resources"></div>
    <div class="panel" id="passtable"></div>
    <div class="panel" id="log"></div>
  </div>
</div>
<script>window.__CB__ = {_json_for_script(model)};</script>
<script>{_JS}</script>
</body></html>
"""


def generate(
    run_dir: Path | str,
    output: Path | str | None = None,
    embed_budget: int = DEFAULT_EMBED_BUDGET,
) -> Path:
    """Write ``viewer.html`` into `run_dir` (or `output`) and return its path."""
    run_dir = Path(run_dir)
    out = Path(output) if output else run_dir / "viewer.html"
    out.write_text(render_html(build_model(run_dir, embed_budget=embed_budget)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the claudebolt HTML viewer")
    ap.add_argument("run_dir")
    ap.add_argument("--output", default=None)
    ap.add_argument(
        "--embed-mb",
        type=int,
        default=DEFAULT_EMBED_BUDGET // (1024 * 1024),
        help="inline pass bodies up to this size; larger runs load them on demand",
    )
    args = ap.parse_args(argv)
    try:
        out = generate(args.run_dir, args.output, embed_budget=args.embed_mb * 1024 * 1024)
    except ClaudeboltError as exc:
        print(f"error: {exc}")
        return 1
    print(f"wrote {out}")
    return 0


__all__ = ["build_model", "generate", "main", "read_pass_files", "read_stages", "render_html",
           "STAGE_LABELS", "STAGE_ORDER"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
