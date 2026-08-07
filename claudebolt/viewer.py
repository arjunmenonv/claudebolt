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
from .collect import STAGE_LABELS, STAGE_ORDER, sort_stages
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

    passes_txt = ""
    p = run_dir / "COMPILER_PASSES.txt"
    if p.is_file():
        passes_txt = p.read_text(errors="replace")

    log = ""
    p = run_dir / "compile_log.txt"
    if p.is_file():
        log = p.read_text(errors="replace")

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
        "resources": resources,
        "mca": mca,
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
/* a templated instantiation is 200+ chars; keep it on one line, full text on hover */
.kname{display:inline-block;max-width:62ch;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap;vertical-align:bottom;direction:rtl;text-align:left}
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

function renderStages(){
  if (!M.stages.length){ $("stages").innerHTML = '<div class="empty">no stage artifacts</div>'; return; }
  let cur = 0;
  const tabs = () => `<div class="tabs">${M.stages.map((s,i)=>
    `<div class="tab ${i===cur?'on':''}" data-i="${i}">${esc(s.label)}</div>`).join("")}</div>`;
  const bind = () => $("stages").querySelectorAll(".tab").forEach(t =>
    t.onclick = () => { cur = +t.dataset.i; draw(); });
  const draw = async () => {
    $("stages").innerHTML = tabs() + '<div class="empty">loading…</div>';
    bind();
    const want = cur;
    const s = M.stages[cur];
    const text = await stageBody(s);
    if (want !== cur) return;
    const all = text.split("\n");
    const shown = all.slice(0, MAX_RENDER_LINES);
    const note = all.length > shown.length
      ? `<div class="warnbar">showing the first ${MAX_RENDER_LINES.toLocaleString()} of ` +
        `${all.length.toLocaleString()} lines — ` +
        `<a href="${encodeURIComponent(s.file)}">open ${esc(s.file)}</a> for the rest</div>`
      : "";
    $("stages").innerHTML = tabs() + note + `<pre>${shown.map((l,n)=>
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
// Nsight Compute's source/SASS view with an extra column: pick a line of the
// kernel and see the LLVM IR and the GCN instructions it turned into.  The
// mapping is precomputed into correlation.json because the artifacts behind it
// are ~28 MB of IR and ~36 MB of assembly.
let corrCur = null, corrFile = null, corrData = null, corrPending = null;

function loadCorrelation(){
  if (corrData) return Promise.resolve(corrData);
  if (M.correlation){ corrData = M.correlation; return Promise.resolve(corrData); }
  if (!M.correlation_url) return Promise.resolve(null);
  if (!corrPending)
    corrPending = fetch(M.correlation_url).then(r => r.ok ? r.json() : null)
                                          .then(d => (corrData = d));
  return corrPending;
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

  const shell = body =>
    `${tabs}<div class="tri">` +
    `<div class="tripane"><h3>Source &mdash; ${esc(f.name)}</h3>` +
      `<pre id="corrSrc">${body.src}</pre></div>` +
    `<div class="tripane"><h3 id="corrLlHead">LLVM IR</h3>` +
      `<pre id="corrLl">${body.ll}</pre></div>` +
    `<div class="tripane"><h3 id="corrSHead">GCN assembly</h3>` +
      `<pre id="corrS">${body.s}</pre></div></div>`;

  const bindTabs = () => el.querySelectorAll(".tab").forEach(t =>
    t.onclick = () => { corrFile = t.dataset.p; corrCur = null; renderCorrelate(); });

  const lines = sourceLines(f.path);
  if (!lines || !corrData){
    el.innerHTML = shell({src:'loading…', ll:'', s:''});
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

  el.innerHTML = shell({src, ll: corrPaneHTML("ll"), s: corrPaneHTML("s")});
  bindTabs();
  el.querySelectorAll(".corrrow").forEach(r => r.onclick = () => {
    corrCur = corrCur === r.dataset.key ? null : r.dataset.key;
    renderCorrelate();
  });
  updateCorrHeads();
}

function corrPaneHTML(which){
  if (!corrCur) return '<span class="ln muted">select a source line</span>';
  const hit = (corrData.map || {})[corrCur];
  if (!hit || !hit[which].length)
    return `<span class="ln muted">nothing generated at this level</span>`;
  return hit[which].map(([n, text]) =>
    `<span class="ln"><span class="g">${n}</span>${esc(text)}</span>`).join("");
}

function updateCorrHeads(){
  const hit = corrCur ? (corrData.map || {})[corrCur] : null;
  const head = (id, label, kept, total) => {
    const e = $(id);
    if (!e) return;
    e.innerHTML = !hit ? esc(label)
      : `${esc(label)} <span class="muted">${total.toLocaleString()} line` +
        `${total===1?'':'s'}${kept < total ? ` (showing ${kept})` : ""}</span>`;
  };
  head("corrLlHead", "LLVM IR", hit ? hit.ll.length : 0, hit ? hit.ll_total : 0);
  head("corrSHead", "GCN assembly", hit ? hit.s.length : 0, hit ? hit.s_total : 0);
}

function renderMca(){
  const m = M.mca;
  const el = $("mca");
  if (!m){ el.innerHTML = '<div class="empty">llvm-mca was not run</div>'; return; }
  if (!m.available){
    el.innerHTML = `<div class="warnbar">MCA model unavailable — ${esc(m.reason||'')}</div>` +
      `<pre class="ln">${esc(m.detail||'')}</pre>`;
    return;
  }
  const s = m.summary || {};
  const rows = Object.entries(s).map(([k,v]) =>
    `<tr><td class="l">${esc(k)}</td><td>${esc(String(v))}</td></tr>`).join("");
  const press = (m.resources||[]).map(r =>
    `<tr><td class="l">${esc(r.name)}</td><td>${r.pressure===null?'-':r.pressure}</td></tr>`).join("");
  el.innerHTML =
    (m.warnings||[]).map(w=>`<div class="warnbar">${esc(w)}</div>`).join("") +
    `<div class="section-title">Summary</div><table class="res">${rows}</table>` +
    (press ? `<div class="section-title">Resource pressure per iteration</div>
              <table class="res"><tr><th class="l">Unit</th><th>Pressure</th></tr>${press}</table>` : "");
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
      `<div class="kv"><span class="k">LDS</span><span class="v">${k.lds_bytes.toLocaleString()} B</span></div>`,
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
  const occ = ["warps_per_block","block_lim_regs","block_lim_sgpr","block_lim_lds",
               "block_lim_waves","blocks_per_wgp","warps_per_wgp","waves_per_simd"];
  // the mangled symbol is 200+ characters and identical for the first 60 of
  // them across instantiations; show the demangled short form, keep the
  // symbol in the tooltip
  const label = k => `<td class="l kname" title="${esc(k.name)}">` +
                     `${esc(k.short || k.name)}</td>`;
  $("resources").innerHTML =
    `<div class="section-title">Kernel resources</div><table class="res">
      <tr><th class="l">kernel</th>${cols.map(c=>`<th>${c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr>${label(k)}${cols.map(c=>`<td>${esc(String(k[c]))}</td>`).join("")}</tr>`).join("")}
     </table>
     <div class="section-title">Static occupancy (per WGP)</div><table class="res">
      <tr><th class="l">kernel</th>${occ.map(c=>`<th>${c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr>${label(k)}${occ.map(c=>
         `<td>${esc(String((k.occupancy||{})[c] ?? '-'))}</td>`).join("")}</tr>`).join("")}
     </table>`;
}

function selectTab(name){
  document.querySelectorAll("#mainTabs .tab").forEach(t =>
    t.classList.toggle("on", t.dataset.p === name));
  document.querySelectorAll(".panel").forEach(p =>
    p.classList.toggle("on", p.id === name));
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
  renderCorrelate(); renderMca(); renderResources();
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
