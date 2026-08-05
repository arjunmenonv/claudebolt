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

_PASS_FILE_RE = re.compile(r"^(?P<order>\d{3})_(?P<level>[a-z0-9]+)_(?P<name>.+)\.(?P<ext>\w+)$")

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
    body_start = 0
    for i, line in enumerate(lines):
        if line.startswith("// ====="):
            body_start = i + 1
            break
        if line.startswith("// ") and ": " in line:
            key, _, val = line[3:].partition(": ")
            meta[key.strip().lower()] = val.strip()
    else:
        body_start = 0
    return meta, "\n".join(lines[body_start:]).strip("\n")


def read_pass_files(run_dir: Path) -> list[dict[str, Any]]:
    """Load every ``NNN_<level>_<pass>.<ext>`` file, in order."""
    out: list[dict[str, Any]] = []
    for path in sorted(run_dir.iterdir()):
        m = _PASS_FILE_RE.match(path.name)
        if not m or not path.is_file():
            continue
        meta, body = _read_header(path.read_text(errors="replace"))
        out.append(
            {
                "filename": path.name,
                "order": int(meta.get("order", m.group("order"))),
                "level": meta.get("stage", m.group("level")),
                "pass_name": meta.get("pass", m.group("name")),
                "scope": meta.get("scope", ""),
                "changed": meta.get("changed", "yes").lower() != "no",
                "content": body,
            }
        )
    out.sort(key=lambda d: d["order"])
    return out


def read_stages(run_dir: Path) -> list[dict[str, str]]:
    """Load the ``stage_final.*`` artifacts present in `run_dir`."""
    found = {}
    for path in run_dir.glob("stage_final.*"):
        if path.is_file():
            found[path.suffix.lstrip(".")] = path.read_text(errors="replace")
    return [
        {"ext": ext, "label": STAGE_LABELS.get(ext, ext.upper()), "content": found[ext]}
        for ext in sort_stages(list(found))
    ]


def _json_for_script(obj: Any) -> str:
    """Serialise for embedding in a ``<script>`` block."""
    return (
        json.dumps(obj, ensure_ascii=False, default=str)
        .replace("</script>", r"<\/script>")
        .replace("</Script>", r"<\/Script>")
        .replace("<!--", r"<\u0021--")
    )


def build_model(run_dir: Path) -> dict[str, Any]:
    """Assemble everything the front-end needs from an artifact directory."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ClaudeboltError(f"artifact directory not found: {run_dir}")

    run_json = run_dir / "run.json"
    run: dict[str, Any] = json.loads(run_json.read_text()) if run_json.is_file() else {}

    passes = read_pass_files(run_dir)
    stages = read_stages(run_dir)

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

    return {
        "backend": run.get("backend", "unknown"),
        "kernel": run.get("kernel_name", run_dir.name),
        "run_name": run_dir.name,
        "timestamp": run.get("timestamp", ""),
        "levels": levels,
        "level_labels": {lv: LEVEL_LABELS.get(lv, lv.upper()) for lv in levels},
        "passes": passes,
        "stages": stages,
        "resources": resources,
        "mca": mca,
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
"""

_JS = r"""
const M = window.__CB__;
let sel = 0, hideUnchanged = false, split = true, query = "";
const activeLevels = new Set(M.levels);

const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

function visiblePasses(){
  return M.passes.filter(p =>
    activeLevels.has(p.level) &&
    (!hideUnchanged || p.changed) &&
    (!query || p.pass_name.toLowerCase().includes(query)));
}

function renderList(){
  const vis = visiblePasses();
  $("passList").innerHTML = vis.map(p => `
    <div class="pass ${p.changed?'':'unchanged'} ${p.order===sel?'sel':''}" data-o="${p.order}">
      <span class="num">${String(p.order).padStart(3,'0')}</span>
      <span class="nm" title="${esc(p.pass_name)}">${esc(p.pass_name)}</span>
      <span class="badge ${p.changed?'chg':''}">${p.level}</span>
    </div>`).join("") || '<div class="empty">no passes match</div>';
  $("passCount").textContent = `${vis.length} / ${M.passes.length} passes`;
  for (const el of $("passList").children)
    if (el.dataset) el.onclick = () => { sel = +el.dataset.o; renderList(); renderDiff(); };
  const cur = $("passList").querySelector(".sel");
  if (cur) cur.scrollIntoView({block:"nearest"});
}

// Classic LCS diff over lines.
function diffLines(a, b){
  const n = a.length, m = b.length, MAXC = 4000;
  if (n > MAXC || m > MAXC){
    return {left:a.map(l=>[l,'']), right:b.map(l=>[l,''])};
  }
  const dp = Array.from({length:n+1}, () => new Uint32Array(m+1));
  for (let i=n-1;i>=0;i--) for (let j=m-1;j>=0;j--)
    dp[i][j] = a[i]===b[j] ? dp[i+1][j+1]+1 : Math.max(dp[i+1][j], dp[i][j+1]);
  const left=[], right=[];
  let i=0,j=0;
  while(i<n && j<m){
    if(a[i]===b[j]){ left.push([a[i],'']); right.push([b[j],'']); i++; j++; }
    else if(dp[i+1][j] >= dp[i][j+1]){ left.push([a[i],'del']); right.push(['','']); i++; }
    else { left.push(['','']); right.push([b[j],'add']); j++; }
  }
  while(i<n){ left.push([a[i++],'del']); right.push(['','']); }
  while(j<m){ left.push(['','']); right.push([b[j++],'add']); }
  return {left,right};
}

function paneHTML(title, rows){
  let no = 0;
  const body = rows.map(([txt,cls]) => {
    const g = txt === '' && cls === '' ? '' : String(++no);
    return `<span class="ln ${cls}"><span class="g">${g}</span>${esc(txt)}</span>`;
  }).join("");
  return `<div class="pane"><h3>${esc(title)}</h3><pre>${body}</pre></div>`;
}

function renderDiff(){
  const idx = M.passes.findIndex(p => p.order === sel);
  if (idx < 0){ $("diff").innerHTML = '<div class="empty">no pass selected</div>'; return; }
  const cur = M.passes[idx], prev = idx > 0 ? M.passes[idx-1] : null;
  $("passTitle").textContent = `${String(cur.order).padStart(3,'0')} · ${cur.pass_name}`;
  $("passMeta").textContent =
    `${cur.level}${cur.scope ? ' · ' + cur.scope : ''} · ${cur.changed ? 'changed' : 'unchanged'}`;
  const a = (prev ? prev.content : "").split("\n");
  const b = cur.content.split("\n");
  if (!split){
    $("diff").className = "diff uni";
    $("diff").innerHTML = paneHTML(`After ${cur.pass_name}`, b.map(l=>[l,'']));
    return;
  }
  $("diff").className = "diff";
  const d = diffLines(a, b);
  $("diff").innerHTML =
    paneHTML(prev ? `Before (after ${prev.pass_name})` : "Before (initial)", d.left) +
    paneHTML(`After ${cur.pass_name}`, d.right);
}

function renderStages(){
  if (!M.stages.length){ $("stages").innerHTML = '<div class="empty">no stage artifacts</div>'; return; }
  let cur = 0;
  const draw = () => {
    $("stages").innerHTML =
      `<div class="tabs">${M.stages.map((s,i)=>
        `<div class="tab ${i===cur?'on':''}" data-i="${i}">${esc(s.label)}</div>`).join("")}</div>` +
      `<pre>${M.stages[cur].content.split("\n").map((l,n)=>
        `<span class="ln"><span class="g">${n+1}</span>${esc(l)}</span>`).join("")}</pre>`;
    $("stages").querySelectorAll(".tab").forEach(t =>
      t.onclick = () => { cur = +t.dataset.i; draw(); });
  };
  draw();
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
  const parts = [`<div class="kv"><span class="k">backend</span><span class="v">${esc(M.backend)}</span></div>`,
                 `<div class="kv"><span class="k">kernel</span><span class="v">${esc(M.kernel)}</span></div>`];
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
  $("warnings").innerHTML = (M.resources.warnings||[]).map(w=>
    `<div class="warnbar">${esc(w)}</div>`).join("");
}

function renderResources(){
  const ks = M.resources.kernels || [];
  if (!ks.length){ $("resources").innerHTML = '<div class="empty">no resource metadata</div>'; return; }
  const cols = ["name","vgpr","agpr","sgpr","lds_bytes","scratch_bytes","kernarg_bytes",
                "vgpr_spills","sgpr_spills","max_flat_workgroup_size"];
  const occ = ["warps_per_block","block_lim_regs","block_lim_sgpr","block_lim_lds",
               "block_lim_waves","blocks_per_wgp","warps_per_wgp","waves_per_simd"];
  $("resources").innerHTML =
    `<div class="section-title">Kernel resources</div><table class="res">
      <tr>${cols.map(c=>`<th class="${c==='name'?'l':''}">${c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr>${cols.map(c=>`<td class="${c==='name'?'l':''}">${esc(String(k[c]))}</td>`).join("")}</tr>`).join("")}
     </table>
     <div class="section-title">Static occupancy (per WGP)</div><table class="res">
      <tr><th class="l">kernel</th>${occ.map(c=>`<th>${c}</th>`).join("")}</tr>
      ${ks.map(k=>`<tr><td class="l">${esc(k.name)}</td>${occ.map(c=>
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
  $("chips").innerHTML = M.levels.map(l =>
    `<button class="chip lv-${l} on" data-l="${l}">${esc(M.level_labels[l]||l)}</button>`).join("") +
    `<button class="chip" id="hideBtn">hide unchanged</button>` +
    `<button class="chip on" id="splitBtn">split</button>`;
  $("chips").querySelectorAll("[data-l]").forEach(c => c.onclick = () => {
    const l = c.dataset.l;
    if (activeLevels.has(l)) activeLevels.delete(l); else activeLevels.add(l);
    c.classList.toggle("on"); renderList();
  });
  $("hideBtn").onclick = e => { hideUnchanged = !hideUnchanged; e.target.classList.toggle("on"); renderList(); };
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
    else if (e.key === "/"){ e.preventDefault(); $("search").focus(); return; }
    else return;
    e.preventDefault(); renderList(); renderDiff();
  };

  if (M.passes.length) sel = M.passes[0].order;
  renderBanner(); renderList(); renderDiff(); renderStages(); renderMca(); renderResources();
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
    <div class="hint">j/k move &middot; s split &middot; H hide unchanged</div>
  </div>
  <div class="main">
    <div class="tabs" id="mainTabs">{tab_html}</div>
    <div class="banner" id="banner"></div>
    <div id="warnings"></div>
    <div class="panel" id="passes">
      <div class="banner"><div class="kv"><span class="v" id="passTitle"></span></div>
        <div class="kv"><span class="k" id="passMeta"></span></div></div>
      <div class="diff" id="diff"></div>
    </div>
    <div class="panel" id="stages"></div>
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


def generate(run_dir: Path | str, output: Path | str | None = None) -> Path:
    """Write ``viewer.html`` into `run_dir` (or `output`) and return its path."""
    run_dir = Path(run_dir)
    out = Path(output) if output else run_dir / "viewer.html"
    out.write_text(render_html(build_model(run_dir)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the claudebolt HTML viewer")
    ap.add_argument("run_dir")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    try:
        out = generate(args.run_dir, args.output)
    except ClaudeboltError as exc:
        print(f"error: {exc}")
        return 1
    print(f"wrote {out}")
    return 0


__all__ = ["build_model", "generate", "main", "read_pass_files", "read_stages", "render_html",
           "STAGE_LABELS", "STAGE_ORDER"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
