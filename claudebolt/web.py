"""Static GitHub Pages site builder & portable ``.zip`` artifact exporter.

Pure Python stdlib — reuses ``viewer._CSS``, ``viewer._JS``, and
``viewer.render_app_body`` verbatim so the hosted site at
``arjunmenonv.github.io/claudebolt`` and local ``viewer.html`` always stay
in lockstep with zero external network dependencies.

Usage::

    python3 -m claudebolt.web export artifacts/cutile_gemm --zip cutile_gemm.zip
    python3 -m claudebolt.web build --out docs/ \\
        --run artifacts/cutile_gemm=cutile-gemm \\
        --run artifacts/cute_blackwell_gemm=cute-blackwell-gemm \\
        --run artifacts/triton_tileir_matmul=triton-tileir-matmul
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from . import viewer
from .backends.base import ClaudeboltError
from .collect import STAGE_LABELS, sort_stages
from .pipeline import HARDWARE_PHASES, PHASE_LABELS, PHASES, classify

_PASS_FILE_RE = re.compile(r"^(?P<order>\d{3,})_(?P<level>[a-z0-9_]+)_(?P<name>.+)\.(?P<ext>\w+)$")

#: Top-level JSON/text artifacts copied into curated web runs and exported zips.
_STATIC_FILES = (
    "run.json",
    "sources.json",
    "sass.json",
    "resources.json",
    "remarks.json",
    "correlation.json",
    "mca.json",
    "scheduler.json",
    "COMPILER_PASSES.txt",
    "compile_log.txt",
)

_RAW_EXCLUDE_SUFFIXES = (".cubin", ".hsaco", ".o", ".out", ".so")


def collect_portable_files(run_dir: Path, include_raw: bool = False) -> list[tuple[Path, str]]:
    """Return ``(src_path, rel_arcname)`` pairs for a portable artifact bundle.

    By default excludes ``raw_pass_dump.txt``, binary objects (``*.cubin`` /
    ``*.hsaco``), and ``viewer.html`` to keep archives small for browsers and
    GitHub Pages.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ClaudeboltError(f"artifact directory not found: {run_dir}")

    out: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _add(p: Path, rel: str) -> None:
        if p.is_file() and rel not in seen:
            seen.add(rel)
            out.append((p, rel))

    for name in _STATIC_FILES:
        _add(run_dir / name, name)

    for p in sorted(run_dir.iterdir()):
        if not p.is_file():
            continue
        if _PASS_FILE_RE.match(p.name) or p.name.startswith("stage_final."):
            if p.suffix.lower() not in _RAW_EXCLUDE_SUFFIXES:
                _add(p, p.name)
        elif include_raw and p.name == "raw_pass_dump.txt":
            _add(p, p.name)

    src_dir = run_dir / "sources"
    if src_dir.is_dir():
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                _add(p, p.relative_to(run_dir).as_posix())

    return out


def export_zip(
    run_dir: Path | str,
    zip_path: Path | str,
    include_raw: bool = False,
) -> Path:
    """Package `run_dir` into a portable deflated ``.zip`` for client-side viewing."""
    run_dir = Path(run_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = collect_portable_files(run_dir, include_raw=include_raw)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, rel in files:
            zf.write(src, arcname=rel)
    return zip_path


_WEB_CSS = """
.webbar{display:flex;align-items:center;gap:10px;padding:6px 14px;background:#11111b;
border-bottom:1px solid var(--border);font-size:11.5px;flex-wrap:wrap;z-index:30}
.webbar .brand{color:var(--blue);font-weight:bold;letter-spacing:.3px}
.webbar select{background:var(--bg);color:var(--fg);border:1px solid var(--border);
border-radius:4px;padding:3px 8px;font:inherit;font-size:11px;max-width:42ch}
.webbar button,.webbar label.btn{background:var(--surf);color:var(--fg);
border:1px solid var(--border);border-radius:4px;padding:3px 10px;cursor:pointer;
font:inherit;font-size:11px;display:inline-flex;align-items:center;gap:5px}
.webbar button:hover,.webbar label.btn:hover{border-color:var(--blue);background:var(--hover)}
.webbar .status{color:var(--muted);font-size:11px;margin-left:auto}
.webbar input[type=file]{display:none}
.embed .webbar{display:none}
.app{height:calc(100vh - 38px)}
.embed .app{height:100vh}
.drop-overlay{display:none;position:fixed;inset:0;z-index:999;background:rgba(24,24,37,.88);
border:3px dashed var(--blue);align-items:center;justify-content:center;
flex-direction:column;gap:10px;font-size:16px;color:var(--fg)}
.drop-overlay.on{display:flex}
.drop-overlay .sub{font-size:12px;color:var(--muted)}
"""

# Pure browser-native ZIP reader (STORED + DEFLATE via DecompressionStream) +
# ArtifactStore model loader. Zero external deps, zero network calls outside
# same-origin relative ./runs/ paths.
_WEB_JS = r"""
const _WEB_CONST = window.__CB_WEB__;
const _PASS_RE = /^(\d{3,})_([a-z0-9_]+)_(.+)\.(\w+)$/;
const _HEADER_LINES = 10;
const _dec = new TextDecoder("utf-8", {fatal: false});

let _curSlug = "";
let _manifest = [];

function _normZipName(name){
  return String(name || "").replace(/\\/g, "/").replace(/^\.\//, "");
}

function _isJunkZipEntry(name){
  if (!name || name.endsWith("/")) return true;
  if (name.startsWith("__MACOSX/")) return true;
  const base = name.slice(name.lastIndexOf("/") + 1);
  if (base === ".DS_Store" || base.startsWith("._")) return true;
  return false;
}

function _stripCommonPrefix(names){
  const files = names.filter(n => !_isJunkZipEntry(n));
  if (!files.length) return "";
  const firstSlash = files[0].indexOf("/");
  if (firstSlash < 0) return "";
  const cand = files[0].slice(0, firstSlash + 1);
  if (files.every(n => n.startsWith(cand)) && !files.includes("run.json"))
    return cand;
  return "";
}

async function _inflateRaw(u8){
  if (typeof DecompressionStream === "undefined")
    throw new Error("Browser lacks DecompressionStream('deflate-raw'); use a modern Chrome/Firefox/Safari.");
  const ds = new DecompressionStream("deflate-raw");
  const writer = ds.writable.getWriter();
  const writePromise = writer.write(u8).then(() => writer.close());
  const bufPromise = new Response(ds.readable).arrayBuffer();
  const [, buf] = await Promise.all([writePromise, bufPromise]);
  return new Uint8Array(buf);
}

// Parse a ZIP ArrayBuffer via its Central Directory (supports STORED=0 & DEFLATE=8).
async function openZipStore(arrayBuffer){
  const u8 = new Uint8Array(arrayBuffer);
  const dv = new DataView(arrayBuffer);
  // Find End of Central Directory (signature 0x06054b50) within last 64KB + 22 bytes
  let eocd = -1;
  const minOff = Math.max(0, u8.length - 65557);
  for (let i = u8.length - 22; i >= minOff; i--){
    if (dv.getUint32(i, true) === 0x06054b50){
      const commentLen = dv.getUint16(i + 20, true);
      if (i + 22 + commentLen === u8.length){ eocd = i; break; }
    }
  }
  if (eocd < 0) throw new Error("Not a valid .zip archive (missing EOCD record)");
  const cdCount = dv.getUint16(eocd + 10, true);
  let cdOff = dv.getUint32(eocd + 16, true);
  if (cdCount === 0xFFFF || cdOff === 0xFFFFFFFF)
    throw new Error("ZIP64 archives are not supported by the browser loader");
  const rawEntries = [];
  for (let i = 0; i < cdCount; i++){
    if (cdOff + 46 > u8.length) throw new Error("Corrupt ZIP central directory (truncated)");
    if (dv.getUint32(cdOff, true) !== 0x02014b50)
      throw new Error("Corrupt ZIP central directory entry");
    const method = dv.getUint16(cdOff + 10, true);
    const compSize = dv.getUint32(cdOff + 20, true);
    const nameLen = dv.getUint16(cdOff + 28, true);
    const extraLen = dv.getUint16(cdOff + 30, true);
    const commentLen = dv.getUint16(cdOff + 32, true);
    const localOff = dv.getUint32(cdOff + 42, true);
    if (cdOff + 46 + nameLen > u8.length) throw new Error("Corrupt ZIP entry name");
    const name = _normZipName(_dec.decode(u8.subarray(cdOff + 46, cdOff + 46 + nameLen)));
    cdOff += 46 + nameLen + extraLen + commentLen;
    if (!_isJunkZipEntry(name)) rawEntries.push({name, method, compSize, localOff});
  }
  const prefix = _stripCommonPrefix(rawEntries.map(e => e.name));
  const entries = new Map();
  for (const e of rawEntries){
    const rel = prefix && e.name.startsWith(prefix) ? e.name.slice(prefix.length) : e.name;
    entries.set(rel, e);
  }
  const textCache = new Map();
  const readBytes = async rel => {
    const e = entries.get(_normZipName(rel));
    if (!e) throw new Error(`missing in zip: ${rel}`);
    const lfh = e.localOff;
    if (lfh + 30 > u8.length) throw new Error(`corrupt local header offset for ${rel}`);
    if (dv.getUint32(lfh, true) !== 0x04034b50)
      throw new Error(`corrupt local header for ${rel}`);
    const fnLen = dv.getUint16(lfh + 26, true);
    const exLen = dv.getUint16(lfh + 28, true);
    const start = lfh + 30 + fnLen + exLen;
    if (start + e.compSize > u8.length) throw new Error(`truncated entry data for ${rel}`);
    const raw = u8.subarray(start, start + e.compSize);
    if (e.method === 0) return raw;
    if (e.method === 8) return await _inflateRaw(raw);
    throw new Error(`unsupported zip compression method ${e.method} for ${rel}`);
  };
  const store = {
    files: [...entries.keys()].sort(),
    has(rel){ return entries.has(_normZipName(rel)); },
    async readText(rel){
      const k = _normZipName(rel);
      if (textCache.has(k)) return textCache.get(k);
      const txt = _dec.decode(await readBytes(k));
      textCache.set(k, txt);
      return txt;
    },
    async readJson(rel){ return JSON.parse(await this.readText(rel)); },
  };
  return store;
}

function _readPassHeader(text){
  const meta = {};
  const lines = text.split("\n");
  let bodyStart = 0;
  for (let i = 0; i < lines.length; i++){
    if (lines[i].startsWith("// =====")){ bodyStart = i + 1; break; }
    if (lines[i].startsWith("// ") && lines[i].includes(": ")){
      const idx = lines[i].indexOf(": ");
      meta[lines[i].slice(3, idx).trim().toLowerCase()] = lines[i].slice(idx + 2).trim();
    }
  }
  return {meta, body: lines.slice(bodyStart).join("\n").replace(/\n+$/, "")};
}

function _sortStageExts(exts){
  const order = _WEB_CONST.stage_order || [];
  return exts.slice().sort((a, b) => {
    const ia = order.indexOf(a), ib = order.indexOf(b);
    return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || a.localeCompare(b);
  });
}

async function buildModelFromStore(store, fileList, runName, passMeta){
  const has = name => fileList.includes(name);
  const tryJson = async (name, fallback) => {
    if (!has(name)) return fallback;
    try { return await store.readJson(name); } catch (_) { return fallback; }
  };
  const tryText = async name => {
    if (!has(name)) return "";
    try { return await store.readText(name); } catch (_) { return ""; }
  };

  const run = await tryJson("run.json", {});
  const passNames = fileList.filter(f => !f.includes("/") && _PASS_RE.test(f)).sort();
  const stageNames = fileList.filter(f => !f.includes("/") && f.startsWith("stage_final.")).sort();

  // Hosted HTTP runs embed pass_meta in index.json so initial load fetches 0
  // pass bodies; dropped .zip archives scan headers from memory.
  const lazy = true;
  const passes = [];
  if (Array.isArray(passMeta) && passMeta.length){
    for (const pm of passMeta) passes.push(Object.assign({}, pm));
  } else {
    for (const fname of passNames){
      const m = _PASS_RE.exec(fname);
      const full = await tryText(fname);
      const {meta} = _readPassHeader(full.split("\n").slice(0, _HEADER_LINES + 2).join("\n"));
      const level = meta.stage || m[2];
      const passName = meta.pass || m[3];
      passes.push({
        filename: fname,
        order: +(meta.order || m[1]),
        level,
        pass_name: passName,
        scope: meta.scope || "",
        changed: (meta.changed || "yes").toLowerCase() !== "no",
        pipeline: meta.pipeline || "target-ir",
      });
    }
  }
  passes.sort((a, b) => a.order - b.order);

  const stageExts = _sortStageExts(stageNames.map(f => f.slice("stage_final.".length)));
  const stageLabels = _WEB_CONST.stage_labels || {};
  const stages = stageExts.map(ext => ({
    ext,
    label: stageLabels[ext] || ext.toUpperCase(),
    file: `stage_final.${ext}`,
  }));

  const presentLevels = new Set(passes.map(p => p.level));
  let levels = run.ir_levels || [...presentLevels].sort();
  const filteredLevels = levels.filter(lv => presentLevels.has(lv));
  if (filteredLevels.length) levels = filteredLevels;

  const levelLabels = {};
  for (const lv of levels) levelLabels[lv] = (_WEB_CONST.level_labels || {})[lv] || lv.toUpperCase();

  const resources = await tryJson("resources.json", {});
  const mca = await tryJson("mca.json", null);
  const scheduler = await tryJson("scheduler.json", null);
  const sass = await tryJson("sass.json", null);
  const remarks = await tryJson("remarks.json", []);
  const correlation = await tryJson("correlation.json", null);
  const sources = await tryJson("sources.json", {files: [], asm_counts: {}});
  for (const f of (sources.files || [])){
    if (f.artifact) f.url = `sources/${f.artifact}`;
  }

  let variants = (resources.kernels || []).filter(k => k.name).map(k => ({
    sym: k.name,
    label: k.short || k.demangled || k.name,
    demangled: k.demangled || k.name,
  }));
  if (!variants.length && sass && sass.functions){
    const nonInt = sass.functions.filter(fn => fn.name && !fn.name.startsWith("$__internal"));
    for (const fn of (nonInt.length ? nonInt : sass.functions)){
      variants.push({sym: fn.name, label: fn.name, demangled: fn.name});
    }
  }

  const meta = run.meta || {};
  const phasesPresent = new Set(passes.map(p => p.pipeline));
  const phases = (_WEB_CONST.phases || []).filter(ph => phasesPresent.has(ph));

  return {
    backend: run.backend || "unknown",
    base_dir: meta.base_dir || "",
    kernel: run.kernel_name || runName || "kernel",
    run_name: runName || "web",
    timestamp: run.timestamp || "",
    levels,
    level_labels: levelLabels,
    phases: phases.length ? phases : [...phasesPresent],
    phase_labels: _WEB_CONST.phase_labels || {},
    default_phases: _WEB_CONST.default_phases || [],
    passes,
    contents: [],
    lazy,
    is_web: true,
    artifact_bytes: 0,
    stages,
    variants,
    resources,
    mca,
    scheduler,
    sass,
    sass_url: "",
    remarks: Array.isArray(remarks) ? remarks : [],
    sources,
    correlation,
    correlation_url: "",
    passes_txt: await tryText("COMPILER_PASSES.txt"),
    compile_log: await tryText("compile_log.txt"),
    flags: meta.flags || {},
    tool_versions: meta.tool_versions || {},
  };
}

function _setWebStatus(msg){
  const el = document.getElementById("webStatus");
  if (el) el.textContent = msg;
}

async function loadHostedRun(slug, updateUrl){
  if (!slug) return;
  _setWebStatus(`loading ${slug}…`);
  const base = new URL(`runs/${encodeURIComponent(slug)}/`, document.baseURI).href;
  const store = window.createHttpStore(base);
  const idx = await store.readJson("index.json");
  const model = await buildModelFromStore(store, idx.files || [], slug, idx.pass_meta || null);
  _curSlug = slug;
  const sel = document.getElementById("webRunSel");
  if (sel) sel.value = slug;
  if (updateUrl){
    const u = new URL(window.location.href);
    u.searchParams.set("run", slug);
    window.history.replaceState({}, "", u.href);
  }
  window.bootViewer(model, store);
  _setWebStatus(`loaded ${slug} (${model.passes.length} passes)`);
}

async function loadZipFile(file){
  if (!file) return;
  _setWebStatus(`unpacking ${file.name}…`);
  try {
    const buf = await file.arrayBuffer();
    const store = await openZipStore(buf);
    const model = await buildModelFromStore(store, store.files, file.name.replace(/\.zip$/i, ""));
    _curSlug = "";
    const sel = document.getElementById("webRunSel");
    if (sel) sel.value = "";
    window.bootViewer(model, store);
    _setWebStatus(`zip: ${file.name} (${model.passes.length} passes)`);
  } catch (e){
    _setWebStatus(`error: ${e.message || e}`);
    alert(`Could not open ${file.name}: ${e.message || e}`);
  }
}

async function initWeb(){
  const params = new URLSearchParams(window.location.search);
  if (params.get("embed") === "1") document.body.classList.add("embed");

  const picker = document.getElementById("webRunSel");
  if (picker){
    picker.onchange = () => { if (picker.value) loadHostedRun(picker.value, true); };
  }
  const fInput = document.getElementById("webZipInput");
  if (fInput){
    fInput.onchange = () => { if (fInput.files && fInput.files[0]) loadZipFile(fInput.files[0]); };
  }
  const embedBtn = document.getElementById("webEmbedBtn");
  if (embedBtn){
    embedBtn.onclick = () => {
      const activeTab = document.querySelector("#mainTabs .tab.on")?.dataset?.p || "passes";
      const base = `${window.location.origin}${window.location.pathname}`;
      const runPart = _curSlug ? `run=${encodeURIComponent(_curSlug)}&` : "";
      const snippet = `<iframe src="${base}?${runPart}tab=${encodeURIComponent(activeTab)}&embed=1" width="100%" height="760" style="border:1px solid #45475a;border-radius:8px" loading="lazy"></iframe>`;
      const done = () => { embedBtn.textContent = "Copied embed ✓"; setTimeout(() => embedBtn.textContent = "Copy embed", 1400); };
      if (navigator.clipboard && navigator.clipboard.writeText)
        navigator.clipboard.writeText(snippet).then(done, () => prompt("Embed snippet:", snippet));
      else prompt("Embed snippet:", snippet);
    };
  }

  // Full-window drag-and-drop overlay for .zip archives
  const overlay = document.getElementById("dropOverlay");
  let dragDepth = 0;
  window.addEventListener("dragenter", e => {
    if ([...(e.dataTransfer?.types||[])].includes("Files")){
      e.preventDefault(); dragDepth++; overlay && overlay.classList.add("on");
    }
  });
  window.addEventListener("dragover", e => { e.preventDefault(); });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth && overlay) overlay.classList.remove("on");
  });
  window.addEventListener("drop", e => {
    e.preventDefault(); dragDepth = 0; overlay && overlay.classList.remove("on");
    const file = e.dataTransfer?.files?.[0];
    if (file) loadZipFile(file);
  });

  // Load curated manifest
  try {
    const r = await fetch(new URL("runs/manifest.json", document.baseURI).href);
    if (r.ok){
      const m = await r.json();
      _manifest = m.runs || [];
      if (picker){
        const _esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
        picker.innerHTML = `<option value="">Select example run…</option>` +
          _manifest.map(item =>
            `<option value="${_esc(item.slug)}">${_esc(item.title || item.slug)} (${_esc(item.backend)}, ${_esc(item.arch || "gpu")})</option>`
          ).join("");
      }
    }
  } catch (_) {}

  const want = params.get("run");
  if (want){
    try { await loadHostedRun(want, false); return; } catch (e) { _setWebStatus(`failed to load ${want}: ${e.message}`); }
  }
  if (_manifest.length){
    try { await loadHostedRun(_manifest[0].slug, false); return; } catch (e) { _setWebStatus(`error: ${e.message}`); }
  }
  _setWebStatus("drop a claudebolt .zip archive to begin");
}
initWeb();
"""


def render_web_html(title: str = "Claudebolt · GPU Compiler Artifact Viewer") -> str:
    """Render ``docs/index.html`` reusing ``viewer.py``'s exact CSS/JS/DOM."""
    web_const = {
        "level_labels": viewer.LEVEL_LABELS,
        "stage_labels": STAGE_LABELS,
        "stage_order": list(sort_stages(list(STAGE_LABELS.keys()))),
        "phases": list(PHASES),
        "phase_labels": PHASE_LABELS,
        "default_phases": list(HARDWARE_PHASES),
    }
    body = viewer.render_app_body("web", "drop .zip or pick example")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>{viewer._CSS}
{_WEB_CSS}</style>
</head><body>
<div class="webbar" id="webbar">
  <span class="brand">Claudebolt Web</span>
  <select id="webRunSel" title="Curated example runs"><option value="">Loading examples…</option></select>
  <label class="btn" for="webZipInput">Open .zip</label>
  <input type="file" id="webZipInput" accept=".zip,application/zip">
  <button id="webEmbedBtn" title="Copy blog-post iframe embed snippet">Copy embed</button>
  <span class="status" id="webStatus">initializing…</span>
</div>
<div class="drop-overlay" id="dropOverlay">
  <div>Drop a Claudebolt <code>.zip</code> artifact bundle</div>
  <div class="sub">Decoded 100% client-side in your browser — nothing is uploaded</div>
</div>
{body}
<script>window.__CB__ = null; window.__CB_WEB__ = {viewer._json_for_script(web_const)};</script>
<script>{viewer._JS}</script>
<script>{_WEB_JS}</script>
</body></html>
"""


def _parse_run_spec(spec: str) -> tuple[Path, str]:
    if "=" not in spec:
        p = Path(spec)
        return p, re.sub(r"[^a-zA-Z0-9._-]+", "-", p.name).strip("-").lower()
    raw_dir, _, slug = spec.partition("=")
    slug = slug.strip()
    if not slug or not re.match(r"^[a-zA-Z0-9._-]+$", slug):
        raise ClaudeboltError(f"invalid run slug: {slug!r}")
    return Path(raw_dir.strip()), slug


def build_site(
    out_dir: Path | str,
    runs: list[tuple[Path | str, str]],
    *,
    include_raw: bool = False,
) -> Path:
    """Build a static GitHub Pages bundle at `out_dir` with curated example runs."""
    out_dir = Path(out_dir)
    runs_root = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_root.mkdir(parents=True, exist_ok=True)

    manifest_runs: list[dict[str, Any]] = []
    for run_dir_like, slug in runs:
        run_dir = Path(run_dir_like)
        dest = runs_root / slug
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        files = collect_portable_files(run_dir, include_raw=include_raw)
        rel_list: list[str] = []
        for src, rel in files:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            rel_list.append(rel)

        pass_meta = [
            {
                "filename": p["filename"],
                "order": p["order"],
                "level": p["level"],
                "pass_name": p["pass_name"],
                "scope": p["scope"],
                "changed": p["changed"],
                "pipeline": p["pipeline"],
            }
            for p in viewer.read_pass_files(dest, with_content=False)
        ]
        (dest / "index.json").write_text(
            json.dumps({"slug": slug, "files": sorted(rel_list), "pass_meta": pass_meta}, indent=2)
            + "\n"
        )

        run_json = run_dir / "run.json"
        rm: dict[str, Any] = json.loads(run_json.read_text()) if run_json.is_file() else {}
        res_json = run_dir / "resources.json"
        res: dict[str, Any] = json.loads(res_json.read_text()) if res_json.is_file() else {}
        meta = rm.get("meta") or {}
        manifest_runs.append({
            "slug": slug,
            "title": slug,
            "backend": rm.get("backend", "unknown"),
            "kernel": rm.get("kernel_name", slug),
            "arch": res.get("arch") or meta.get("arch") or "",
            "n_passes": rm.get("n_passes", 0),
            "stages": rm.get("stages", []),
        })

    (runs_root / "manifest.json").write_text(json.dumps({"runs": manifest_runs}, indent=2) + "\n")
    (out_dir / "index.html").write_text(render_web_html())
    (out_dir / ".nojekyll").write_text("")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build static GitHub Pages viewer or export .zip bundles")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Package a run directory into a portable .zip")
    p_exp.add_argument("run_dir")
    p_exp.add_argument("--zip", dest="zip_path", required=True)
    p_exp.add_argument("--include-raw", action="store_true")

    p_bld = sub.add_parser("build", help="Generate static docs/ site with curated runs")
    p_bld.add_argument("--out", required=True)
    p_bld.add_argument("--run", action="append", default=[], help="path/to/run[=slug]")
    p_bld.add_argument("--include-raw", action="store_true")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "export":
            out = export_zip(args.run_dir, args.zip_path, include_raw=args.include_raw)
            print(f"wrote {out} ({out.stat().st_size:,} bytes)")
        elif args.cmd == "build":
            specs = [_parse_run_spec(s) for s in args.run]
            out = build_site(args.out, specs, include_raw=args.include_raw)
            print(f"built static site in {out} ({len(specs)} curated run(s))")
    except ClaudeboltError as exc:
        print(f"error: {exc}")
        return 1
    return 0


__all__ = ["build_site", "collect_portable_files", "export_zip", "main", "render_web_html"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
