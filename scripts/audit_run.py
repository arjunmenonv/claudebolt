#!/usr/bin/env python3
"""Cross-tool consistency auditor for collected claudebolt run directories.

Pure Python stdlib — catches silent parser drift, wrong basic blocks, out-of-range
correlation indices, mismatched register/instruction counts, and external URLs
in viewer.html.

Usage:
    python3 scripts/audit_run.py artifacts/<run> [--strict] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Allow running straight from checkout without pip install
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from claudebolt import resources as resources_mod  # noqa: E402

_EXTERNAL_ATTR_RE = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.I)


def audit_run(run_dir: Path, strict: bool = False, web: bool = False) -> dict[str, Any]:
    """Run all consistency invariants over `run_dir` and return a structured report."""
    run_dir = Path(run_dir)
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str, warn: bool = False) -> None:
        status = "pass" if ok else ("warn" if warn and not strict else "fail")
        checks.append({"check": name, "status": status, "detail": detail})

    # 1. Core metadata files
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        record("run.json", False, "missing run.json")
        return {"run_dir": str(run_dir), "ok": False, "checks": checks}
    run_meta = json.loads(run_json.read_text())
    record("run.json", True, f"backend={run_meta.get('backend')} kernel={run_meta.get('kernel_name')}")

    # 2. Pass files match COMPILER_PASSES.txt
    passes_txt = run_dir / "COMPILER_PASSES.txt"
    pass_files = sorted(
        p for p in run_dir.iterdir()
        if p.is_file() and re.match(r"^\d{3,}_[a-z0-9_]+_.+\.\w+$", p.name)
    )
    if passes_txt.is_file():
        pt = passes_txt.read_text(errors="replace")
        m_total = re.search(r"Total passes:\s*(\d+)", pt)
        listed_saved = len(re.findall(r"\b\d{3,}_[a-z0-9_]+_\S+\.\w+\b", pt))
        missing = [
            fn for fn in re.findall(r"\b(\d{3,}_[a-z0-9_]+_\S+\.\w+)\b", pt)
            if not (run_dir / fn).is_file()
        ]
        ok = (len(missing) == 0) and (len(pass_files) >= listed_saved)
        record(
            "pass_table_parity",
            ok,
            f"total_listed={m_total.group(1) if m_total else '?'}, saved_in_table={listed_saved}, "
            f"files_on_disk={len(pass_files)}, missing={len(missing)}",
        )
    else:
        record("pass_table_parity", False, "missing COMPILER_PASSES.txt", warn=True)

    # 3. NVIDIA resources.json vs raw cuobjdump -res-usage
    res_path = run_dir / "resources.json"
    res = json.loads(res_path.read_text()) if res_path.is_file() else {}
    vendor = res.get("vendor", "amd")
    if vendor == "nvidia":
        raw_cuobj = res.get("res_usage_raw", "")
        if raw_cuobj:
            parsed = {k["name"]: k for k in resources_mod.parse_cuobjdump_res_usage(raw_cuobj)}
            mismatches = []
            for k in res.get("kernels", []):
                ref = parsed.get(k["name"])
                if not ref:
                    mismatches.append(f"{k['name']}: not in raw cuobjdump")
                    continue
                if k.get("regs") != ref["regs"]:
                    mismatches.append(f"{k['name']}: regs {k.get('regs')} != {ref['regs']}")
                if k.get("shared_bytes") != ref["shared_bytes"]:
                    mismatches.append(
                        f"{k['name']}: shared {k.get('shared_bytes')} != {ref['shared_bytes']}"
                    )
                if k.get("stack_bytes") != ref["stack_bytes"]:
                    mismatches.append(
                        f"{k['name']}: stack {k.get('stack_bytes')} != {ref['stack_bytes']}"
                    )
            record(
                "resources_vs_cuobjdump",
                not mismatches,
                "all kernels match cuobjdump verbatim" if not mismatches else "; ".join(mismatches),
            )
        else:
            record("resources_vs_cuobjdump", False, "res_usage_raw absent in resources.json", warn=True)

    # 4. sass.json vs nvdisasm --emit-json counts & BB coverage consistency
    sass_path = run_dir / "sass.json"
    if sass_path.is_file():
        sdata = json.loads(sass_path.read_text())
        if sdata.get("available"):
            jm = sdata.get("json_meta") or {}
            jcounts = jm.get("counts") or {}
            count_issues = []
            fns = sdata.get("functions") or []
            if not jcounts:
                count_issues.append("nvdisasm --emit-json counts missing/empty")
            else:
                # nvdisasm --emit-json groups $__internal_* sub-functions into the
                # enclosing entry function's instruction count.
                matched_keys = 0
                for jname, n_json_raw in jcounts.items():
                    n_json = int(n_json_raw)
                    # Sum the entry function + any following $__internal_* helpers
                    # belonging to the same section (until the next non-internal fn).
                    entry_idx = next(
                        (idx for idx, fn in enumerate(fns) if fn.get("name") == jname),
                        None,
                    )
                    if entry_idx is None:
                        continue
                    matched_keys += 1
                    n_entry = len(fns[entry_idx].get("instrs") or [])
                    n_group = n_entry
                    for k in range(entry_idx + 1, len(fns)):
                        if not (fns[k].get("name") or "").startswith("$__internal"):
                            break
                        n_group += len(fns[k].get("instrs") or [])
                    if n_group > n_json:
                        count_issues.append(f"{jname}: parsed {n_group} > emit-json {n_json}")
                    elif n_group < n_json:
                        # Only allow small alignment padding if emit-json exceeds section total
                        if n_json - n_group > 32:
                            count_issues.append(
                                f"{jname}: parsed {n_group} vs emit-json {n_json} (gap {n_json - n_group})"
                            )
                if matched_keys == 0:
                    count_issues.append("no sass.json function names matched nvdisasm --emit-json counts")
            record(
                "sass_vs_emit_json",
                not count_issues,
                (
                    f"{len(fns)} function(s) verified against nvdisasm --emit-json"
                    if not count_issues
                    else "; ".join(count_issues)
                ),
            )
            # Check region BB coverage invariants
            reg_issues = []
            for reg in sdata.get("regions") or []:
                for bb in reg.get("enclosing_bbs") or []:
                    cov = bb.get("coverage") or bb
                    tot = int(cov.get("total", 0))
                    att = int(cov.get("attributed", 0))
                    l0 = int(cov.get("line0", 0))
                    oth = int(cov.get("other", 0))
                    if att + l0 + oth != tot:
                        reg_issues.append(
                            f"{reg.get('name')}/{bb.get('id')}: {att}+{l0}+{oth} != {tot}"
                        )
            if sdata.get("regions"):
                record(
                    "region_bb_coverage",
                    not reg_issues,
                    f"{len(sdata['regions'])} region(s) have exact BB coverage sums"
                    if not reg_issues
                    else "; ".join(reg_issues),
                )
        else:
            record("sass_vs_emit_json", False, f"sass unavailable: {sdata.get('reason')}", warn=True)

    # 5. Correlation index bounds
    corr_path = run_dir / "correlation.json"
    if corr_path.is_file():
        corr = json.loads(corr_path.read_text())
        bounds_errors = []
        stage_lens = {
            p.suffix.lstrip("."): len(p.read_text(errors="replace").split("\n"))
            for p in run_dir.glob("stage_final.*")
            if p.is_file()
        }
        for ext, idx_key in [("ll", "ll_index"), ("s", "s_index"), ("ptx", "ptx_index"),
                             ("sass", "sass_index"), ("tileir", "tileir_index"), ("cute", "cute_index")]:
            idx_map = corr.get(idx_key)
            if not idx_map or ext not in stage_lens:
                continue
            max_ln = stage_lens[ext]
            bad = [int(k) for k in idx_map if int(k) < 1 or int(k) > max_ln]
            if bad:
                bounds_errors.append(f"{idx_key}: {len(bad)} out-of-range (max={max_ln})")
        # Check direct ptx_to_sass / sass_to_ptx bounds
        if "ptx_to_sass" in corr and "ptx" in stage_lens and "sass" in stage_lens:
            for pl, sls in corr["ptx_to_sass"].items():
                if not (1 <= int(pl) <= stage_lens["ptx"]):
                    bounds_errors.append(f"ptx_to_sass bad ptx line {pl}")
                    break
                if any(not (1 <= int(sl) <= stage_lens["sass"]) for sl in sls):
                    bounds_errors.append(f"ptx_to_sass bad sass line for ptx {pl}")
                    break
        if "sass_to_ptx" in corr and "ptx" in stage_lens and "sass" in stage_lens:
            for sl, pl in corr["sass_to_ptx"].items():
                if not (1 <= int(sl) <= stage_lens["sass"]):
                    bounds_errors.append(f"sass_to_ptx bad sass line {sl}")
                    break
                if not (1 <= int(pl) <= stage_lens["ptx"]):
                    bounds_errors.append(f"sass_to_ptx bad ptx line {pl}")
                    break
        zero_keys = [k for k in (corr.get("keys") or []) if str(k).endswith(":0")]
        if zero_keys:
            record(
                "correlation_zero_lines",
                False,
                f"{len(zero_keys)} line-0 key(s) in correlation.keys (sample: {zero_keys[0]})",
                warn=True,
            )
        record(
            "correlation_bounds",
            not bounds_errors,
            f"all indices in-bounds (panes={len(corr.get('panes', [])) or 3})"
            if not bounds_errors
            else "; ".join(bounds_errors),
        )

    # 6. viewer.html self-contained & valid JSON (or index.json for --web bundles)
    viewer_path = run_dir / "viewer.html"
    if web:
        idx_path = run_dir / "index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text())
            missing_idx = [f for f in idx.get("files", []) if not (run_dir / f).is_file()]
            record(
                "web_index_integrity",
                not missing_idx,
                f"{len(idx.get('files', []))} files verified in index.json"
                if not missing_idx
                else f"missing {len(missing_idx)} file(s): {missing_idx[:5]}",
            )
        else:
            record("web_index_integrity", False, "missing index.json in web bundle")
    elif viewer_path.is_file():
        html_text = viewer_path.read_text(errors="replace")
        ext_hits = _EXTERNAL_ATTR_RE.findall(html_text)
        has_cdn = "cdn" in html_text.lower()
        script_closes = html_text.count("</script>")
        m_json = re.search(r"window\.__CB__\s*=\s*(\{.*?\});\s*</script>", html_text, re.S)
        json_ok = False
        json_err = "window.__CB__ block not found"
        if m_json:
            raw_j = m_json.group(1)
            # Undo </script> escaping before parsing
            try:
                parsed_model = json.loads(
                    raw_j.replace(r"<\/script>", "</script>").replace(r"<\/Script>", "</Script>")
                )
                json_ok = isinstance(parsed_model, dict) and "backend" in parsed_model
                json_err = f"keys={len(parsed_model)}"
            except json.JSONDecodeError as exc:
                json_err = str(exc)
        ok_html = (not ext_hits) and (not has_cdn) and (script_closes == 2) and json_ok
        record(
            "viewer_self_contained",
            ok_html,
            f"external_urls={len(ext_hits)}, cdn={has_cdn}, scripts={script_closes}, "
            f"model_json={'ok' if json_ok else json_err}",
        )
    else:
        record("viewer_self_contained", False, "missing viewer.html", warn=True)

    ok = all(c["status"] != "fail" for c in checks)
    return {"run_dir": str(run_dir), "ok": ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit consistency of a claudebolt artifact directory")
    ap.add_argument("run_dir", help="path to artifact run directory")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    ap.add_argument("--web", action="store_true", help="validate web bundle (index.json) instead of viewer.html")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    args = ap.parse_args(argv)

    rep = audit_run(Path(args.run_dir), strict=args.strict, web=args.web)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"Audit: {rep['run_dir']} -> {'PASS' if rep['ok'] else 'FAIL'}")
        for c in rep["checks"]:
            tag = {"pass": "OK  ", "warn": "WARN", "fail": "FAIL"}[c["status"]]
            print(f"  [{tag}] {c['check']}: {c['detail']}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
