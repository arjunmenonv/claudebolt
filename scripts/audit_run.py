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
from claudebolt import sass as sass_mod  # noqa: E402

_EXTERNAL_ATTR_RE = re.compile(r"""(?:src|href)\s*=\s*["']https?://""", re.I)


def audit_run(run_dir: Path, strict: bool = False) -> dict[str, Any]:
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
            for fn in sdata.get("functions", []):
                name = fn.get("name", "")
                n_parsed = len(fn.get("instrs") or [])
                if name in jcounts:
                    n_json = int(jcounts[name])
                    # nvdisasm --emit-json includes trailing NOP padding sometimes
                    if n_parsed > n_json:
                        count_issues.append(f"{name}: parsed {n_parsed} > emit-json {n_json}")
                    else:
                        non_nop_delta = n_json - n_parsed
                        if non_nop_delta > 32:
                            count_issues.append(
                                f"{name}: parsed {n_parsed} vs emit-json {n_json} (gap {non_nop_delta})"
                            )
            record(
                "sass_vs_emit_json",
                not count_issues,
                (
                    f"{len(sdata.get('functions', []))} function(s) verified against nvdisasm --emit-json"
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
        record(
            "correlation_bounds",
            not bounds_errors,
            f"all indices in-bounds (panes={len(corr.get('panes', [])) or 3})"
            if not bounds_errors
            else "; ".join(bounds_errors),
        )

    # 6. viewer.html self-contained & valid JSON
    viewer_path = run_dir / "viewer.html"
    if viewer_path.is_file():
        html_text = viewer_path.read_text(errors="replace")
        ext_hits = _EXTERNAL_ATTR_RE.findall(html_text)
        m_json = re.search(r"window\.__CB__\s*=\s*(\{.*?\});\s*</script>", html_text, re.S)
        json_ok = False
        json_err = "window.__CB__ block not found"
        if m_json:
            raw_j = m_json.group(1)
            # Undo </script> escaping before parsing
            try:
                parsed_model = json.loads(raw_j.replace(r"<\/script>", "</script>").replace(r"<\/Script>", "</Script>"))
                json_ok = isinstance(parsed_model, dict) and "backend" in parsed_model
                json_err = f"keys={len(parsed_model)}"
            except json.JSONDecodeError as exc:
                json_err = str(exc)
        record(
            "viewer_self_contained",
            not ext_hits and json_ok,
            f"external_urls={len(ext_hits)}, model_json={'ok' if json_ok else json_err}",
        )
    else:
        record("viewer_self_contained", False, "missing viewer.html", warn=True)

    ok = all(c["status"] != "fail" for c in checks)
    return {"run_dir": str(run_dir), "ok": ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit consistency of a claudebolt artifact directory")
    ap.add_argument("run_dir", help="path to artifact run directory")
    ap.add_argument("--strict", action="store_true", help="treat warnings as failures")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    args = ap.parse_args(argv)

    rep = audit_run(Path(args.run_dir), strict=args.strict)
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
