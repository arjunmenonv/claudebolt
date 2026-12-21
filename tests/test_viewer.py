"""Viewer-generation tests (DESIGN.md §10.3, M3).

Golden-file style: these assert *structure and invariants*, never exact bytes,
so cosmetic template tweaks don't spuriously fail (§10.5).
"""

from __future__ import annotations

import json
import re

import pytest

from claudebolt import collect, viewer
from claudebolt.backends.base import ClaudeboltError, Opts, RawDumps

from .test_collect import SMALL_LLVM_DUMP, SMALL_MLIR_DUMP, FakeBackend, TritonishBackend


@pytest.fixture
def hip_run(tmp_path):
    src = tmp_path / "k.cpp"
    src.write_text("__global__ void k() {}\n")
    return collect.run(
        FakeBackend(), Opts(source=src), artifacts_root=tmp_path / "a", run_name="r",
            body_phases=None,
    )


@pytest.fixture
def triton_run(tmp_path):
    src = tmp_path / "k.py"
    src.write_text("# triton kernel\n")
    return collect.run(
        TritonishBackend(), Opts(source=src), artifacts_root=tmp_path / "a", run_name="t",
            body_phases=None,
    )


# --------------------------------------------------------------------------


@pytest.fixture
def debug_run(tmp_path):
    """A run whose assembly carries `.loc` against a real source file."""
    src = tmp_path / "k.hip.cpp"
    src.write_text("int a;\nint b;\nint c;\n")
    dumps = FakeBackend().collect(Opts(source=src))
    dumps.stages["s"] = (
        f'\t.file\t1 "{src}"\n\t.loc\t1 2 1\n\tv_mov_b32 v0, 0\n'
        "\t.loc\t1 3 1\n\ts_endpgm\n"
    )
    run = collect.run(
        FakeBackend(dumps), Opts(source=src), artifacts_root=tmp_path / "a", run_name="d",
            body_phases=None,
    )
    return run, src


# --------------------------------------------------------------------------
# Source view / debug-loc correlation
# --------------------------------------------------------------------------


def test_model_carries_source_index(debug_run):
    run, src = debug_run
    model = viewer.build_model(run.run_dir)
    files = model["sources"]["files"]
    assert [f["path"] for f in files] == [str(src)]
    assert model["sources"]["asm_counts"] == {f"{src}:2": 1, f"{src}:3": 1}


def test_model_inlines_source_text(debug_run):
    """The Source tab should open without a round trip for ordinary runs."""
    run, src = debug_run
    model = viewer.build_model(run.run_dir)
    assert model["sources"]["files"][0]["text"] == src.read_text()


def test_lazy_model_defers_source_text(debug_run):
    """Huge runs fetch the source on demand, but still know where it lives."""
    run, _ = debug_run
    model = viewer.build_model(run.run_dir, embed_budget=0)
    entry = model["sources"]["files"][0]
    assert model["lazy"] is True
    assert "text" not in entry
    assert entry["url"].startswith("sources/")
    assert (run.run_dir / entry["url"]).is_file()


def test_source_tab_and_toggle_are_rendered(debug_run):
    run, _ = debug_run
    html = (run.run_dir / "viewer.html").read_text()
    assert '<div class="panel" id="source"></div>' in html
    assert ">Source<" in html
    assert "renderSource" in html and "parseLocs" in html


def test_source_index_absent_without_debug_info(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert model["sources"] == {"files": [], "asm_counts": {}}


def test_read_sources_survives_a_corrupt_index(tmp_path):
    (tmp_path / "sources.json").write_text("{not json")
    assert viewer.read_sources(tmp_path) == {"files": [], "asm_counts": {}}


def test_read_sources_without_an_index(tmp_path):
    assert viewer.read_sources(tmp_path) == {"files": [], "asm_counts": {}}


def test_source_text_is_escaped_into_the_page(tmp_path):
    """Source is user-controlled text and lands in a <script> JSON blob."""
    src = tmp_path / "k.hip.cpp"
    src.write_text('// </script><img src=x onerror="alert(1)">\n')
    dumps = FakeBackend().collect(Opts(source=src))
    dumps.stages["s"] = f'\t.file\t1 "{src}"\n\t.loc\t1 1 1\n\ts_endpgm\n'
    run = collect.run(
        FakeBackend(dumps), Opts(source=src), artifacts_root=tmp_path / "a", run_name="x",
        body_phases=None,
    )
    html = (run.run_dir / "viewer.html").read_text()
    assert "</script><img" not in html


# --------------------------------------------------------------------------
# Correlate tab
# --------------------------------------------------------------------------


def test_model_inlines_a_small_correlation(debug_run):
    run, src = debug_run
    model = viewer.build_model(run.run_dir)
    assert model["correlation"]["map"][f"{src}:2"]["s_total"] == 1
    assert model["correlation_url"] == ""


def test_large_correlation_is_fetched_on_demand(debug_run, monkeypatch):
    """A conv-sized index is megabytes; it must not land in the HTML."""
    run, _ = debug_run
    monkeypatch.setattr(viewer, "CORRELATION_INLINE_BYTES", 0)
    model = viewer.build_model(run.run_dir)
    assert model["correlation"] is None
    assert model["correlation_url"] == "correlation.json"
    assert (run.run_dir / "correlation.json").is_file()


def test_correlate_tab_is_rendered(debug_run):
    run, _ = debug_run
    html = (run.run_dir / "viewer.html").read_text()
    assert '<div class="panel" id="correlate"></div>' in html
    assert ">Correlate<" in html
    assert "renderCorrelate" in html


def test_model_without_a_correlation_file(tmp_path, hip_run):
    (hip_run.run_dir / "correlation.json").unlink()
    model = viewer.build_model(hip_run.run_dir)
    assert model["correlation"] is None and model["correlation_url"] == ""


def test_corrupt_correlation_falls_back_to_the_url(debug_run):
    run, _ = debug_run
    (run.run_dir / "correlation.json").write_text("{not json")
    model = viewer.build_model(run.run_dir)
    assert model["correlation"] is None
    assert model["correlation_url"] == "correlation.json"


# --------------------------------------------------------------------------


def test_self_contained_html(hip_run):
    html = (hip_run.run_dir / "viewer.html").read_text()
    assert html.startswith("<!DOCTYPE html>")
    # no element pulls anything over the network
    for m in re.finditer(r'(?:src|href)\s*=\s*"([^"]*)"', html):
        url = m.group(1)
        assert not url.startswith(("http://", "https://", "//")), url
    assert "<style>" in html and "<script>" in html
    assert "cdn" not in html.lower()


def test_generated_into_the_run_dir_by_default(hip_run):
    assert hip_run.viewer == hip_run.run_dir / "viewer.html"
    assert hip_run.viewer.is_file()


def test_all_passes_listed(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    n_files = len(list(hip_run.run_dir.glob("[0-9][0-9][0-9]_*")))
    assert n_files == 2
    assert len(model["passes"]) == n_files
    assert [p["pass_name"] for p in model["passes"]] == ["AlphaPass", "BetaPass"]
    assert [p["order"] for p in model["passes"]] == [1, 2]
    # the pass bodies survive into the embedded model (interned via `ci`)
    first = model["contents"][model["passes"][0]["ci"]]
    assert "ret void" in first
    assert "// Pass:" not in first


def test_diff_marks_changed_passes(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert [p["changed"] for p in model["passes"]] == [True, True]

    # a dump whose second pass is a no-op
    dumps = RawDumps(
        backend="fake",
        ir_levels=["llvm"],
        kernel_name="k",
        level_ext={"llvm": "ll"},
        raw_pass_dump=SMALL_LLVM_DUMP
        + "; *** IR Dump After GammaPass on k ***\ndefine void @k() {\n  unreachable\n}\n",
    )
    run = collect.write_artifacts(dumps, hip_run.run_dir.parent, run_name="r2", body_phases=None)
    model = viewer.build_model(run.run_dir)
    assert [p["changed"] for p in model["passes"]] == [True, True, False]


def test_stage_tabs_present(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert [s["ext"] for s in model["stages"]] == ["ll", "s", "disasm"]
    assert [s["label"] for s in model["stages"]] == ["LLVM IR", "GCN ASM", "Disassembly"]
    html = (hip_run.run_dir / "viewer.html").read_text()
    assert "GCN ASM" in html


def test_absent_stage_tab_when_file_missing(hip_run):
    (hip_run.run_dir / "stage_final.disasm").unlink()
    model = viewer.build_model(hip_run.run_dir)
    assert [s["ext"] for s in model["stages"]] == ["ll", "s"]
    assert "disasm" not in [s["ext"] for s in model["stages"]]


def test_pass_bodies_are_interned(hip_run):
    """Module-scope dumps repeat the module verbatim; store each text once."""
    dumps = RawDumps(
        backend="fake",
        ir_levels=["llvm"],
        kernel_name="k",
        level_ext={"llvm": "ll"},
        raw_pass_dump="".join(
            f"; *** IR Dump After P{i} on k ***\ndefine void @k() {{ ret void }}\n"
            for i in range(20)
        ),
    )
    run = collect.write_artifacts(dumps, hip_run.run_dir.parent, run_name="intern",
        body_phases=None)
    model = viewer.build_model(run.run_dir)
    assert len(model["passes"]) == 20
    assert len(model["contents"]) == 1  # one distinct body
    assert {p["ci"] for p in model["passes"]} == {0}
    # and the HTML stays proportionally small: the bulk of the size is the fixed
    # CSS/JS template (which grows as tabs are added), not the 20 interned bodies
    # bound = the fixed JS/CSS payload (~135 KB with SASS Control, BB CFG,
    # Liveness SVG, Remarks & ArtifactStore) + one small body; 20 duplicated
    # bodies would add well over the slack
    assert (run.run_dir / "viewer.html").stat().st_size < 210_000


def test_large_runs_switch_to_lazy_loading(hip_run):
    """A real kernel emits >100 MB of IR; that cannot be inlined into one page."""
    model = viewer.build_model(hip_run.run_dir, embed_budget=0)
    assert model["lazy"] is True
    assert model["contents"] == []
    assert model["artifact_bytes"] > 0
    # the headers still drive the sidebar, so filtering works without the bodies
    assert [p["pass_name"] for p in model["passes"]] == ["AlphaPass", "BetaPass"]
    assert all("content" not in p for p in model["passes"])
    assert all(p["filename"].endswith(".ll") for p in model["passes"])

    # stage artifacts are left on disk too - they dominate a real run
    assert all("content" not in s for s in model["stages"])

    html = viewer.render_html(model)
    assert '"lazy": true' in html  # the front-end is told to fetch
    assert "loaded on demand" in html  # and the banner explains why
    assert "claudebolt.serve" in html
    # and every file it will fetch really is there
    for p in model["passes"]:
        assert (hip_run.run_dir / p["filename"]).is_file()
    for s in model["stages"]:
        assert (hip_run.run_dir / s["file"]).is_file()


def test_small_runs_stay_inlined(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert model["lazy"] is False
    assert model["contents"]
    assert all("content" in s for s in model["stages"])
    assert '"lazy": false' in viewer.render_html(model)


def test_mca_tab_data(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert model["mca"]["available"] is True
    assert model["mca"]["summary"]["total_cycles"] == 10


def test_mca_unavailable_is_carried_through(tmp_path):
    dumps = RawDumps(
        backend="fake",
        ir_levels=["llvm"],
        kernel_name="k",
        mca={"available": False, "reason": "no scheduling model"},
    )
    run = collect.write_artifacts(dumps, tmp_path / "a", run_name="r", body_phases=None)
    model = viewer.build_model(run.run_dir)
    assert model["mca"]["available"] is False
    assert "MCA model unavailable" in (run.run_dir / "viewer.html").read_text()


def test_ir_level_filters_from_backend(hip_run, triton_run):
    hip_model = viewer.build_model(hip_run.run_dir)
    assert hip_model["levels"] == ["llvm"]  # only levels that actually produced passes
    assert hip_model["level_labels"]["llvm"] == "LLVM IR"

    tri_model = viewer.build_model(triton_run.run_dir)
    assert tri_model["backend"] == "tritonish"
    # the Triton-ish backend advertises three levels; nothing is hard-coded
    assert json.loads((triton_run.run_dir / "run.json").read_text())["ir_levels"] == [
        "ttir",
        "ttgir",
        "llir",
    ]
    assert tri_model["levels"] != hip_model["levels"]


def test_levels_reflect_a_multi_level_dump(tmp_path):
    dump = (
        "; *** IR Dump After InstCombinePass on k ***\ndefine void @k() { ret void }\n"
        "# *** IR Dump After SI Memory Legalizer (si-memory-legalizer) ***:\n"
        "bb.0:\n  S_ENDPGM 0\n"
    )
    dumps = RawDumps(
        backend="hip",
        ir_levels=["llvm", "mir"],
        kernel_name="k",
        level_ext={"llvm": "ll", "mir": "mir"},
        raw_pass_dump=dump,
    )
    run = collect.write_artifacts(dumps, tmp_path / "a", run_name="r", body_phases=None)
    model = viewer.build_model(run.run_dir)
    assert model["levels"] == ["llvm", "mir"]
    assert sorted(model["level_labels"].values()) == ["LLVM IR", "Machine IR"]
    html = (run.run_dir / "viewer.html").read_text()
    assert "Machine IR" in html


def test_resources_banner_data(hip_run, kernel_asm):
    from claudebolt import resources as R

    dumps = RawDumps(
        backend="hip",
        ir_levels=["llvm"],
        kernel_name="tiny_add",
        stages={"s": kernel_asm},
        resources=R.collect_resources(kernel_asm),
    )
    run = collect.write_artifacts(dumps, hip_run.run_dir.parent, run_name="res", body_phases=None)
    model = viewer.build_model(run.run_dir)
    k = model["resources"]["kernels"][0]
    assert k["name"] == "tiny_add"
    assert k["vgpr"] == 7
    assert "waves_per_simd" in k["occupancy"]


def test_html_escapes_embedded_script_tags(tmp_path):
    """IR containing '</script>' must not break out of the data block."""
    dumps = RawDumps(
        backend="fake",
        ir_levels=["llvm"],
        kernel_name="k",
        level_ext={"llvm": "ll"},
        raw_pass_dump='; *** IR Dump After P on k ***\n; note </script><script>bad()</script>\n',
    )
    run = collect.write_artifacts(dumps, tmp_path / "a", run_name="r", body_phases=None)
    html = (run.run_dir / "viewer.html").read_text()
    # only `</script>` can terminate the block, and every embedded one is escaped
    assert r"<\/script>" in html
    assert html.count("</script>") == 2  # exactly the two the template emits


def test_passtable_and_log_tabs(hip_run):
    model = viewer.build_model(hip_run.run_dir)
    assert "AlphaPass" in model["passes_txt"]
    assert "hipcc" in model["compile_log"]


def test_build_model_on_a_bare_directory(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    model = viewer.build_model(d)
    assert model["passes"] == [] and model["stages"] == []
    assert viewer.render_html(model).startswith("<!DOCTYPE html>")


def test_build_model_on_a_missing_directory(tmp_path):
    with pytest.raises(ClaudeboltError, match="artifact directory not found"):
        viewer.build_model(tmp_path / "nope")


def test_viewer_cli(hip_run, tmp_path, capsys):
    out = tmp_path / "custom.html"
    assert viewer.main([str(hip_run.run_dir), "--output", str(out)]) == 0
    assert out.is_file()
    assert "wrote" in capsys.readouterr().out

    assert viewer.main([str(tmp_path / "nope")]) == 1
    assert "error:" in capsys.readouterr().out


def test_mlir_dump_renders(triton_run):
    model = viewer.build_model(triton_run.run_dir)
    assert len(model["passes"]) == SMALL_MLIR_DUMP.count("IR Dump Before")
    assert viewer.render_html(model).count("<!DOCTYPE html>") == 1


# --------------------------------------------------------------------------
# NVIDIA viewer support (SASS Control, BB CFG, Liveness, Remarks)
# --------------------------------------------------------------------------


def test_nvidia_level_labels_present():
    for key in ("cutile", "cute", "cute_nvgpu", "nvvm", "nv_tileaa", "nv_tileas"):
        assert key in viewer.LEVEL_LABELS


def test_nvidia_model_inlines_small_sass_and_remarks(tmp_path):
    run_dir = tmp_path / "nv_run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({
        "backend": "cutile",
        "kernel_name": "k_gemm",
        "ir_levels": ["cutile", "tileir"],
        "meta": {"tileiras_debug_available": False},
    }))
    sass_payload = {
        "available": True,
        "target": "sm_100a",
        "functions": [{
            "name": "k_gemm",
            "line_start": 1,
            "instrs": [{
                "pc": 0, "pc_hex": "0000", "line_no": 1, "predicate": "",
                "opcode": "EXIT", "operands": "", "text": "EXIT;",
                "lo64": "0x0000000000000000", "hi64": "0x000fe20000000800",
                "ctrl": {"stall": 1, "yield_flag": False, "wrtdb": None,
                         "readb": None, "watdb": 0, "wait_barriers": [],
                         "ctrl_str": "--:-:-:-:1"},
                "cls": "CTRL", "src_file": "", "src_line": None,
                "inlined_chain": [], "ptx_line": None,
                "live": {"GPR": 4, "UGPR": 1},
            }],
            "live_columns": ["GPR", "UGPR"],
            "peaks": {"GPR": 4, "UGPR": 1},
            "summary": {"n_instrs": 1, "total_stall": 1, "avg_stall": 1.0,
                        "yield_count": 0, "yield_pct": 0.0,
                        "class_counts": {"CTRL": 1}},
        }],
        "bbcfg": {"functions": {"k_gemm": {"dot": "digraph {}", "blocks": [], "edges": []}}},
        "regions": [],
    }
    remarks_payload = [{
        "kind": "Passed",
        "pass": "Memory",
        "name": "RemarkMemoryLoadInstructionSelected",
        "remark": "Load instruction selected",
        "reasons": [],
        "args": [{"Instruction": "TMA Load instruction"}],
    }]
    (run_dir / "sass.json").write_text(json.dumps(sass_payload))
    (run_dir / "remarks.json").write_text(json.dumps(remarks_payload))
    (run_dir / "resources.json").write_text(json.dumps({
        "vendor": "nvidia",
        "arch": "sm_100a",
        "kernels": [{
            "name": "k_gemm", "short": "k_gemm", "regs": 32,
            "shared_bytes": 1024, "stack_bytes": 0, "local_bytes": 0,
            "const0_bytes": 320, "spill_stores": 0, "spill_loads": 0,
            "barriers": 1, "peak_live_gpr": 4, "peak_live_ugpr": 1,
            "occupancy": {"blocks_per_sm": 8, "warps_per_sm": 32,
                          "occupancy_pct": 50.0, "limited_by": ["regs"]},
        }],
        "warnings": [],
    }))

    model = viewer.build_model(run_dir)
    assert model["sass"]["target"] == "sm_100a"
    assert model["sass_url"] == ""
    assert len(model["remarks"]) == 1
    assert model["variants"][0]["sym"] == "k_gemm"

    html = viewer.render_html(model)
    assert html.startswith("<!DOCTYPE html>")
    assert html.count("</script>") == 2
    assert "cdn" not in html.lower()
    assert 'id="sass"' in html
    assert "SASS Control" in html
    assert "renderSass" in html
    assert "renderLivenessChart" in html
    assert "remarksSectionHTML" in html


def test_large_sass_is_fetched_on_demand(tmp_path, monkeypatch):
    run_dir = tmp_path / "nv_big"
    run_dir.mkdir()
    (run_dir / "sass.json").write_text(json.dumps({"available": True, "functions": []}))
    monkeypatch.setattr(viewer, "SASS_INLINE_BYTES", 0)
    model = viewer.build_model(run_dir)
    assert model["sass"] is None
    assert model["sass_url"] == "sass.json"
