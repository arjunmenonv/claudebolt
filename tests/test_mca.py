"""`llvm-mca` running and parsing (DESIGN.md §10.3 / §7.1, M4)."""

from __future__ import annotations

import shutil

import pytest

from claudebolt import mca


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def test_parse_mca_summary(mca_out):
    r = mca.parse_mca_output(mca_out)
    assert r["available"] is True
    s = r["summary"]
    assert s["iterations"] == 100
    assert s["instructions"] == 9700
    assert s["total_cycles"] == 195702
    assert s["total_uops"] == 11600
    assert s["dispatch_width"] == 1
    assert s["ipc"] == pytest.approx(0.05)
    assert s["block_rthroughput"] == pytest.approx(116.0)
    assert s["cycles_per_iteration"] == pytest.approx(1957.02)


def test_parse_mca_port_pressure(mca_out):
    r = mca.parse_mca_output(mca_out)
    by_name = {p["name"]: p["pressure"] for p in r["resources"]}
    assert by_name["HWBranch"] == pytest.approx(6.0)
    assert by_name["HWExport"] is None  # rendered as '-' in the report
    assert by_name["HWLGKM"] == pytest.approx(4.0)
    assert by_name["HWRC"] == pytest.approx(110.0)
    assert by_name["HWSALU"] == pytest.approx(60.0)
    assert by_name["HWVALU"] == pytest.approx(37.0)
    assert by_name["HWVMEM"] == pytest.approx(9.0)
    assert [p["index"] for p in r["resources"]] == list(range(7))


def test_parse_per_instruction_execution_units(mca_out):
    """The port table the user asked for: each instruction mapped to HW units."""
    r = mca.parse_mca_output(mca_out)
    assert r["resource_names"] == [
        "HWBranch", "HWExport", "HWLGKM", "HWRC", "HWSALU", "HWVALU", "HWVMEM"
    ]
    ins = r["instructions"]
    assert len(ins) == 97  # one row per instruction in the report

    first = ins[0]
    assert first["text"] == "s_clause 0x2"
    assert first["uops"] == 1 and first["latency"] == 2 and first["rthroughput"] == 1.0
    # s_clause: pressure on HWRC[3] and HWSALU[4], nothing on the vector units
    assert first["pressure"] == [None, None, None, 1.0, 1.0, None, None]

    vmov = next(i for i in ins if i["text"].startswith("v_mov_b32"))
    assert vmov["pressure"][5] == 1.0  # HWVALU

    branch = next(i for i in ins if i["text"].startswith("s_cbranch"))
    assert branch["pressure"][0] == 1.0  # HWBranch


def test_per_instruction_absent_is_not_fatal():
    """A report with a summary but no per-instruction tables still parses."""
    txt = "Iterations:        100\nInstructions:      10\nTotal Cycles:      50\n"
    r = mca.parse_mca_output(txt)
    assert r["available"] is True
    assert r["instructions"] == []


def test_extract_mainloop_finds_the_backward_branch():
    asm = (
        "mykernel:\n"
        "\ts_load_b32 s0, s[0:1], 0x0\n"
        ".LBB0_1:\n"
        "\tv_add_f32 v0, v0, v1\n"
        "\tv_mul_f32 v2, v2, v3\n"
        "\ts_add_i32 s2, s2, -1\n"
        "\ts_cbranch_scc1 .LBB0_1\n"
        "\ts_endpgm\n"
        ".Lfunc_end0:\n"
    )
    body, info = mca.extract_mainloop(asm, "mykernel")
    assert info["found"] is True
    assert info["label"] == ".LBB0_1"
    assert info["instructions"] == 4
    lines = body.strip().split("\n")
    assert lines[0].startswith("v_add_f32") and lines[-1].startswith("s_cbranch")
    assert not any(":" in l for l in lines)  # labels stripped from the body


def test_extract_mainloop_none_when_only_forward_branches():
    asm = (
        "myk:\n"
        "\tv_add_f32 v0, v0, v1\n"
        "\ts_cbranch_execz .LBB0_2\n"
        "\tv_mul_f32 v1, v1, v2\n"
        ".LBB0_2:\n"
        "\ts_endpgm\n"
        ".Lfunc_end0:\n"
    )
    body, info = mca.extract_mainloop(asm, "myk")
    assert info["found"] is False
    assert body == ""


def test_extract_mainloop_picks_the_largest_loop():
    asm = (
        "k:\n"
        ".SMALL:\n"
        "\tv_add_f32 v0, v0, v1\n"
        "\ts_cbranch_scc1 .SMALL\n"
        ".BIG:\n"
        "\tv_add_f32 v0, v0, v1\n"
        "\tv_mul_f32 v1, v1, v2\n"
        "\tv_fma_f32 v2, v0, v1, v2\n"
        "\ts_cbranch_scc1 .BIG\n"
        "\ts_endpgm\n"
        ".Lfunc_end0:\n"
    )
    _, info = mca.extract_mainloop(asm, "k")
    assert info["label"] == ".BIG" and info["instructions"] == 4


def test_mca_model_unavailable_banner(mca_no_model):
    """§7.1: no scheduling model must yield a structured result, not a crash."""
    r = mca.parse_mca_output("", stderr=mca_no_model)
    assert r["available"] is False
    assert "no instruction-level scheduling model" in r["reason"]
    assert "amdgcn-amd-amdhsa" in r["detail"]
    assert "summary" not in r


def test_unrecognized_cpu_is_flagged_as_approximate(mca_out):
    stderr = "'gfx9999' is not a recognized processor for this target (ignoring processor)\n"
    r = mca.parse_mca_output(mca_out, stderr=stderr)
    assert r["available"] is True
    assert r["approximate"] is True
    assert any("gfx9999" in w for w in r["warnings"])


def test_dispatch_width_one_is_normal_for_amdgpu(mca_out):
    """AMDGPU wavefronts are single-issue; dispatch_width=1 is correct, not a placeholder."""
    r = mca.parse_mca_output(mca_out)
    assert r["summary"]["dispatch_width"] == 1
    assert not any("generic placeholder" in w for w in r["warnings"])


def test_empty_output_is_unavailable_not_a_crash():
    r = mca.parse_mca_output("", stderr="llvm-mca: some other failure\n")
    assert r["available"] is False
    assert "no summary block" in r["reason"]
    assert "some other failure" in r["detail"]


# --------------------------------------------------------------------------
# Preparing the assembly
# --------------------------------------------------------------------------


def test_extract_kernel_body_drops_directives(kernel_asm, fixtures_dir):
    body = mca.extract_kernel_body(kernel_asm, "tiny_add")
    lines = body.strip().split("\n")
    assert lines, "no instructions extracted"
    assert not any(ln.lstrip().startswith(".") for ln in lines)
    assert not any(ln.lstrip().startswith(";") for ln in lines)
    assert not any(ln.rstrip().endswith(":") for ln in lines)
    assert "s_endpgm" in body
    # matches the stream we actually fed llvm-mca when capturing the fixture
    captured = (fixtures_dir / "kernel_body.s").read_text().strip().split("\n")
    assert lines == [ln.strip() for ln in captured]


def test_extract_kernel_body_without_a_name(kernel_asm):
    assert mca.extract_kernel_body(kernel_asm) == mca.extract_kernel_body(kernel_asm, "tiny_add")


def test_extract_kernel_body_on_junk():
    assert mca.extract_kernel_body("no labels here\n") == ""


_MARKED_ASM = (
    "k:\n"
    "\t# LLVM-MCA-BEGIN loopA\n"
    "\tv_add_f32 v0, v0, v1\n"
    "\tv_mul_f32 v2, v2, v3\n"
    "\t# LLVM-MCA-END\n"
    "\ts_nop 0\n"
    "\t# LLVM-MCA-BEGIN loopB\n"
    "\tv_fma_f32 v4, v4, v5, v6\n"
    "\t# LLVM-MCA-END\n"
    ".Lfunc_end0:\n"
)


def test_extract_mca_markers_finds_every_region():
    regions = mca.extract_mca_markers(_MARKED_ASM)
    labels = [name for name, _body, _info in regions]
    assert labels == ["loopA", "loopB"]
    assert regions[0][2]["instructions"] == 2
    assert regions[1][2]["instructions"] == 1
    assert all(info["kind"] == "mca-marker" for _n, _b, info in regions)


def test_detect_regions_returns_all_markers():
    regions = mca._detect_regions(_MARKED_ASM, None)
    assert [r["label"] for _body, r in regions] == ["loopA", "loopB"]


def test_run_mca_attaches_every_marked_region(monkeypatch):
    """run_mca analyses each marked region and lists them under `regions`."""
    monkeypatch.setattr(mca, "find_tool", lambda *a, **k: "/bin/true")

    def fake_run_one(tool, body, region, arch, triple, timeout):
        return {"available": True, "summary": {"instructions": region["instructions"]},
                "region": region}, f"raw for {region['label']}\n"

    monkeypatch.setattr(mca, "_run_one_region", fake_run_one)
    primary, raw = mca.run_mca(_MARKED_ASM, "gfx1201")
    assert "regions" in primary and len(primary["regions"]) == 2
    assert primary["region"]["label"] == "loopA"  # first is the top-level result
    assert [r["region"]["label"] for r in primary["regions"]] == ["loopA", "loopB"]
    assert "loopA" in raw and "loopB" in raw


def test_run_mca_single_region_has_no_regions_list(monkeypatch):
    """A lone auto-detected region stays backward compatible (no `regions`)."""
    monkeypatch.setattr(mca, "find_tool", lambda *a, **k: "/bin/true")
    monkeypatch.setattr(
        mca, "_run_one_region",
        lambda *a, **k: ({"available": True, "region": a[2]}, "raw\n"),
    )
    asm = (
        "k:\n\ts_mov_b32 s0, 0\n.LBB0_1:\n\tv_add_f32 v0, v0, v1\n"
        "\ts_cbranch_scc1 .LBB0_1\n.Lfunc_end0:\n"
    )
    primary, _ = mca.run_mca(asm, "gfx1201")
    assert "regions" not in primary


def test_run_mca_without_the_tool_is_graceful(kernel_asm, monkeypatch):
    monkeypatch.setattr(mca, "find_tool", lambda *a, **k: None)
    r, raw = mca.run_mca(kernel_asm, "gfx1201")
    assert r["available"] is False
    assert "not found" in r["reason"]
    assert raw.strip()


def test_run_mca_without_a_kernel_body_is_graceful():
    r, _ = mca.run_mca("junk\n", "gfx1201", tool="/bin/true")
    assert r["available"] is False
    assert "could not isolate" in r["reason"]


def test_find_tool_prefers_path(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/" + n)
    assert mca.find_tool("llvm-mca") == "/usr/bin/llvm-mca"


def test_find_tool_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda n: None)
    monkeypatch.setattr(mca, "_TOOL_SEARCH_DIRS", [str(tmp_path)])
    assert mca.find_tool("definitely-not-a-tool") is None


# --------------------------------------------------------------------------
# Integration
# --------------------------------------------------------------------------


@pytest.mark.integration
def test_run_mca_end_to_end(kernel_asm):
    if mca.find_tool("llvm-mca") is None:
        pytest.skip("llvm-mca not installed")
    r, raw = mca.run_mca(kernel_asm, "gfx1201", kernel="tiny_add")
    assert r["available"] is True
    assert r["summary"]["instructions"] > 0
    assert "Iterations" in raw


def test_extract_mca_markers_nested_outer_first():
    asm = """\
k:
    # LLVM-MCA-BEGIN outer
    v_add_f32 v0, v1, v2
    # LLVM-MCA-BEGIN inner
    v_mul_f32 v0, v0, v3
    # LLVM-MCA-END inner
    # LLVM-MCA-END outer
.Lfunc_end0:
"""
    markers = mca.extract_mca_markers(asm, kernel="k")
    assert [m[0] for m in markers] == ["outer", "inner"]

