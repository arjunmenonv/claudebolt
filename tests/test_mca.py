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


def test_dispatch_width_one_is_flagged_as_approximate(mca_out):
    r = mca.parse_mca_output(mca_out)
    assert r["approximate"] is True
    assert any("generic placeholder" in w for w in r["warnings"])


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
