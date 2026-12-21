"""Tests for static GitHub Pages builder and portable .zip exporter (claudebolt/web.py)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pytest

from claudebolt import collect, web
from claudebolt.backends.base import ClaudeboltError, Opts

from .test_collect import FakeBackend


@pytest.fixture
def sample_run(tmp_path: Path) -> Path:
    src = tmp_path / "k.py"
    src.write_text("# sample kernel\nx = 1\n")
    run = collect.run(
        FakeBackend(),
        Opts(source=src),
        artifacts_root=tmp_path / "artifacts",
        run_name="demo",
        body_phases=None,
    )
    # Add dummy binary & raw dump to verify exclusion by default
    (run.run_dir / "raw_pass_dump.txt").write_text("HUGE RAW DUMP")
    (run.run_dir / "kernel.cubin").write_bytes(b"\x7fELF")
    return run.run_dir


def test_export_zip_prunes_raw_and_binaries(sample_run: Path, tmp_path: Path):
    zp = tmp_path / "demo.zip"
    web.export_zip(sample_run, zp)
    assert zp.is_file()
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
    assert "run.json" in names
    assert "resources.json" in names
    assert "COMPILER_PASSES.txt" in names
    assert any(n.endswith(".ll") for n in names)
    assert "raw_pass_dump.txt" not in names
    assert "kernel.cubin" not in names
    assert "viewer.html" not in names


def test_export_zip_include_raw(sample_run: Path, tmp_path: Path):
    zp = tmp_path / "demo_raw.zip"
    web.export_zip(sample_run, zp, include_raw=True)
    with zipfile.ZipFile(zp) as zf:
        assert "raw_pass_dump.txt" in zf.namelist()


def test_build_site_is_self_contained(sample_run: Path, tmp_path: Path):
    out = tmp_path / "docs"
    web.build_site(out, [(sample_run, "demo-run")])
    index_html = (out / "index.html").read_text()
    assert index_html.startswith("<!DOCTYPE html>")
    assert "is_web: true" in index_html
    assert "M.lazy && !M.is_web" in index_html
    assert (out / ".nojekyll").is_file()
    assert "cdn" not in index_html.lower()
    for m in re.finditer(r'(?:src|href)\s*=\s*"([^"]*)"', index_html):
        assert not m.group(1).startswith(("http://", "https://", "//")), m.group(1)

    manifest = json.loads((out / "runs" / "manifest.json").read_text())
    assert [r["slug"] for r in manifest["runs"]] == ["demo-run"]

    run_idx = json.loads((out / "runs" / "demo-run" / "index.json").read_text())
    assert "run.json" in run_idx["files"]
    assert "raw_pass_dump.txt" not in run_idx["files"]
    assert "kernel.cubin" not in run_idx["files"]
    assert isinstance(run_idx.get("pass_meta"), list)
    assert len(run_idx["pass_meta"]) > 0
    assert {"filename", "order", "level", "pass_name", "pipeline"} <= set(run_idx["pass_meta"][0])


def test_web_cli_export_and_build(sample_run: Path, tmp_path: Path, capsys):
    zp = tmp_path / "out.zip"
    assert web.main(["export", str(sample_run), "--zip", str(zp)]) == 0
    assert zp.is_file()
    docs = tmp_path / "site"
    assert web.main(["build", "--out", str(docs), "--run", f"{sample_run}=demo"]) == 0
    assert (docs / "index.html").is_file()
    assert "built static site" in capsys.readouterr().out


def test_build_site_missing_dir_errors(tmp_path: Path):
    with pytest.raises(ClaudeboltError, match="artifact directory not found"):
        web.build_site(tmp_path / "docs", [(tmp_path / "nope", "nope")])
