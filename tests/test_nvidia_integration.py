"""End-to-end offline NVIDIA frontend integration tests.

Compile real sample kernels with no NVIDIA GPU present (in ``torch-ngc2611``),
generate ``viewer.html``, and run ``scripts/audit_run.py --strict``.
Each test skips cleanly when its frontend package or toolchain is unavailable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from claudebolt import collect, viewer
from claudebolt.backends import cute_dsl, cutile
from claudebolt.backends.base import Opts
from claudebolt.backends.triton import TritonTileIrBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "audit_run.py"


def _has_nvdisasm() -> bool:
    return shutil.which("nvdisasm") is not None


def _has_module(mod: str, python: str | None = None) -> bool:
    exe = python or sys.executable
    if not Path(exe).exists() and shutil.which(exe) is None:
        return False
    proc = subprocess.run(
        [exe, "-c", f"import {mod}"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def _audit_strict(run_dir: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), "--strict", str(run_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"audit_run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.integration
def test_cutile_add_end_to_end(tmp_path):
    if not (_has_nvdisasm() and _has_module("cuda.tile")):
        pytest.skip("nvdisasm or cuda.tile not available")
    src = EXAMPLES / "cutile_add.py"
    if not src.is_file():
        pytest.skip(f"missing example {src}")

    run = collect.run(
        cutile.CuTileBackend(),
        Opts(source=src, arch="sm_100a"),
        artifacts_root=tmp_path / "artifacts",
        run_name="cutile_add",
        body_phases=None,
    )
    assert (run.run_dir / "sass.json").is_file()
    assert (run.run_dir / "remarks.json").is_file()
    assert (run.run_dir / "resources.json").is_file()
    assert (run.run_dir / "correlation.json").is_file()
    assert (run.run_dir / "viewer.html").is_file()

    res = json.loads((run.run_dir / "resources.json").read_text())
    assert res["vendor"] == "nvidia"
    sass = json.loads((run.run_dir / "sass.json").read_text())
    assert sass["available"] is True
    assert any(fn.get("instrs") for fn in sass["functions"])

    html = (run.run_dir / "viewer.html").read_text()
    assert html.count("</script>") == 2
    assert "SASS Control" in html
    _audit_strict(run.run_dir)


@pytest.mark.integration
def test_cute_add_end_to_end(tmp_path):
    if not (_has_nvdisasm() and _has_module("cutlass.cute")):
        pytest.skip("nvdisasm or cutlass.cute not available")
    src = EXAMPLES / "cute_add.py"
    if not src.is_file():
        pytest.skip(f"missing example {src}")

    run = collect.run(
        cute_dsl.CuteDslBackend(),
        Opts(source=src, arch="sm_100a"),
        artifacts_root=tmp_path / "artifacts",
        run_name="cute_add",
        body_phases=None,
    )
    assert (run.run_dir / "stage_final.ptx").is_file()
    assert (run.run_dir / "stage_final.sass").is_file()
    assert (run.run_dir / "sass.json").is_file()
    assert (run.run_dir / "correlation.json").is_file()
    assert (run.run_dir / "viewer.html").is_file()

    rj = json.loads((run.run_dir / "run.json").read_text())
    assert any(lv in rj["ir_levels"] for lv in ("cute", "cute_nvgpu", "nvvm"))
    corr = json.loads((run.run_dir / "correlation.json").read_text())
    assert corr.get("ptx_to_sass")
    sass = json.loads((run.run_dir / "sass.json").read_text())
    assert sass["available"] is True
    assert any(r["name"] == "mainloop" for r in sass.get("regions", []))
    _audit_strict(run.run_dir)


@pytest.mark.integration
def test_triton_tileir_add_end_to_end(tmp_path, monkeypatch):
    triton_py = os.environ.get("CLAUDEBOLT_TRITON_PYTHON", "/usr/local/bin/python-triton-tileir")
    if not (_has_nvdisasm() and _has_module("triton", triton_py)):
        pytest.skip("nvdisasm or python-triton-tileir not available")
    src = EXAMPLES / "triton_tileir_add.py"
    if not src.is_file():
        pytest.skip(f"missing example {src}")

    monkeypatch.setenv("CLAUDEBOLT_TRITON_PYTHON", triton_py)
    run = collect.run(
        TritonTileIrBackend(),
        Opts(source=src, arch="sm_100a"),
        artifacts_root=tmp_path / "artifacts",
        run_name="triton_tileir_add",
        body_phases=None,
    )
    assert (run.run_dir / "sass.json").is_file()
    assert (run.run_dir / "viewer.html").is_file()
    sass = json.loads((run.run_dir / "sass.json").read_text())
    assert sass["available"] is True
    assert any(fn.get("instrs") for fn in sass["functions"])
    _audit_strict(run.run_dir)
