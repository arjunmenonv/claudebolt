"""Tests for the CUTLASS CuTe-DSL backend (`claudebolt.backends.cute_dsl`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from claudebolt import parse_passes
from claudebolt.backends import nvidia_tools
from claudebolt.backends.base import ClaudeboltError, Opts
from claudebolt.backends.cute_dsl import (
    CuteArtifact,
    CuteDslBackend,
    _pass_arg_and_name,
    _split_mlir_pipeline,
    build_launcher_script,
    classify_levels,
    discover_artifacts,
    dump_env,
    select_artifact,
)

FIXTURES = Path(__file__).parent / "fixtures"

SAMPLE_PASS_DUMP = """\
// -----// IR Dump Before CuTeInitial (cute-initial) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After CuteRemoveStaticArgs (cute-remove-static-args) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After CuteExpandOps (cute-expand-ops) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After NvgpuOptimization (nvgpu-optimization) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After ConvertCuteTypesInScfOps (convert-cute-types-in-scf-ops) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After ConvertCuteToCore (convert-cute-to-core) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After NvvmAttachTarget (nvvm-attach-target) //----- //
module { func.func @k_dot() { return } }
// -----// IR Dump After ConvertArithToLlvm (convert-arith-to-llvm) //----- //
module { func.func @k_dot() { return } }
"""

REAL_CUTE_4X_DUMP = """\
// -----// IR Dump After CuteRemoveStaticArgs (cute-remove-static-args) //----- //
module {}
// -----// IR Dump After NvgpuOptimization (nvgpu-optimization) //----- //
module {}
// -----// IR Dump After ConvertCuteToCore (convert-cute-to-core) //----- //
module {}
// -----// IR Dump After CudaComputeTarget (cuda-compute-target) //----- //
module {}
// -----// IR Dump After OneShotConvertToLlvm (one-shot-convert-to-llvm) //----- //
module {}
"""


# --------------------------------------------------------------------------
# Pipeline splitting & naming
# --------------------------------------------------------------------------


def test_split_mlir_pipeline_handles_nested_braces_and_parens():
    raw = (
        "builtin.module("
        "canonicalize{max-iterations=3}, "
        "func.func(cse,licm), "
        "nvvm-attach-target{chip=sm_100a}"
        ")"
    )
    assert _split_mlir_pipeline(raw) == [
        "canonicalize{max-iterations=3}",
        "func.func(cse,licm)",
        "nvvm-attach-target{chip=sm_100a}",
    ]


def test_split_mlir_pipeline_handles_multiple_wrappers_and_quotes():
    raw = 'gpu.module(a{x="1,2"}),cute-expand-ops{flag=false},gpu.module(b)'
    assert _split_mlir_pipeline(raw) == [
        'gpu.module(a{x="1,2"})',
        "cute-expand-ops{flag=false}",
        "gpu.module(b)",
    ]


def test_split_mlir_pipeline_preserves_top_level_group_when_outer_is_not_module():
    raw = "builtin.module(canonicalize),builtin.module(cse)"
    assert _split_mlir_pipeline(raw) == [
        "builtin.module(canonicalize)",
        "builtin.module(cse)",
    ]


def test_pass_arg_and_name_unwraps_nested_op_anchor():
    arg, pretty = _pass_arg_and_name("gpu.module(cuda-compute-target{chip=sm_100a opt-level=3})")
    assert arg == "cuda-compute-target"
    assert pretty == "CudaComputeTarget"


# --------------------------------------------------------------------------
# Level classification
# --------------------------------------------------------------------------


def test_classify_levels_splits_cute_nvgpu_nvvm():
    entries = parse_passes.parse_dump(SAMPLE_PASS_DUMP, fmt="mlir")
    classify_levels(entries)
    assert [e.level for e in entries] == [
        "cute",
        "cute",
        "cute",
        "cute_nvgpu",
        "cute_nvgpu",
        "cute_nvgpu",
        "nvvm",
        "nvvm",
    ]


def test_classify_levels_handles_cute_4x_pipeline_names():
    entries = parse_passes.parse_dump(REAL_CUTE_4X_DUMP, fmt="mlir")
    classify_levels(entries)
    assert [e.level for e in entries] == [
        "cute",
        "cute_nvgpu",
        "cute_nvgpu",
        "nvvm",
        "nvvm",
    ]


def test_classify_levels_does_not_regress_from_nvvm():
    dump = """\
// -----// IR Dump After NvvmAttachTarget (nvvm-attach-target) //----- //
module {}
// -----// IR Dump After NvgpuOptimization (nvgpu-optimization) //----- //
module {}
"""
    entries = parse_passes.parse_dump(dump, fmt="mlir")
    classify_levels(entries)
    assert [e.level for e in entries] == ["nvvm", "nvvm"]


# --------------------------------------------------------------------------
# Environment & launcher
# --------------------------------------------------------------------------


def test_dump_env_sets_required_cute_vars(tmp_path):
    dump_dir = tmp_path / "dump"
    cache_dir = tmp_path / "cache"
    env = dump_env(dump_dir, cache_dir, arch="sm_100", base={"PATH": "/usr/bin"})
    assert env["CUTE_DSL_NO_CACHE"] == "1"
    assert env["CUTE_DSL_LINEINFO"] == "1"
    assert env["CUTE_DSL_KEEP"] == "ir,ir-debug,ptx,cubin"
    assert env["CUTE_DSL_ARCH"] == "sm_100"
    assert dump_env(dump_dir, cache_dir, arch="sm_100a", base={"PATH": "/usr/bin"})["CUTE_DSL_ARCH"] == "sm_100a"
    assert env["CUTE_DSL_DUMP_DIR"] == str(dump_dir)
    assert env["CUTE_DSL_CACHE_DIR"] == str(cache_dir)
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PATH"] == "/usr/bin"


def test_dump_env_defaults_arch_to_sm_100a(tmp_path):
    env = dump_env(tmp_path / "d", tmp_path / "c", base={})
    assert env["CUTE_DSL_ARCH"] == "sm_100a"


def test_build_launcher_script_compiles_as_valid_python(tmp_path):
    src = build_launcher_script(tmp_path / "kernel.py", ["--flag"], run_passes=True)
    compile(src, "<launcher>", "exec")
    assert "_split_mlir_pipeline" in src
    assert "Compiler.compile" in src


# --------------------------------------------------------------------------
# Artifact discovery & selection
# --------------------------------------------------------------------------


def test_discover_artifacts_groups_clean_mlir_ptx_cubin(tmp_path):
    stem = "cutlass_dot_fn_FakeTensor"
    (tmp_path / f"cute_dsl_{stem}.mlir").write_text("module { raw }")
    (tmp_path / f"cute_dsl_{stem}_clean.mlir").write_text("module { clean }")
    (tmp_path / f"{stem}.sm_100a.ptx").write_text(".version 8.7\n")
    (tmp_path / f"{stem}.sm_100a.cubin").write_bytes(b"\x7fELF" + b"\x00" * 64)

    arts = discover_artifacts(tmp_path)
    assert len(arts) == 1
    art = arts[0]
    assert art.name == stem
    assert art.preferred_mlir == tmp_path / f"cute_dsl_{stem}.mlir"
    assert art.ptx == tmp_path / f"{stem}.sm_100a.ptx"
    assert art.cubin == tmp_path / f"{stem}.sm_100a.cubin"


def test_select_artifact_matches_substring_and_errors_clearly(tmp_path):
    a = CuteArtifact(name="cutlass_gemm_fn")
    b = CuteArtifact(name="cutlass_dot_fn")
    assert select_artifact([a, b], "dot_fn").name == "cutlass_dot_fn"
    with pytest.raises(ClaudeboltError, match="cutlass_dot_fn"):
        select_artifact([a, b], "missing")
    with pytest.raises(ClaudeboltError, match="dumped no"):
        select_artifact([])


# --------------------------------------------------------------------------
# Mocked collect()
# --------------------------------------------------------------------------


def test_mocked_collect_returns_expected_raw_dumps(tmp_path, monkeypatch):
    script = tmp_path / "k_mock.py"
    script.write_text(
        "# CLAUDEBOLT-BEGIN mainloop\n"
        "acc = acc + 1.0\n"
        "# CLAUDEBOLT-END mainloop\n"
    )

    stem = "cutlass_k_mock_sig"

    def fake_run(cmd, cwd=None, env=None, capture_output=True, text=True, errors=None, timeout=None):
        dump_dir = Path(env["CUTE_DSL_DUMP_DIR"])
        (dump_dir / f"cute_dsl_{stem}.mlir").write_text("module { raw }\n")
        (dump_dir / f"cute_dsl_{stem}_clean.mlir").write_text("module { clean }\n")
        (dump_dir / f"{stem}.sm_100a.ptx").write_text(".version 8.7\n.target sm_100a\n")
        (dump_dir / f"{stem}.sm_100a.cubin").write_bytes(b"\x7fELF" + b"\x00" * 128)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="compiled ok\n",
            stderr=SAMPLE_PASS_DUMP + "[claudebolt] stopped clone pass dump before cuda-to-binary\n",
        )

    fake_resources = {
        "vendor": "nvidia",
        "arch": "sm_100a",
        "primary": "kernel_cutlass_k_mock_0",
        "kernels": [{"name": "kernel_cutlass_k_mock_0", "vgpr": 24}],
        "warnings": [],
    }
    fake_sass = {
        "available": True,
        "target": "sm_100a",
        "functions": [{"name": "kernel_cutlass_k_mock_0", "instructions": []}],
    }
    captured_kwargs: dict = {}

    def fake_analyze_cubin(cubin_path, **kwargs):
        captured_kwargs.update(kwargs)
        return (
            {"sass": "/*0000*/ NOP ;\n", "ptx": kwargs["ptx_text"]},
            fake_resources,
            fake_sass,
            {"nvdisasm": "13.1"},
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(nvidia_tools, "analyze_cubin", fake_analyze_cubin)

    backend = CuteDslBackend()
    dumps = backend.collect(Opts(source=script, arch="sm_100", run_disasm=True))

    assert dumps.backend == "cute"
    assert dumps.ir_levels == ["cute", "cute_nvgpu", "nvvm"]
    assert dumps.pass_dump_format == "mlir"
    assert dumps.level_ext == {"cute": "mlir", "cute_nvgpu": "mlir", "nvvm": "mlir"}
    assert dumps.kernel_name == "kernel_cutlass_k_mock_0"
    assert dumps.stages["cute"] == "module { raw }\n"
    assert ".target sm_100a" in dumps.stages["ptx"]
    assert "NOP" in dumps.stages["sass"]
    assert dumps.resources == fake_resources
    assert dumps.sass == fake_sass
    assert dumps.level_classifier is classify_levels
    assert dumps.meta["arch"] == "sm_100"
    assert dumps.meta["tool_versions"] == {"nvdisasm": "13.1"}
    assert any(r["name"] == "mainloop" for r in captured_kwargs["source_regions"])
    assert "stopped clone pass dump" in dumps.compile_log


def test_collect_raises_when_script_fails_with_no_dumps(tmp_path, monkeypatch):
    script = tmp_path / "bad.py"
    script.write_text("raise RuntimeError('boom')\n")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="RuntimeError: boom\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ClaudeboltError, match="exited with status 1"):
        CuteDslBackend().collect(Opts(source=script))


# --------------------------------------------------------------------------
# Real end-to-end test inside torch-ngc2611 (skipped if cutlass unavailable)
# --------------------------------------------------------------------------


def test_real_cute_loop_fixture_end_to_end():
    backend = CuteDslBackend()
    if not backend.available():
        pytest.skip("cutlass.cute is not available in this Python environment")

    fixture = FIXTURES / "cute_loop_fixture.py"
    dumps = backend.collect(Opts(source=fixture, arch="sm_100a", run_disasm=True))

    assert dumps.backend == "cute"
    assert "cute" in dumps.stages
    assert "ptx" in dumps.stages
    assert "sass" in dumps.stages
    assert dumps.sass is not None and dumps.sass.get("available") is True
    assert dumps.resources.get("kernels"), "expected cuobjdump resource data"

    entries = parse_passes.parse_dump(dumps.raw_pass_dump, fmt=dumps.pass_dump_format)
    classify_levels(entries)
    levels = {e.level for e in entries}
    assert len(entries) >= 10, f"expected multi-pass MLIR dump, got {len(entries)}"
    assert "cute" in levels
    assert "nvvm" in levels

    regions = dumps.meta.get("source_regions", [])
    assert any(r["name"] == "mainloop" for r in regions)
