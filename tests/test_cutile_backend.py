"""Tests for the cuTile backend (unit tests with mocks + offline real run)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from claudebolt import parse_passes
from claudebolt.backends import nvidia_tools
from claudebolt.backends.base import ClaudeboltError, Opts
from claudebolt.backends.cutile import (
    IR_LEVELS,
    LEVEL_EXT,
    CuTileBackend,
    DiscoveredCuTileKernel,
    _CUTILE_TRANSFORM_PASSES,
    build_shim_source,
    classify_levels,
    discover_kernels,
    dump_env,
    extract_cutile_stage,
    select_kernel,
)

FAKE_TILEIR = """\
module @vector_add {
  cuda_tile.module {
    cuda_tile.entry @vector_add(%a: !cuda_tile.ptr<f32>) {
      cuda_tile.return
    }
  }
}
"""

FAKE_CUTILE_STDERR = """\
// -----// IR Dump After EliminateAssignOps (eliminate-assign-ops) //----- //
(a_0: Tile[pointer[float32],()]):
$0: Token = make_token()
// -----// IR Dump After DeadCodeElimination (dead-code-elimination) //----- //
(a_0: Tile[pointer[float32],()]):
$0: Token = make_token()
$1: Tile[int32,()] = tile_bid(axis=0)
Dumping TILEIR bytecode to file: /tmp/bc/vector_add.script.ln14.abcdefgh.tileirbc
==== CuTile IR for vector_add==== 

(a_0: Tile[pointer[float32],()]):
$0: Token = make_token()
$1: Tile[int32,()] = tile_bid(axis=0)

Lowering
==== TILEIR ====

module @vector_add {}
"""

FAKE_DEBUG_LLVM_DUMP = """\
*** IR Dump Before Add __emutls_[vt]. variables (lower-emutls) ***
; ModuleID = 'LLVMDialectModule'
define internal i32 @__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE(ptr %0) {
  ret i32 0
}
"""

FAKE_CUTILE_VECTOR_ADD_SCRIPT = '''\
import os
import tempfile
import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    KernelSignature,
    export_kernel,
)


@ct.kernel
def vector_add(a, b, c):
    bid = ct.bid(0)
    # CLAUDEBOLT-BEGIN mainloop
    ta = ct.load(a, index=(bid,), shape=(16,))
    tb = ct.load(b, index=(bid,), shape=(16,))
    tc = ta + tb
    ct.store(c, index=(bid,), tile=tc)
    # CLAUDEBOLT-END mainloop


def _arr():
    return ArrayConstraint(
        dtype=ct.float32,
        ndim=1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=0,
        alias_groups=(),
        may_alias_internally=False,
        base_addr_divisible_by=16,
    )


if __name__ == "__main__":
    sigs = [
        KernelSignature(
            parameters=[_arr(), _arr(), _arr()],
            calling_convention=CallingConvention.cutile_python_v2(),
        )
    ]
    out = os.path.join(tempfile.gettempdir(), "claudebolt_test_vadd.cubin")
    export_kernel(vector_add, sigs, out, gpu_code="sm_100", output_format="cubin")
    print(f"compiled {out}")
'''


# --------------------------------------------------------------------------
# Import hygiene, environment, shim
# --------------------------------------------------------------------------


def test_no_forbidden_imports_at_module_load():
    code = (
        "import sys; "
        "import claudebolt.backends.cutile; "
        "bad = [m for m in ('cuda', 'cuda.tile', 'cutlass', 'triton') if m in sys.modules]; "
        "assert not bad, f'forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_dump_env_sets_all_required_vars(tmp_path):
    env = dump_env(tmp_path, base={"PATH": "/usr/bin"})
    assert env["CUDA_TILE_DUMP_TILEIR"] == str(tmp_path / "tileir")
    assert env["CUDA_TILE_DUMP_BYTECODE"] == str(tmp_path / "bc")
    assert env["CUDA_TILE_TEMP_DIR"] == str(tmp_path / "tmp")
    assert env["CUDA_TILE_LOGS"] == "CUTILEIR,TILEIR"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PATH"] == "/usr/bin"


def test_build_shim_source_is_valid_and_covers_all_passes():
    src = build_shim_source()
    ast.parse(src)
    for attr, pass_name, pass_arg in _CUTILE_TRANSFORM_PASSES:
        assert attr in src
        assert pass_name in src
        assert pass_arg in src


# --------------------------------------------------------------------------
# Classification & stage extraction
# --------------------------------------------------------------------------


def test_classify_levels_splits_cutile_tileir_llvm_mir():
    dump = (
        "// -----// IR Dump After EliminateAssignOps (eliminate-assign-ops) //----- //\n"
        "(a_0): make_token()\n"
        "// -----// IR Dump After DeadCodeElimination (dead-code-elimination) //----- //\n"
        "(a_0): make_token()\n"
        "// -----// IR Dump After LowerToTileIR (lower-to-tileir) //----- //\n"
        "module { cuda_tile.entry @k() {} }\n"
        "// -----// IR Dump After Canonicalizer (canonicalize) //----- //\n"
        "module { cuda_tile.entry @k() {} }\n"
        "*** IR Dump Before lower-emutls (lower-emutls) ***\n"
        "define void @__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE() { ret void }\n"
        "# *** IR Dump After MachineCSE (machine-cse) ***:\n"
        "name: foo\n"
    )
    entries = parse_passes.parse_dump(dump, fmt="mixed")
    classify_levels(entries)
    assert [e.level for e in entries] == [
        "cutile",
        "cutile",
        "tileir",
        "tileir",
        "llvm",
        "mir",
    ]


def test_extract_cutile_stage_selects_kernel_and_stops_at_marker():
    text = extract_cutile_stage(FAKE_CUTILE_STDERR, "vector_add")
    assert "(a_0: Tile[pointer[float32],()]):" in text
    assert "tile_bid(axis=0)" in text
    assert "Lowering" not in text
    assert "TILEIR" not in text


def test_extract_cutile_stage_handles_multiple_kernels():
    multi = (
        "==== CuTile IR for first_k==== \n\n(x): op1()\n\n"
        "==== CuTile IR for second_k==== \n\n(y): op2()\n\n"
        "Dumping TILEIR bytecode to file: foo.tileirbc\n"
    )
    assert "op2()" in extract_cutile_stage(multi, "second_k")
    assert "op1()" not in extract_cutile_stage(multi, "second_k")


# --------------------------------------------------------------------------
# Discovery & selection
# --------------------------------------------------------------------------


def test_discover_kernels_pairs_tileir_and_bc_with_different_random_suffixes(tmp_path):
    tdir = tmp_path / "tileir"
    bdir = tmp_path / "bc"
    tdir.mkdir()
    bdir.mkdir()
    (tdir / "vector_add.cutile_add.ln14.m_dg6rc5.tileir").write_text(FAKE_TILEIR)
    (bdir / "vector_add.cutile_add.ln14.y7iuxcz3.tileirbc").write_bytes(b"TILEBC\x00\x01")

    kernels = discover_kernels(tmp_path)
    assert len(kernels) == 1
    k = kernels[0]
    assert k.name == "vector_add"
    assert k.stem == "vector_add.cutile_add.ln14"
    assert k.tileir_path is not None and k.tileir_path.name.endswith(".tileir")
    assert k.bytecode_path is not None and k.bytecode_path.name.endswith(".tileirbc")


def test_select_kernel_single_multiple_and_errors(tmp_path):
    big_t = tmp_path / "big.tileir"
    small_t = tmp_path / "small.tileir"
    big_t.write_text("x" * 200)
    small_t.write_text("y" * 10)

    k_big = DiscoveredCuTileKernel(name="gemm_kernel", stem="gemm_kernel.s.ln1", tileir_path=big_t)
    k_small = DiscoveredCuTileKernel(name="vec_add", stem="vec_add.s.ln10", tileir_path=small_t)

    # Single kernel
    assert select_kernel([k_small]).name == "vec_add"
    # Multiple kernels default to largest
    assert select_kernel([k_small, k_big]).name == "gemm_kernel"
    # Exact match
    assert select_kernel([k_small, k_big], "vec_add").name == "vec_add"
    # Substring match
    assert select_kernel([k_small, k_big], "add").name == "vec_add"
    # Missing requested kernel
    with pytest.raises(ClaudeboltError, match="gemm_kernel.*vec_add"):
        select_kernel([k_small, k_big], "does_not_exist")
    # Empty list
    with pytest.raises(ClaudeboltError, match="compiled nothing"):
        select_kernel([])


# --------------------------------------------------------------------------
# Mocked end-to-end collect()
# --------------------------------------------------------------------------


def _fake_subprocess_run(cmd, cwd=None, env=None, capture_output=True, text=True, errors=None, timeout=None):
    tileir_dir = Path(env["CUDA_TILE_DUMP_TILEIR"])
    bc_dir = Path(env["CUDA_TILE_DUMP_BYTECODE"])
    tileir_dir.mkdir(parents=True, exist_ok=True)
    bc_dir.mkdir(parents=True, exist_ok=True)
    (tileir_dir / "vector_add.script.ln14.aaaaaaaa.tileir").write_text(FAKE_TILEIR)
    (bc_dir / "vector_add.script.ln14.bbbbbbbb.tileirbc").write_bytes(b"FAKEBC")
    return subprocess.CompletedProcess(cmd, 0, stdout="compiled ok\n", stderr=FAKE_CUTILE_STDERR)


def _fake_run_tileiras_remarks(bc_path, arch, out_cubin, **kwargs):
    Path(out_cubin).write_bytes(b"\x7fELFCUBIN")
    remarks = [{"pass": "tileir-opt", "name": "vectorized", "type": "Passed", "message": "ok"}]
    return 0, remarks, "$ tileiras --remarks=all\n# exit status 0", ""


def _fake_analyze_cubin(cubin_path, **kwargs):
    return (
        {"sass": "/*0000*/   EXIT ;\n"},
        {"vendor": "nvidia", "arch": "sm_100", "kernels": [{"name": "vector_add", "regs": 16}], "warnings": []},
        {"available": True, "target": "sm_100", "functions": [{"name": "vector_add"}]},
        {"nvdisasm": "13.5", "cuobjdump": "13.5"},
    )


def test_collect_mocked_end_to_end(tmp_path):
    script = tmp_path / "kernel.py"
    script.write_text("# CLAUDEBOLT-BEGIN mainloop\nx = 1\n# CLAUDEBOLT-END mainloop\n")
    backend = CuTileBackend()

    with (
        patch("claudebolt.backends.cutile.subprocess.run", side_effect=_fake_subprocess_run),
        patch.object(nvidia_tools, "run_tileiras_remarks", side_effect=_fake_run_tileiras_remarks) as m_rem,
        patch.object(nvidia_tools, "analyze_cubin", side_effect=_fake_analyze_cubin) as m_ana,
        patch.object(nvidia_tools, "find_nvidia_tool", return_value="/usr/local/cuda/bin/tileiras"),
        patch.object(nvidia_tools, "tool_version", return_value="13.5"),
        patch.object(nvidia_tools, "find_debug_tileiras", return_value="/usr/local/bin/tileiras-debug"),
        patch.object(nvidia_tools, "run_debug_tileiras") as m_dbg,
    ):
        dumps = backend.collect(Opts(source=script, arch="sm_100a"))

    assert dumps.backend == "cutile"
    assert dumps.ir_levels == IR_LEVELS
    assert dumps.level_ext == LEVEL_EXT
    assert dumps.pass_dump_format == "mixed"
    assert dumps.kernel_name == "vector_add"
    assert dumps.level_classifier is classify_levels
    assert dumps.stages["tileir"].strip() == FAKE_TILEIR.strip()
    assert "make_token()" in dumps.stages["cutile"]
    assert "EXIT" in dumps.stages["sass"]
    assert dumps.remarks == [{"pass": "tileir-opt", "name": "vectorized", "type": "Passed", "message": "ok"}]
    assert dumps.sass["available"] is True
    assert dumps.resources["kernels"][0]["regs"] == 16
    assert dumps.meta["arch"] == "sm_100"  # normalized from sm_100a
    assert dumps.meta["tileiras_debug_available"] is True

    # Prod tileiras called with lineinfo=True
    assert m_rem.call_count == 1
    assert m_rem.call_args.kwargs["lineinfo"] is True
    # analyze_cubin received source_regions from script
    regions = m_ana.call_args.kwargs["source_regions"]
    assert regions and regions[0]["name"] == "mainloop"
    # Debug tileiras MUST NOT run unless opted in
    assert m_dbg.call_count == 0

    entries = parse_passes.parse_dump(dumps.raw_pass_dump, fmt="mixed")
    classify_levels(entries)
    assert [e.level for e in entries] == ["cutile", "cutile", "tileir"]
    assert any(e.name == "LowerToTileIR" for e in entries)


def test_collect_mocked_debug_tileiras_opt_in(tmp_path):
    script = tmp_path / "kernel.py"
    script.write_text("print('hi')\n")
    backend = CuTileBackend()

    fake_dbg = {
        "available": True,
        "raw_dump": FAKE_DEBUG_LLVM_DUMP,
        "debug_version": "13.2",
        "scope": "host_callback_llvm",
        "verification": {"available": True, "ratio": 0.95},
    }

    with (
        patch("claudebolt.backends.cutile.subprocess.run", side_effect=_fake_subprocess_run),
        patch.object(nvidia_tools, "run_tileiras_remarks", side_effect=_fake_run_tileiras_remarks),
        patch.object(nvidia_tools, "analyze_cubin", side_effect=_fake_analyze_cubin),
        patch.object(nvidia_tools, "find_nvidia_tool", return_value="/usr/local/cuda/bin/tileiras"),
        patch.object(nvidia_tools, "tool_version", return_value="13.5"),
        patch.object(nvidia_tools, "find_debug_tileiras", return_value="/usr/local/bin/tileiras-debug"),
        patch.object(nvidia_tools, "run_debug_tileiras", return_value=fake_dbg) as m_dbg,
    ):
        dumps = backend.collect(
            Opts(source=script, arch="sm_100", backend_options={"debug_tileiras": True})
        )

    assert m_dbg.call_count == 1
    assert dumps.meta["tileiras_debug_scope"] == "host_callback_llvm"
    assert dumps.meta["tileiras_verification"]["ratio"] == 0.95
    assert "scope=host_callback_llvm" in dumps.compile_log

    entries = parse_passes.parse_dump(dumps.raw_pass_dump, fmt="mixed")
    classify_levels(entries)
    assert [e.level for e in entries] == ["cutile", "cutile", "tileir", "llvm"]


def test_collect_mocked_debug_tileiras_env_var_and_nonfatal_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDEBOLT_ENABLE_DEBUG_TILEIRAS", "1")
    script = tmp_path / "kernel.py"
    script.write_text("print('hi')\n")
    backend = CuTileBackend()

    fake_dbg = {
        "available": False,
        "reason": "debug tileiras (13.2) exited 2: invalid GPU architecture",
        "debug_version": "13.2",
    }

    with (
        patch("claudebolt.backends.cutile.subprocess.run", side_effect=_fake_subprocess_run),
        patch.object(nvidia_tools, "run_tileiras_remarks", side_effect=_fake_run_tileiras_remarks),
        patch.object(nvidia_tools, "analyze_cubin", side_effect=_fake_analyze_cubin),
        patch.object(nvidia_tools, "find_nvidia_tool", return_value="/usr/local/cuda/bin/tileiras"),
        patch.object(nvidia_tools, "tool_version", return_value="13.5"),
        patch.object(nvidia_tools, "find_debug_tileiras", return_value="/usr/local/bin/tileiras-debug"),
        patch.object(nvidia_tools, "run_debug_tileiras", return_value=fake_dbg) as m_dbg,
    ):
        dumps = backend.collect(Opts(source=script))

    assert m_dbg.call_count == 1
    assert dumps.meta["tileiras_verification"]["available"] is False
    assert dumps.meta["tileiras_debug_scope"] == "host_callback_llvm"
    assert "scope=host_callback_llvm" in dumps.compile_log
    assert "invalid GPU architecture" in dumps.compile_log
    assert dumps.sass["available"] is True


def test_collect_mocked_missing_source_and_nonzero_exit(tmp_path):
    backend = CuTileBackend()
    with pytest.raises(ClaudeboltError, match="source file not found"):
        backend.collect(Opts(source=tmp_path / "missing.py"))

    script = tmp_path / "bad.py"
    script.write_text("raise RuntimeError('boom')\n")
    fail = subprocess.CompletedProcess([sys.executable], 1, stdout="", stderr="RuntimeError: boom\n")
    with patch("claudebolt.backends.cutile.subprocess.run", return_value=fail):
        with pytest.raises(ClaudeboltError, match="exited with status 1"):
            backend.collect(Opts(source=script))


# --------------------------------------------------------------------------
# Real offline integration test (no GPU required)
# --------------------------------------------------------------------------


def test_collect_real_cutile_vector_add_offline(tmp_path):
    backend = CuTileBackend()
    if not backend.available():
        pytest.skip("cuda.tile not installed in this environment")

    script = tmp_path / "vadd_cutile.py"
    script.write_text(FAKE_CUTILE_VECTOR_ADD_SCRIPT)

    dumps = backend.collect(Opts(source=script, arch="sm_100"))

    assert dumps.backend == "cutile"
    assert dumps.kernel_name == "vector_add"
    assert dumps.stages.get("cutile", "").strip()
    assert dumps.stages.get("tileir", "").strip()
    assert dumps.stages.get("sass", "").strip()
    assert isinstance(dumps.remarks, list)
    assert dumps.sass is not None and dumps.sass.get("available") is True
    assert dumps.resources.get("kernels")
    assert "LowerToTileIR (lower-to-tileir)" in dumps.raw_pass_dump
    assert "tileiras_debug_available" in dumps.meta
    assert "tileiras_verification" not in dumps.meta  # opt-in only

    entries = parse_passes.parse_dump(dumps.raw_pass_dump, fmt="mixed")
    classify_levels(entries)
    levels = {e.level for e in entries}
    assert "cutile" in levels
    assert "tileir" in levels
