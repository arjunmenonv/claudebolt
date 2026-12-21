"""Triton backend tests.

None of these need Triton installed.  That is the point of the design: the
backend talks to Triton across a subprocess and a cache directory, so both
sides of that boundary can be faked - a stub script stands in for the kernel,
and a hand-built directory stands in for the cache Triton would have left.

The fixtures copy the *real* shapes observed from Triton 3.6 on gfx1201,
including the ``('tt.func' operation: @add_kernel)`` scope note and the fact
that a Triton run emits MLIR and LLVM markers into the same stream.
"""

from __future__ import annotations

import json

import pytest

from claudebolt import parse_passes
from claudebolt.backends.base import ClaudeboltError, Opts
from claudebolt.backends.triton import (
    CachedKernel,
    TritonBackend,
    TritonTileIrBackend,
    build_resources,
    classify_levels,
    discover_kernels,
    dump_env,
    select_kernel,
)

# Real Triton marker spellings: Before-only, with a trailing scope note.
MLIR_DUMP = """\
// -----// IR Dump Before Inliner (inline) ('builtin.module' operation) //----- //
module { tt.func @add_kernel() { tt.return } }
// -----// IR Dump Before Canonicalizer (canonicalize) ('tt.func' operation: @add_kernel) //----- //
module { tt.func @add_kernel() { tt.return } }
// -----// IR Dump Before ConvertTritonToTritonGPU (convert-triton-to-tritongpu) ('builtin.module' operation) //----- //
module { tt.func @add_kernel() { tt.return } }
// -----// IR Dump Before TritonGPUCoalesce (tritongpu-coalesce) ('builtin.module' operation) //----- //
#blocked = #ttg.blocked<{sizePerThread = [1]}>
module { tt.func @add_kernel() { tt.return } }
// -----// IR Dump Before ConvertIndexToLLVMPass (convert-index-to-llvm) ('builtin.module' operation) //----- //
module { tt.func @add_kernel() { tt.return } }
// -----// IR Dump Before ConvertTritonAMDGPUToLLVM (convert-triton-amdgpu-to-llvm) ('builtin.module' operation) //----- //
module { llvm.func @add_kernel() { llvm.return } }
"""

# What LLVM_IR_ENABLE_DUMP appends once the MLIR pipeline has finished.
LLVM_DUMP = """\
; *** IR Dump After Annotation2MetadataPass on [module] ***
define void @add_kernel() { ret void }
; *** IR Dump After InferFunctionAttrsPass on [module] ***
define void @add_kernel() { ret void }
"""

MIXED_DUMP = MLIR_DUMP + LLVM_DUMP

AMDGCN = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
add_kernel:
\tv_mov_b32 v0, 0
\ts_endpgm
\t.amdgpu_metadata
---
amdhsa.target: amdgcn-amd-amdhsa--gfx1201
amdhsa.kernels:
  - .name: add_kernel
    .symbol: add_kernel.kd
    .vgpr_count: 18
    .sgpr_count: 14
    .group_segment_fixed_size: 0
    .vgpr_spill_count: 0
    .max_flat_workgroup_size: 128
...
\t.end_amdgpu_metadata
"""

METADATA = {
    "name": "add_kernel",
    "num_warps": 4,
    "num_stages": 2,
    "num_ctas": 1,
    "shared": 0,
    "warp_size": 32,
    "target": {"backend": "hip", "arch": "gfx1201", "warp_size": 32},
}


@pytest.fixture
def cache(tmp_path):
    """A directory shaped like the one Triton leaves behind."""
    d = tmp_path / "cache" / "a1b2c3"
    d.mkdir(parents=True)
    (d / "add_kernel.ttir").write_text("module { tt.func @add_kernel() { tt.return } }\n")
    (d / "add_kernel.ttgir").write_text("module { tt.func @add_kernel() { tt.return } }\n")
    (d / "add_kernel.llir").write_text("define void @add_kernel() { ret void }\n")
    (d / "add_kernel.amdgcn").write_text(AMDGCN)
    (d / "add_kernel.json").write_text(json.dumps(METADATA))
    (d / "add_kernel.hsaco").write_bytes(b"\x7fELF")
    (d / "__grp__add_kernel.json").write_text('{"child_paths": {}}')
    return tmp_path / "cache"


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def test_dump_env_enables_the_pass_dump(tmp_path):
    env = dump_env(tmp_path, base={"PATH": "/usr/bin"})
    assert env["MLIR_ENABLE_DUMP"] == "1"
    assert env["TRITON_CACHE_DIR"] == str(tmp_path)
    assert env["PATH"] == "/usr/bin"  # the caller's environment survives


def test_dump_env_defeats_the_compilation_cache(tmp_path):
    """A warm cache yields a successful run and an empty pass timeline."""
    assert dump_env(tmp_path, base={})["TRITON_ALWAYS_COMPILE"] == "1"


def test_dump_env_keeps_line_info(tmp_path):
    """Without #loc info the Source and Correlate tabs have nothing to show."""
    assert dump_env(tmp_path, base={})["TRITON_DISABLE_LINE_INFO"] == "0"


# --------------------------------------------------------------------------
# Reading the cache
# --------------------------------------------------------------------------


def test_discover_kernels_groups_every_stage(cache):
    (k,) = discover_kernels(cache)
    assert k.name == "add_kernel"
    assert set(k.stages) == {"ttir", "ttgir", "llir", "amdgcn"}
    assert k.metadata["num_warps"] == 4


def test_discover_kernels_ignores_the_group_index(cache):
    """`__grp__<name>.json` is a cache index, not a kernel."""
    assert [k.name for k in discover_kernels(cache)] == ["add_kernel"]


def test_discover_kernels_survives_corrupt_metadata(cache):
    (cache / "a1b2c3" / "add_kernel.json").write_text("{not json")
    (k,) = discover_kernels(cache)
    assert k.stages and k.metadata == {}


def test_discover_kernels_skips_launcher_shared_objects(cache):
    """The cache also holds compiled launchers, which are not kernels."""
    (cache / "a1b2c3" / "__triton_launcher.cpython-312.so").write_bytes(b"\x7fELF")
    assert [k.name for k in discover_kernels(cache)] == ["add_kernel"]


def test_discover_kernels_on_a_missing_cache(tmp_path):
    assert discover_kernels(tmp_path / "nope") == []


def test_select_kernel_prefers_the_requested_name():
    a = CachedKernel("a", {"ttir": "x" * 100})
    b = CachedKernel("b", {"ttir": "y"})
    assert select_kernel([a, b], "b").name == "b"


def test_select_kernel_defaults_to_the_largest():
    a = CachedKernel("a", {"ttir": "x" * 100})
    b = CachedKernel("b", {"ttir": "y"})
    assert select_kernel([a, b]).name == "a"


def test_select_kernel_names_what_it_found():
    kernels = [CachedKernel("a", {"ttir": "x"}), CachedKernel("b", {"ttir": "y"})]
    with pytest.raises(ClaudeboltError, match="found: a, b"):
        select_kernel(kernels, "zz")


def test_select_kernel_explains_an_empty_cache():
    with pytest.raises(ClaudeboltError, match="compiled nothing"):
        select_kernel([])


# --------------------------------------------------------------------------
# IR level classification
# --------------------------------------------------------------------------


def levels_for(dump: str, fmt: str = "mlir") -> list[str]:
    entries = parse_passes.parse_dump(dump, fmt=fmt)
    classify_levels(entries)
    return [e.level for e in entries]


def test_classify_levels_walks_the_dialect_boundaries():
    assert levels_for(MLIR_DUMP) == ["ttir", "ttir", "ttgir", "ttgir", "ttgir", "llir"]


def test_classify_levels_labels_a_conversion_by_its_output():
    """`ConvertTritonToTritonGPU` emits ttgir, so it is the first ttgir entry."""
    entries = parse_passes.parse_dump(MLIR_DUMP, fmt="mlir")
    classify_levels(entries)
    conv = next(e for e in entries if e.name == "ConvertTritonToTritonGPU")
    assert conv.level == "ttgir"


def test_convert_index_to_llvm_is_not_the_llir_boundary():
    """It runs mid-ttgir; the real boundary is convert-triton-amdgpu-to-llvm.

    A regex loose enough to match `*-to-llvm` moves the boundary two passes too
    early and mislabels the tail of the ttgir pipeline.
    """
    entries = parse_passes.parse_dump(MLIR_DUMP, fmt="mlir")
    classify_levels(entries)
    idx = next(e for e in entries if e.name == "ConvertIndexToLLVMPass")
    assert idx.level == "ttgir"


def test_classify_levels_never_goes_backwards():
    order = ["ttir", "ttgir", "llir"]
    seen = [order.index(lv) for lv in levels_for(MLIR_DUMP)]
    assert seen == sorted(seen)


def test_classify_levels_leaves_the_llvm_half_alone():
    """Only the MLIR markers are ours to label; LLVM's keep llvm/mir."""
    entries = parse_passes.parse_dump(MIXED_DUMP, fmt="mixed")
    classify_levels(entries)
    llvm_side = [e for e in entries if e.dialect == "llvm"]
    assert llvm_side and all(e.level == "llvm" for e in llvm_side)


# --------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------


def test_resources_come_from_the_assembly_on_amd(cache):
    (k,) = discover_kernels(cache)
    res = build_resources(k)
    assert res["arch"] == "gfx1201"
    assert res["kernels"][0]["vgpr"] == 18
    assert res["kernels"][0]["sgpr"] == 14


def test_resources_merge_in_triton_only_facts(cache):
    """num_warps/num_stages appear nowhere in the assembly."""
    (k,) = discover_kernels(cache)
    res = build_resources(k)
    assert res["triton"]["num_warps"] == 4
    assert res["triton"]["num_stages"] == 2


def test_occupancy_uses_the_triton_launch_geometry(cache):
    """4 warps x 32 lanes = 128 threads; occupancy is meaningless without it."""
    (k,) = discover_kernels(cache)
    res = build_resources(k)
    assert res["kernels"][0]["occupancy"]["block_threads"] == 128


def test_resources_without_assembly_fall_back_to_metadata():
    meta = dict(METADATA, n_regs=18, n_spills=0)
    k = CachedKernel("k", {"ttir": "module {}"}, meta)
    res = build_resources(k)
    assert res["kernels"][0]["vgpr"] == 18
    assert res["triton"]["num_warps"] == 4


# --------------------------------------------------------------------------
# Running a script
# --------------------------------------------------------------------------

STUB = '''
import json, os, sys
from pathlib import Path

cache = Path(os.environ["TRITON_CACHE_DIR"]) / "hash0"
cache.mkdir(parents=True, exist_ok=True)
(cache / "add_kernel.ttir").write_text("module {{ tt.func @add_kernel() {{ tt.return }} }}")
(cache / "add_kernel.llir").write_text("define void @add_kernel() {{ ret void }}")
(cache / "add_kernel.amdgcn").write_text({amdgcn!r})
(cache / "add_kernel.json").write_text({meta!r})
sys.stderr.write({dump!r})
print("ran")
'''


@pytest.fixture
def stub_script(tmp_path):
    p = tmp_path / "kernel.py"
    p.write_text(STUB.format(amdgcn=AMDGCN, meta=json.dumps(METADATA), dump=MIXED_DUMP))
    return p


@pytest.fixture
def stub_dumps(stub_script):
    return TritonBackend().collect(Opts(source=stub_script, timeout=120))


def test_collect_captures_the_pass_dump(stub_dumps):
    assert "IR Dump Before" in stub_dumps.raw_pass_dump
    assert stub_dumps.pass_dump_format == "mixed"


def test_collect_names_the_kernel(stub_dumps):
    assert stub_dumps.kernel_name == "add_kernel"


def test_collect_maps_stages_onto_the_shared_slots(stub_dumps):
    """`s` and `ll` are the slots resources and correlation already understand."""
    assert stub_dumps.stages["s"].startswith("\t.amdgcn_target")
    assert "define void @add_kernel" in stub_dumps.stages["ll"]
    assert "tt.func" in stub_dumps.stages["ttir"]


def test_collect_reports_resources(stub_dumps):
    assert stub_dumps.resources["kernels"][0]["vgpr"] == 18
    assert stub_dumps.resources["triton"]["num_warps"] == 4


def test_collect_records_the_source_for_correlation(stub_dumps, stub_script):
    assert stub_dumps.meta["base_dir"] == str(stub_script.parent)


def test_collect_runs_from_a_relative_path(tmp_path, monkeypatch, stub_script):
    """The child's cwd is the script's directory, so the path must be absolute."""
    monkeypatch.chdir(stub_script.parent)
    dumps = TritonBackend().collect(Opts(source=stub_script.name, timeout=120))
    assert dumps.kernel_name == "add_kernel"


def test_collect_reports_a_failing_script(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; sys.exit(2)")
    with pytest.raises(ClaudeboltError, match="status 2"):
        TritonBackend().collect(Opts(source=bad, timeout=120))


def test_collect_reports_a_script_that_compiles_nothing(tmp_path):
    quiet = tmp_path / "quiet.py"
    quiet.write_text("print('no kernels here')")
    with pytest.raises(ClaudeboltError, match="compiled nothing"):
        TritonBackend().collect(Opts(source=quiet, timeout=120))


def test_collect_rejects_a_missing_source(tmp_path):
    with pytest.raises(ClaudeboltError, match="not found"):
        TritonBackend().collect(Opts(source=tmp_path / "ghost.py"))


# --------------------------------------------------------------------------
# Working without Triton
# --------------------------------------------------------------------------


def test_analysis_does_not_import_triton():
    """Artifacts collected on a GPU box must open where DSLs are absent.

    The backend registry is lazy for exactly this reason; an eager import in
    `claudebolt.backends` would make the viewer unusable off the GPU host.
    """
    import subprocess
    import sys

    probe = (
        "import sys; "
        "import claudebolt.viewer, claudebolt.web, claudebolt.collect, claudebolt.backends, "
        "claudebolt.sass, claudebolt.resources, claudebolt.debuginfo, claudebolt.parse_passes; "
        "from claudebolt.backends import backend_names; "
        "assert 'triton' not in sys.modules, sorted(m for m in sys.modules if 'triton' in m); "
        "assert 'cuda' not in sys.modules, sorted(m for m in sys.modules if 'cuda' in m); "
        "assert 'cuda.tile' not in sys.modules, sorted(m for m in sys.modules if 'cuda' in m); "
        "assert 'cutlass' not in sys.modules, sorted(m for m in sys.modules if 'cutlass' in m); "
        "names = backend_names(); "
        "assert {'hip', 'triton', 'triton-tileir', 'cutile', 'cute'} <= set(names), names"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_backend_registry_lists_triton():
    from claudebolt.backends import backend_names

    assert set(backend_names()) == {"hip", "triton", "triton-tileir", "cutile", "cute"}


def test_collect_cleans_up_its_cache(stub_dumps):
    """The private cache is temporary; leaving it behind would leak GBs."""
    import glob
    import tempfile

    leftover = glob.glob(f"{tempfile.gettempdir()}/claudebolt-triton-*")
    assert leftover == []


# --------------------------------------------------------------------------
# NVIDIA & TileIR Triton
# --------------------------------------------------------------------------


def test_classify_levels_on_real_tileir_fixture():
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "triton_tileir_dump.txt"
    entries = parse_passes.parse_dump(fixture.read_text(), fmt="mlir")
    classify_levels(entries)
    levels = [e.level for e in entries]
    assert set(levels) == {"ttir", "tileir"}

    # Monotonic: never goes back from tileir to ttir
    order = ["ttir", "tileir"]
    indices = [order.index(lv) for lv in levels]
    assert indices == sorted(indices)

    conv_idx = next(i for i, e in enumerate(entries) if e.name == "ConvertTritonToCudaTile")
    assert entries[conv_idx].level == "tileir"
    assert all(e.level == "tileir" for e in entries[conv_idx:])
    rewrite_idx = next(i for i, e in enumerate(entries) if e.name == "RewriteAssumeWithCudaTile")
    assert entries[rewrite_idx].level == "tileir"
    assert all(e.level == "ttir" for e in entries[:rewrite_idx])


def test_tileir_backend_env_and_metadata(tmp_path):
    backend = TritonTileIrBackend()
    assert backend.name == "triton-tileir"
    assert backend.ir_levels == ["ttir", "tileir"]
    assert backend.pass_dump_format == "mlir"
    assert backend.level_ext == {"ttir": "mlir", "tileir": "mlir"}

    env = backend._env(tmp_path)
    assert env["ENABLE_TILE"] == "1"
    assert env["MLIR_ENABLE_DUMP"] == "1"
    assert env["TRITON_ALWAYS_COMPILE"] == "1"
    assert env["TRITON_DISABLE_LINE_INFO"] == "0"
    assert env["TRITON_CACHE_DIR"] == str(tmp_path)


def test_discover_kernels_captures_cubin_and_bytecode(tmp_path):
    d = tmp_path / "cache" / "tile0"
    d.mkdir(parents=True)
    (d / "vec_add.ttir").write_text("module { tt.func @vec_add() { tt.return } }\n")
    (d / "vec_add.tileir").write_text("cuda_tile.module @m {}\n")
    (d / "vec_add.cubin").write_bytes(b"\x7fELF\x02\x01\xff\xfe")
    (d / "vec_add.bytecode").write_bytes(b"\x7fTILEIR\x00\xff\xfe")
    (d / "vec_add.json").write_text(
        json.dumps(
            {
                "name": "vec_add",
                "num_warps": 4,
                "num_stages": 1,
                "warp_size": 32,
                "target": {"backend": "cuda", "arch": 100, "warp_size": 32},
            }
        )
    )
    (d / "__triton_launcher.cpython-312.so").write_bytes(b"\x7fELF")

    kernels = discover_kernels(tmp_path / "cache")
    assert len(kernels) == 1
    k = kernels[0]
    assert k.name == "vec_add"
    assert set(k.stages) == {"ttir", "tileir"}
    assert "bytecode" not in k.stages
    assert "cubin" not in k.stages
    assert k.cubin_path == d / "vec_add.cubin"
    assert k.bytecode_path == d / "vec_add.bytecode"
    assert select_kernel(kernels).name == "vec_add"


def test_discover_kernels_selects_cubin_only_kernel(tmp_path):
    d = tmp_path / "cache" / "only_cubin"
    d.mkdir(parents=True)
    (d / "k_only.cubin").write_bytes(b"\x7fELF")
    kernels = discover_kernels(tmp_path / "cache")
    assert [k.name for k in kernels] == ["k_only"]
    assert kernels[0].cubin_path == d / "k_only.cubin"


def test_nvidia_ptx_triton_keeps_ptx_separate_from_s(tmp_path, monkeypatch):
    import subprocess

    from claudebolt.backends import nvidia_tools

    script = tmp_path / "nv_kernel.py"
    script.write_text("# CLAUDEBOLT-BEGIN hot\npass\n# CLAUDEBOLT-END\n")
    cubin = tmp_path / "add_nv.cubin"
    cubin.write_bytes(b"\x7fELF")

    calls = {}

    def fake_analyze(cubin_path, **kwargs):
        calls["cubin_path"] = cubin_path
        calls.update(kwargs)
        return (
            {"sass": "/*0000*/ NOP ;", "ptx": ".version 8.0\n"},
            {"vendor": "nvidia", "arch": "sm_100", "kernels": []},
            {"available": True, "functions": []},
            {"nvdisasm": "13.0"},
        )

    monkeypatch.setattr(nvidia_tools, "analyze_cubin", fake_analyze)

    meta = {
        "name": "add_nv",
        "num_warps": 4,
        "num_stages": 2,
        "warp_size": 32,
        "target": {"backend": "cuda", "arch": 100, "warp_size": 32},
    }
    k = CachedKernel(
        name="add_nv",
        stages={"ttir": "module {}", "ptx": ".version 8.0\n"},
        metadata=meta,
        cubin_path=cubin,
    )
    proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=MLIR_DUMP)
    dumps = TritonBackend()._build_dumps(
        k, [k], proc, "log\n", Opts(source=script, arch="sm_100"), script
    )
    assert dumps.stages["ptx"] == ".version 8.0\n"
    assert "s" not in dumps.stages
    assert dumps.stages["sass"] == "/*0000*/ NOP ;"
    assert dumps.resources["vendor"] == "nvidia"
    assert dumps.resources["triton"]["num_warps"] == 4
    assert dumps.ir_levels == ["ttir", "ttgir", "llir", "llvm", "mir"]
    assert dumps.sass == {"available": True, "functions": []}
    assert dumps.meta["tool_versions"] == {"nvdisasm": "13.0"}
    assert calls["block_threads"] == 128
    assert calls["source_regions"]


def test_tileir_backend_runs_remarks_and_debug_verification(tmp_path, monkeypatch):
    import subprocess

    from claudebolt.backends import nvidia_tools

    script = tmp_path / "tile_kernel.py"
    script.write_text("pass\n")
    cubin = tmp_path / "k.cubin"
    cubin.write_bytes(b"\x7fELF")
    bc = tmp_path / "k.bytecode"
    bc.write_bytes(b"\x7fTILEIR")

    monkeypatch.setattr(
        nvidia_tools,
        "analyze_cubin",
        lambda *a, **kw: (
            {"sass": "/*0000*/ NOP ;"},
            {"vendor": "nvidia", "arch": "sm_100", "kernels": []},
            {"available": True, "functions": []},
            {"nvdisasm": "13.0"},
        ),
    )
    monkeypatch.setattr(nvidia_tools, "find_nvidia_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        nvidia_tools,
        "run_tileiras_remarks",
        lambda *a, **kw: (0, [{"pass": "sched", "type": "Passed"}], "$ tileiras ...", ""),
    )

    k = CachedKernel(
        name="k",
        stages={"ttir": "module {}", "tileir": "cuda_tile.module @m {}"},
        metadata={"num_warps": 4, "warp_size": 32},
        cubin_path=cubin,
        bytecode_path=bc,
    )
    proc = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
    opts = Opts(source=script, arch="sm_100a")
    dumps = TritonTileIrBackend()._build_dumps(k, [k], proc, "log\n", opts, script)
    assert dumps.backend == "triton-tileir"
    assert dumps.ir_levels == ["ttir", "tileir"]
    assert dumps.stages["tileir"] == "cuda_tile.module @m {}"
    assert dumps.stages["sass"] == "/*0000*/ NOP ;"
    assert dumps.remarks == [{"pass": "sched", "type": "Passed"}]


def test_discover_kernels_disambiguates_hash_dirs_without_cubin(tmp_path):
    from claudebolt.backends.triton import discover_kernels

    d1 = tmp_path / "aaaa1111aaaa"
    d2 = tmp_path / "bbbb2222bbbb"
    d1.mkdir()
    d2.mkdir()
    (d1 / "matmul.ttir").write_text("module { // v1 }")
    (d2 / "matmul.ttir").write_text("module { // v2 }")
    found = discover_kernels(tmp_path)
    assert len(found) == 2
    assert {k.stages["ttir"] for k in found} == {"module { // v1 }", "module { // v2 }"}

