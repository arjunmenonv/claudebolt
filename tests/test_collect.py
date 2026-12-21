"""Artifact-layout tests for `claudebolt.collect` (DESIGN.md §10.3, M1)."""

from __future__ import annotations

import json

import pytest

from claudebolt import collect
from claudebolt.backends.base import Backend, ClaudeboltError, Opts, RawDumps

SMALL_LLVM_DUMP = (
    "; *** IR Dump After AlphaPass on k ***\n"
    "define void @k() {\n  ret void\n}\n"
    "; *** IR Dump After BetaPass on k ***\n"
    "define void @k() {\n  unreachable\n}\n"
)

SMALL_MLIR_DUMP = (
    "// -----// IR Dump Before ConvertTritonToTritonGPU (convert-to-ttgpuir) //----- //\n"
    "module { tt.func @k() { tt.return } }\n"
    "// -----// IR Dump Before Coalesce (ttgir-coalesce) //----- //\n"
    'module { tt.func @k() { "ttg.x"() : () -> () } }\n'
    "// -----// IR Dump Before ConvertTritonGPUToLLVM (convert-triton-gpu-to-llvm) //----- //\n"
    'module { tt.func @k() { "ttg.x"() : () -> () } }\n'
)


class FakeBackend(Backend):
    """A backend that returns canned `RawDumps` — no toolchain involved."""

    name = "fake"
    ir_levels = ["llvm", "mir"]
    pass_dump_format = "llvm"
    level_ext = {"llvm": "ll", "mir": "mir"}

    def __init__(self, dumps: RawDumps | None = None):
        self._dumps = dumps

    def collect(self, opts: Opts) -> RawDumps:
        if self._dumps is not None:
            return self._dumps
        return RawDumps(
            backend=self.name,
            ir_levels=list(self.ir_levels),
            kernel_name="k",
            pass_dump_format=self.pass_dump_format,
            level_ext=dict(self.level_ext),
            raw_pass_dump=SMALL_LLVM_DUMP,
            compile_log="$ hipcc ...\n",
            stages={"ll": "define void @k()\n", "s": "k:\n  s_endpgm\n", "disasm": "0: s_endpgm\n"},
            resources={"arch": "gfx1201", "kernels": [{"name": "k", "vgpr": 8}]},
            mca={"available": True, "summary": {"total_cycles": 10}},
        )


class TritonishBackend(FakeBackend):
    """Advertises four MLIR levels — proves the layout is backend-agnostic."""

    name = "tritonish"
    ir_levels = ["ttir", "ttgir", "llir"]
    pass_dump_format = "mlir"
    level_ext = {"ttir": "mlir", "ttgir": "mlir", "llir": "mlir"}

    def collect(self, opts: Opts) -> RawDumps:
        return RawDumps(
            backend=self.name,
            ir_levels=list(self.ir_levels),
            kernel_name="tk",
            pass_dump_format="mlir",
            level_ext=dict(self.level_ext),
            raw_pass_dump=SMALL_MLIR_DUMP,
            stages={"ttir": "module {}\n", "ptx": ".version 8.0\n"},
        )


@pytest.fixture
def opts(tmp_path):
    src = tmp_path / "k.cpp"
    src.write_text("__global__ void k() {}\n")
    return Opts(source=src)


# --------------------------------------------------------------------------


def test_writes_source_index_from_stage_debug_info(tmp_path, opts):
    """`sources.json` and the copies under `sources/` back the viewer's Source tab."""
    src = tmp_path / "k.hip.cpp"
    src.write_text("int a;\nint b;\nint c;\n")
    dumps = FakeBackend().collect(opts)
    dumps.stages["s"] = f'\t.file\t1 "{src}"\n\t.loc\t1 2 1\n\tv_mov_b32 v0, 0\n\ts_endpgm\n'

    root = tmp_path / "artifacts"
    collect.run(FakeBackend(dumps), opts, artifacts_root=root, run_name="run1", body_phases=None)

    index = json.loads((root / "run1" / "sources.json").read_text())
    entry = index["files"][0]
    assert entry["path"] == str(src)
    assert index["asm_counts"] == {f"{src}:2": 2}
    assert (root / "run1" / "sources" / entry["artifact"]).read_text() == src.read_text()


def test_source_index_empty_without_debug_info(tmp_path, opts):
    """A build without -g must still produce a well-formed index, not an error."""
    root = tmp_path / "artifacts"
    collect.run(FakeBackend(), opts, artifacts_root=root, run_name="run1", body_phases=None)
    index = json.loads((root / "run1" / "sources.json").read_text())
    assert index == {"files": [], "asm_counts": {}}
    assert not (root / "run1" / "sources").exists()


def test_default_saves_only_hardware_phase_bodies(tmp_path, opts):
    """`AlphaPass`/`BetaPass` classify as middle-end, so no IR is written for
    them - but the run still records that they ran."""
    root = tmp_path / "artifacts"
    collect.run(FakeBackend(), opts, artifacts_root=root, run_name="run1", make_viewer=False)

    run_dir = root / "run1"
    assert list(run_dir.glob("[0-9][0-9][0-9]_*")) == []
    table = (run_dir / "COMPILER_PASSES.txt").read_text()
    assert "Total passes: 2" in table
    assert "AlphaPass" in table and "BetaPass" in table
    assert table.count("(body not saved)") == 2


def test_writes_expected_layout(tmp_path, opts):
    root = tmp_path / "artifacts"
    result = collect.run(FakeBackend(), opts, artifacts_root=root, run_name="run1",
        body_phases=None,)

    run_dir = root / "run1"
    for expected in (
        "raw_pass_dump.txt",
        "compile_log.txt",
        "COMPILER_PASSES.txt",
        "resources.json",
        "sources.json",
        "run.json",
        "stage_final.ll",
        "stage_final.s",
        "stage_final.disasm",
        "viewer.html",
    ):
        assert (run_dir / expected).is_file(), expected

    pass_files = sorted(p.name for p in run_dir.glob("[0-9][0-9][0-9]_*"))
    assert pass_files == ["001_llvm_AlphaPass.ll", "002_llvm_BetaPass.ll"]
    assert len(result.passes) == 2
    assert result.stages == ["ll", "s", "disasm"]

    assert (run_dir / "raw_pass_dump.txt").read_text() == SMALL_LLVM_DUMP
    assert json.loads((run_dir / "resources.json").read_text())["arch"] == "gfx1201"
    assert json.loads((run_dir / "mca.json").read_text())["available"] is True

    run = json.loads((run_dir / "run.json").read_text())
    assert run["backend"] == "fake"
    assert run["ir_levels"] == ["llvm", "mir"]
    assert run["n_passes"] == 2


def test_latest_symlink_updates(tmp_path, opts):
    root = tmp_path / "artifacts"
    collect.run(FakeBackend(), opts, artifacts_root=root, run_name="run1", make_viewer=False,
        body_phases=None,)
    assert (root / "latest").is_symlink()
    assert (root / "latest").readlink().name == "run1"

    collect.run(FakeBackend(), opts, artifacts_root=root, run_name="run2", make_viewer=False,
        body_phases=None,)
    assert (root / "latest").readlink().name == "run2"
    # the link is relative so the HTTP server (rooted at artifacts/) can follow it
    assert not (root / "latest").readlink().is_absolute()
    # the older run survives untouched
    assert (root / "run1" / "COMPILER_PASSES.txt").is_file()
    assert (root / "latest" / "run.json").is_file()


def test_latest_refuses_to_clobber_a_real_directory(tmp_path, opts):
    root = tmp_path / "artifacts"
    (root / "latest").mkdir(parents=True)
    with pytest.raises(ClaudeboltError, match="not a symlink"):
        collect.run(FakeBackend(), opts, artifacts_root=root, make_viewer=False, body_phases=None)


def test_backend_agnostic(tmp_path, opts):
    """The same collect.py drives a 2-level LLVM backend and a 3-level MLIR one."""
    root = tmp_path / "artifacts"
    hip = collect.run(FakeBackend(), opts, artifacts_root=root, run_name="hip", make_viewer=False,
        body_phases=None,)
    tri = collect.run(
        TritonishBackend(), opts, artifacts_root=root, run_name="tri", make_viewer=False,
            body_phases=None,
    )

    assert [p.filename for p in hip.passes] == ["001_llvm_AlphaPass.ll", "002_llvm_BetaPass.ll"]
    assert [p.filename for p in tri.passes] == [
        "001_mlir_ConvertTritonToTritonGPU.mlir",
        "002_mlir_Coalesce.mlir",
        "003_mlir_ConvertTritonGPUToLLVM.mlir",
    ]
    assert json.loads((root / "tri" / "run.json").read_text())["ir_levels"] == [
        "ttir",
        "ttgir",
        "llir",
    ]
    assert (root / "tri" / "stage_final.ttir").is_file()
    assert (root / "tri" / "stage_final.ptx").is_file()
    assert tri.stages == ["ttir", "ptx"]


def test_timestamped_run_name_by_default(tmp_path, opts):
    root = tmp_path / "artifacts"
    result = collect.run(FakeBackend(), opts, artifacts_root=root, make_viewer=False,
        body_phases=None,)
    assert result.run_dir.name.startswith("k_")
    assert len(result.run_dir.name) > len("k_")


def test_empty_pass_dump_is_not_fatal(tmp_path, opts):
    dumps = RawDumps(backend="fake", ir_levels=["llvm"], kernel_name="k", stages={"s": "x\n"})
    result = collect.write_artifacts(dumps, tmp_path / "a", run_name="r", make_viewer=False)
    assert result.passes == []
    assert "no per-pass dump" in (result.run_dir / "COMPILER_PASSES.txt").read_text()


def test_unparseable_pass_dump_is_reported_not_raised(tmp_path):
    dumps = RawDumps(
        backend="fake", ir_levels=["llvm"], kernel_name="k", raw_pass_dump="garbage\nlines\n"
    )
    result = collect.write_artifacts(dumps, tmp_path / "a", run_name="r", make_viewer=False)
    assert result.passes == []
    assert "no passes parsed" in (result.run_dir / "COMPILER_PASSES.txt").read_text()


def test_load_run_roundtrip(tmp_path, opts):
    root = tmp_path / "artifacts"
    result = collect.run(FakeBackend(), opts, artifacts_root=root, make_viewer=False,
        body_phases=None,)
    data = collect.load_run(result.run_dir)
    assert data["backend"] == "fake"
    assert data["resources"]["arch"] == "gfx1201"
    assert data["mca"]["available"] is True

    with pytest.raises(ClaudeboltError, match="not a claudebolt run directory"):
        collect.load_run(tmp_path)


def test_resolve_artifacts_root(tmp_path, monkeypatch):
    assert collect.resolve_artifacts_root(tmp_path / "x") == tmp_path / "x"
    monkeypatch.setenv("CLAUDEBOLT_ARTIFACTS", str(tmp_path / "env"))
    assert collect.resolve_artifacts_root() == tmp_path / "env"
    monkeypatch.delenv("CLAUDEBOLT_ARTIFACTS")
    assert collect.resolve_artifacts_root().name == "artifacts"


def test_writes_and_loads_sass_and_remarks(tmp_path, opts):
    dumps = FakeBackend().collect(opts)
    dumps.sass = {"arch": "sm_100", "kernels": [{"name": "k", "n_insns": 4}]}
    dumps.remarks = [{"pass": "tileir-sched", "message": "ok"}]
    root = tmp_path / "artifacts"
    result = collect.run(
        FakeBackend(dumps), opts, artifacts_root=root, run_name="nv", make_viewer=False,
        body_phases=None,
    )
    assert (result.run_dir / "sass.json").is_file()
    assert (result.run_dir / "remarks.json").is_file()
    data = collect.load_run(result.run_dir)
    assert data["sass"] == dumps.sass
    assert data["remarks"] == dumps.remarks


def test_stage_labels_and_order_include_nvidia_stages():
    for ext in ("cutile", "cute", "nv_tileaa", "nv_tileas", "tileir", "ptx", "sass"):
        assert ext in collect.STAGE_LABELS
    assert collect.STAGE_ORDER == [
        "ttir",
        "cutile",
        "cute",
        "tileir",
        "nv_tileaa",
        "nv_tileas",
        "ttgir",
        "llir",
        "ll",
        "s",
        "ptx",
        "sass",
        "disasm",
        "mca",
    ]
