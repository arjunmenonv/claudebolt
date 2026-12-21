"""Unit tests for `claudebolt.parse_passes` (DESIGN.md §10.3, M2)."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from claudebolt import parse_passes as pp
from claudebolt.backends.base import ClaudeboltError


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------


def test_splits_on_llvm_after_marker(print_after_all_small):
    n_markers = print_after_all_small.count("*** IR Dump After")
    entries = pp.parse_dump(print_after_all_small, fmt="llvm")
    assert n_markers == 5
    assert len(entries) == n_markers
    assert [e.phase for e in entries] == ["After"] * n_markers
    assert entries[0].name == "SROAPass"
    assert entries[0].scope == "tiny_add"
    assert entries[-1].name == "AMDGPUPrintfRuntimeBindingPass"
    assert entries[-1].scope == "[module]"
    assert all(e.content.strip() for e in entries)


def test_new_and_legacy_pm_markers(print_after_all_mixed_pm):
    entries = pp.parse_dump(print_after_all_mixed_pm, fmt="llvm")
    names = [e.name for e in entries]
    assert names == [
        "Loop-Closed SSA Form Pass",
        "DummyCGSCCPass",
        "AMDGPU DAG->DAG Pattern Instruction Selection",
    ]
    # legacy PM appends the pass-arg spelling in parentheses
    assert [e.arg for e in entries] == ["lcssa", "DummyCGSCCPass", "amdgpu-isel"]
    # the '#' spelling is a machine-function pass -> the `mir` IR level
    assert [e.level for e in entries] == ["llvm", "llvm", "mir"]


def test_marker_sharing_a_line_with_ir_keeps_the_ir(print_after_all_mixed_pm):
    """LLVM sometimes prints the first IR line on the marker line itself."""
    entries = pp.parse_dump(print_after_all_mixed_pm, fmt="llvm")
    dummy = next(e for e in entries if e.name == "DummyCGSCCPass")
    assert dummy.content.startswith("; Function Attrs:")


def test_auto_format_detection(print_after_all_small):
    assert pp.detect_format(print_after_all_small) == "llvm"
    mlir = "// -----// IR Dump Before Inliner (inline) //----- //\nmodule {}\n"
    assert pp.detect_format(mlir) == "mlir"


def test_mlir_marker_format():
    text = (
        "// -----// IR Dump Before Inliner (inline) //----- //\n"
        "module { tt.func @k() { tt.return } }\n"
        "// -----// IR Dump Before Canonicalizer (canonicalize) //----- //\n"
        "module { tt.func @k() { tt.return } }\n"
    )
    entries = pp.parse_dump(text, fmt="mlir")
    assert [e.name for e in entries] == ["Inliner", "Canonicalizer"]
    assert [e.arg for e in entries] == ["inline", "canonicalize"]


# --------------------------------------------------------------------------
# Mixed MLIR + LLVM dumps (what a Triton compile emits)
# --------------------------------------------------------------------------

# Triton runs an MLIR pipeline and then LLVM's, into the same stderr.  The two
# disagree about markers: MLIR prints Before-only, LLVM prints After.
MIXED = (
    "// -----// IR Dump Before Inliner (inline) ('builtin.module' operation) //----- //\n"
    "module { tt.func @k() { tt.return } }\n"
    "// -----// IR Dump Before Canonicalizer (canonicalize) "
    "('tt.func' operation: @k) //----- //\n"
    "module { tt.func @k() { tt.return } }\n"
    "; *** IR Dump After Annotation2MetadataPass on [module] ***\n"
    "define void @k() { ret void }\n"
    "; *** IR Dump After InferFunctionAttrsPass on [module] ***\n"
    "define void @k() { ret void }\n"
)


def test_detect_format_spots_a_mixed_dump():
    assert pp.detect_format(MIXED) == "mixed"


def test_mixed_dump_parses_both_dialects():
    entries = pp.parse_dump(MIXED, fmt="mixed")
    assert [e.dialect for e in entries] == ["mlir", "mlir", "llvm", "llvm"]


def test_mixed_dump_keeps_the_mlir_half():
    """LLVM's `After` markers must not suppress MLIR's `Before`-only ones.

    Pairing Before/After across the whole dump drops every MLIR pass, which
    silently costs the entire Triton pipeline.
    """
    entries = pp.build_pass_list(pp.parse_dump(MIXED, fmt="mixed"))
    assert [e.name for e in entries] == [
        "Inliner",
        "Canonicalizer",
        "Annotation2MetadataPass",
        "InferFunctionAttrsPass",
    ]


def test_mixed_dump_numbering_is_continuous():
    entries = pp.build_pass_list(pp.parse_dump(MIXED, fmt="mixed"))
    assert [e.order for e in entries] == [1, 2, 3, 4]


def test_mlir_scope_note_is_split_out_of_the_name():
    """Newer MLIR appends the operation the pass ran on.

    Left in place it lands in every filename and stops pass names matching.
    """
    entries = pp.parse_dump(MIXED, fmt="mixed")
    assert entries[0].name == "Inliner"
    assert entries[0].scope == "builtin.module"
    assert entries[1].name == "Canonicalizer"
    assert entries[1].arg == "canonicalize"
    assert entries[1].scope == "@k"


def test_unknown_format_is_rejected():
    with pytest.raises(ClaudeboltError, match="unknown pass-dump format"):
        pp.parse_dump(MIXED, fmt="wat")


# --------------------------------------------------------------------------
# Ordering / numbering / table
# --------------------------------------------------------------------------


def test_pass_ordering_and_numbering(tmp_path, print_after_all_small):
    entries = pp.split_dump(print_after_all_small, tmp_path, kernel_name="tiny_add")
    assert [e.order for e in entries] == [1, 2, 3, 4, 5]

    written = sorted(p.name for p in tmp_path.glob("[0-9][0-9][0-9]_*"))
    assert written == sorted(e.filename for e in entries)
    assert written[0].startswith("001_llvm_SROAPass")

    table = (tmp_path / "COMPILER_PASSES.txt").read_text()
    for e in entries:
        assert e.filename in table
        assert e.name in table
    # the table lists passes in order
    positions = [table.index(e.filename) for e in entries]
    assert positions == sorted(positions)


def test_changed_vs_unchanged_flag(print_after_all_small):
    entries = pp.build_pass_list(pp.parse_dump(print_after_all_small, fmt="llvm"))
    flags = {e.name: e.changed for e in entries}
    # SROA is the first emitted pass -> no baseline -> reported as changed
    assert flags["SROAPass"] is True
    # EarlyCSE really does rewrite this kernel's IR
    assert flags["EarlyCSEPass"] is True
    # ...and these two leave it byte-identical
    assert flags["CallSiteSplittingPass"] is False
    assert flags["OpenMPOptPass"] is False
    assert sum(1 for v in flags.values() if not v) >= 1
    assert sum(1 for v in flags.values() if v) >= 1


def test_before_after_pairing_marks_unchanged():
    text = (
        "; *** IR Dump Before FooPass on k ***\n"
        "define void @k() { ret void }\n"
        "; *** IR Dump After FooPass on k ***\n"
        "define void @k() { ret void }\n"
        "; *** IR Dump Before BarPass on k ***\n"
        "define void @k() { ret void }\n"
        "; *** IR Dump After BarPass on k ***\n"
        "define void @k() { unreachable }\n"
    )
    entries = pp.build_pass_list(pp.parse_dump(text, fmt="llvm"))
    assert [(e.name, e.changed) for e in entries] == [("FooPass", False), ("BarPass", True)]


def test_before_only_dump_infers_after_content():
    """MLIR's default is Before-only: pass i's result is pass i+1's input."""
    text = (
        "// -----// IR Dump Before A (a) //----- //\n"
        "v0\n"
        "// -----// IR Dump Before B (b) //----- //\n"
        "v1\n"
        "// -----// IR Dump Before C (c) //----- //\n"
        "v1\n"
    )
    entries = pp.build_pass_list(pp.parse_dump(text, fmt="mlir"))
    assert [e.name for e in entries] == ["A", "B", "C"]
    assert [e.content for e in entries] == ["v1", "v1", "v1"]
    assert [e.changed for e in entries] == [True, False, False]


# --------------------------------------------------------------------------
# File contents
# --------------------------------------------------------------------------


def test_pass_name_and_stage_header(tmp_path, print_after_all_small):
    entries = pp.split_dump(print_after_all_small, tmp_path)
    body = (tmp_path / entries[1].filename).read_text()
    head = body.split("\n")
    assert head[0] == f"// Pass: {entries[1].name}"
    assert "// Phase: After" in head
    assert f"// Stage: {entries[1].level}" in head
    assert f"// Order: {entries[1].order}" in head
    assert any(h.startswith("// Changed:") for h in head)
    assert any(h.startswith("// =====") for h in head)
    # the IR body survives intact after the header separator
    sep = body.index("// =====")
    assert entries[1].content.strip() in body[sep:]


def test_filenames_are_sanitized(print_after_all_mixed_pm):
    entries = pp.build_pass_list(pp.parse_dump(print_after_all_mixed_pm, fmt="llvm"))
    names = [pp.pass_filename(e) for e in entries]
    assert names[2] == "003_mir_AMDGPU_DAG-_DAG_Pattern_Instruction_Selection.mir"
    for n in names:
        assert re.fullmatch(r"\d{3}_[a-z]+_[A-Za-z0-9_\-]+\.\w+", n), n


def test_level_extension_is_backend_supplied(tmp_path, print_after_all_small):
    entries = pp.split_dump(print_after_all_small, tmp_path, level_ext={"llvm": "myir"})
    assert all(e.filename.endswith(".myir") for e in entries)


# --------------------------------------------------------------------------
# Error handling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n\n", "no markers at all\njust some text\n"])
def test_malformed_dump_no_crash(text):
    with pytest.raises(ClaudeboltError):
        pp.parse_dump(text)


def test_truncated_dump_still_yields_the_partial_pass():
    text = "; *** IR Dump After FooPass on k ***\ndefine void @k() {\n"
    entries = pp.parse_dump(text, fmt="llvm")
    assert len(entries) == 1
    assert entries[0].name == "FooPass"


def test_cli_reports_clear_error_without_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.txt"
    bad.write_text("nothing to see here\n")
    rc = pp.main([str(bad), str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_cli_missing_file(tmp_path, capsys):
    rc = pp.main([str(tmp_path / "nope.txt"), str(tmp_path / "out")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_module_run_as_script_has_no_traceback(tmp_path):
    """Belt and braces: the process exits non-zero with a one-line message."""
    bad = tmp_path / "bad.txt"
    bad.write_text("nothing\n")
    proc = subprocess.run(
        [sys.executable, "-m", "claudebolt.parse_passes", str(bad), str(tmp_path / "o")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr


# --------------------------------------------------------------------------
# -filter-print-funcs scoping (§7.2)
# --------------------------------------------------------------------------


def test_filter_print_funcs_scope(module_scope_dump):
    """Module-scope printing shows every function; filtering keeps only one."""
    entries = pp.parse_dump(module_scope_dump, fmt="llvm")
    assert all("@alpha" in e.content and "@beta" in e.content for e in entries)

    filtered = pp.build_pass_list(pp.parse_dump(module_scope_dump, fmt="llvm"), filter_func="alpha")
    for e in filtered:
        assert e.content.count("\ndefine ") + e.content.startswith("define ") == 1
        assert "@alpha" in e.content
        assert "@beta(" not in e.content
        # module header lines are retained so the result still reads as IR
        assert "target triple" in e.content


PHASE_DUMP = (
    "; *** IR Dump After ForceFunctionAttrsPass on k ***\n"      # frontend
    "define void @k() {\n  ret void\n}\n"
    "; *** IR Dump After InstCombinePass on k ***\n"             # middle
    "define void @k() {\n  unreachable\n}\n"
    "; *** IR Dump After AMDGPUFoldOperands on k ***\n"          # target-ir
    "define void @k() {\n  ret i32 0\n}\n"
)


def test_body_phases_skips_unwanted_bodies(tmp_path):
    """Frontend/middle-end IR is most of the bytes and none of the answers."""
    entries = pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=["target-ir"])
    written = sorted(p.name for p in tmp_path.glob("[0-9][0-9][0-9]_*"))
    assert written == ["003_llvm_AMDGPUFoldOperands.ll"]
    assert [e.filename for e in entries] == ["", "", "003_llvm_AMDGPUFoldOperands.ll"]


def test_body_phases_still_lists_every_pass(tmp_path):
    """The record of what ran must stay complete even when bodies are dropped."""
    pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=["target-ir"])
    table = (tmp_path / "COMPILER_PASSES.txt").read_text()
    assert "Total passes: 3" in table
    for name in ("ForceFunctionAttrsPass", "InstCombinePass", "AMDGPUFoldOperands"):
        assert name in table
    assert table.count("(body not saved)") == 2


def test_body_phases_keeps_the_original_numbering(tmp_path):
    """Orders must not be renumbered, or the table and filenames disagree."""
    entries = pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=["target-ir"])
    assert [e.order for e in entries] == [1, 2, 3]


def test_body_phases_none_keeps_everything(tmp_path):
    pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=None)
    assert len(list(tmp_path.glob("[0-9][0-9][0-9]_*"))) == 3
    assert "(body not saved)" not in (tmp_path / "COMPILER_PASSES.txt").read_text()


def test_body_phases_drops_content_from_the_entries(tmp_path):
    """The bodies should not linger in memory either; a real dump is ~300 MB."""
    entries = pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=["target-ir"])
    assert entries[0].content == "" and entries[1].content == ""
    assert entries[2].content.strip()


def test_changed_flags_predate_the_body_drop(tmp_path):
    """`changed` compares against the true predecessor, not the saved one."""
    entries = pp.split_dump(PHASE_DUMP, tmp_path, fmt="llvm", body_phases=["target-ir"])
    assert [e.changed for e in entries] == [True, True, True]


MODULE_WITH_DEBUG = """; ModuleID = 'k.hip.cpp'
target triple = "amdgcn-amd-amdhsa"

define void @wanted() !dbg !6 {
  %1 = add i32 1, 2, !dbg !9
  ret void
}

define void @other() !dbg !20 {
  ret void, !dbg !21
}

!llvm.module.flags = !{!0}
!1 = !DIFile(filename: "k.hip.cpp", directory: "/src")
!6 = distinct !DISubprogram(name: "wanted", file: !1, line: 3, unit: !2)
!9 = !DILocation(line: 4, column: 7, scope: !6)
!20 = distinct !DISubprogram(name: "other", file: !1, line: 9, unit: !2)
!21 = !DILocation(line: 10, column: 3, scope: !20)
"""


def test_filter_module_keeps_referenced_debug_metadata():
    """Without the metadata table the kept `!dbg !9` would dangle and the
    source view would have nothing to resolve."""
    out = pp.filter_module_to_function(MODULE_WITH_DEBUG, "wanted")
    assert "!9 = !DILocation(line: 4" in out
    assert "!6 = distinct !DISubprogram(name: \"wanted\"" in out
    assert '!1 = !DIFile(filename: "k.hip.cpp"' in out


def test_filter_module_drops_other_functions_metadata():
    """Carrying every instantiation's metadata would undo the filtering."""
    out = pp.filter_module_to_function(MODULE_WITH_DEBUG, "wanted")
    assert "!21 = !DILocation(line: 10" not in out
    assert '!20 = distinct !DISubprogram(name: "other"' not in out


def test_filtered_module_debug_info_round_trips():
    """The filtered text must still resolve through `debuginfo`."""
    from claudebolt import debuginfo

    out = pp.filter_module_to_function(MODULE_WITH_DEBUG, "wanted")
    locs = debuginfo.parse_ir_locations(out)
    assert locs[9] == {"line": 4, "col": 7, "inlined_at": None, "file": "/src/k.hip.cpp"}


def test_collect_metadata_closure_is_transitive():
    lines = [
        "!1 = !DIFile(filename: \"a.c\", directory: \"/s\")",
        "!2 = distinct !DISubprogram(file: !1)",
        "!3 = !DILocation(line: 1, scope: !2)",
        "!4 = !DILocation(line: 9, scope: !2)",
    ]
    got = pp.collect_metadata_closure(lines, ["  ret void, !dbg !3"])
    assert got == [lines[0], lines[1], lines[2]]


def test_collect_metadata_closure_tolerates_dangling_refs():
    assert pp.collect_metadata_closure([], ["  ret void, !dbg !77"]) == []


def test_collect_metadata_closure_handles_self_reference():
    """`!0 = !{!0}` style cycles must not spin forever."""
    lines = ["!0 = distinct !{!0, !1}", "!1 = !{!0}"]
    assert pp.collect_metadata_closure(lines, ["x !0"]) == lines


def test_filter_module_to_function_is_a_noop_when_absent():
    text = "define void @other() {\n  ret void\n}\n"
    assert pp.filter_module_to_function(text, "missing") == text


def test_default_level_ext_includes_nvidia_levels():
    assert pp.DEFAULT_LEVEL_EXT["cutile"] == "cutile"
    for level in ("cute", "cute_nvgpu", "nvvm", "nv_tileaa", "nv_tileas"):
        assert pp.DEFAULT_LEVEL_EXT[level] == "mlir"


def test_parses_triton_tileir_dump_fixture():
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "triton_tileir_dump.txt"
    text = fixture.read_text()
    assert pp.detect_format(text) == "mlir"
    entries = pp.parse_dump(text, fmt="mlir")
    assert len(entries) == 19
    assert all(e.dialect == "mlir" for e in entries)
    assert any(e.name == "ConvertTritonToCudaTile" for e in entries)
    assert any(e.scope == "@add_kernel" for e in entries)


def test_parses_tileiras_llvm_dump_fixture():
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "tileiras_print_before_all.txt"
    text = fixture.read_text()
    assert pp.detect_format(text) == "llvm"
    entries = pp.parse_dump(text, fmt="llvm")
    assert len(entries) == 4
    assert [e.arg for e in entries] == [
        "lower-emutls",
        "pre-isel-intrinsic-lowering",
        "expand-large-div-rem",
        "expand-fp",
    ]
    assert all(e.level == "llvm" and e.phase == "Before" for e in entries)
