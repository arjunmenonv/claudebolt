"""Tests for `claudebolt.debuginfo`.

The fixtures are real ``hipcc -gline-tables-only`` output for a four-line
elementwise kernel (``tests/fixtures/debug_lines.hip.cpp``), so the expected
line numbers below can be read straight off the source.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claudebolt import debuginfo as D

FIXTURES = Path(__file__).parent / "fixtures"
SOURCE_NAME = "/tmp/dbg/t.hip.cpp"
HEADER_NAME = "/opt/rocm/include/hip/amd_detail/amd_hip_runtime.h"


@pytest.fixture
def ir() -> str:
    return (FIXTURES / "debug_lines.ll").read_text()


@pytest.fixture
def asm() -> str:
    return (FIXTURES / "debug_lines.s").read_text()


# --------------------------------------------------------------------------
# LLVM IR
# --------------------------------------------------------------------------


def test_parse_ir_locations_resolves_scope_to_file(ir):
    locs = D.parse_ir_locations(ir)
    assert locs, "fixture should carry !DILocation metadata"
    files = {loc["file"] for loc in locs.values()}
    assert SOURCE_NAME in files
    assert HEADER_NAME in files


def test_parse_ir_locations_reads_line_and_column():
    text = "\n".join(
        [
            '!1 = !DIFile(filename: "k.hip.cpp", directory: "/src")',
            "!2 = distinct !DISubprogram(name: \"k\", file: !1, line: 3)",
            "!3 = !DILocation(line: 7, column: 14, scope: !2)",
        ]
    )
    assert D.parse_ir_locations(text)[3] == {
        "line": 7,
        "col": 14,
        "inlined_at": None,
        "file": "/src/k.hip.cpp",
    }


def test_parse_ir_locations_walks_lexical_block_to_file():
    """A DILocation's scope is usually a block, not the subprogram itself."""
    text = "\n".join(
        [
            '!1 = !DIFile(filename: "k.hip.cpp", directory: "/src")',
            "!5 = distinct !DILexicalBlock(scope: !2, file: !1, line: 4, column: 9)",
            "!6 = !DILocation(line: 5, column: 3, scope: !5)",
        ]
    )
    assert D.parse_ir_locations(text)[6]["file"] == "/src/k.hip.cpp"


def test_parse_ir_locations_keeps_inlined_at(ir):
    """Header locations are inlined; the chain is what maps them back to user code."""
    locs = D.parse_ir_locations(ir)
    inlined = [loc for loc in locs.values() if loc["file"] == HEADER_NAME]
    assert inlined and all(loc["inlined_at"] is not None for loc in inlined)


def test_parse_ir_locations_absolute_difile_without_directory():
    text = '!9 = !DIFile(filename: "/abs/h.h", directory: "")\n' + (
        "!8 = distinct !DISubprogram(file: !9)\n!7 = !DILocation(line: 2, scope: !8)"
    )
    assert D.parse_ir_locations(text)[7]["file"] == "/abs/h.h"


def test_parse_ir_locations_unresolvable_scope_keeps_line():
    """A dangling scope must not drop the entry: the line alone is still useful."""
    loc = D.parse_ir_locations("!4 = !DILocation(line: 11, column: 2, scope: !99)")[4]
    assert (loc["line"], loc["file"]) == (11, "")


def test_parse_ir_locations_ignores_non_metadata_lines():
    assert D.parse_ir_locations("define void @k() {\n  ret void\n}\n") == {}


def test_annotate_ir_lines_maps_instructions_to_source(ir):
    """The fixture's arithmetic must land on the lines that wrote it."""
    seen = {
        (a["line"], text.strip().split(" ")[2] if len(text.split(" ")) > 2 else "")
        for text, a in zip(ir.split("\n"), D.annotate_ir_lines(ir))
        if a and a["file"] == SOURCE_NAME
    }
    lines = {ln for ln, _ in seen}
    assert {3, 4, 7}.issubset(lines)  # index calc, the `if`, and the add


def test_annotate_ir_lines_is_positional(ir):
    assert len(D.annotate_ir_lines(ir)) == len(ir.split("\n"))


def test_annotate_ir_lines_none_without_dbg():
    assert D.annotate_ir_lines("  %1 = add i32 1, 2\n") == [None, None]


# --------------------------------------------------------------------------
# Machine IR
# --------------------------------------------------------------------------

MIR_INLINED = (
    "  %0:sreg_64 = COPY %4:sgpr_64(p4), debug-location !21; "
    "/opt/rocm/include/hip/amd_detail/amd_hip_runtime.h:253:58 "
    "@[ /opt/rocm/include/hip/amd_detail/amd_hip_runtime.h:281:27 @[ t.hip.cpp:3:11 ] ]"
)

MIR_DIRECT = "  %21:vgpr_32 = V_ADD_F32_e64 %19, %20, debug-location !46; t.hip.cpp:7:14"


def test_parse_mir_location_reads_the_trailing_comment():
    """MIR is the only pass dump whose locations resolve without a metadata table."""
    loc = D.parse_mir_location(MIR_DIRECT)
    assert loc["file"] == "t.hip.cpp"
    assert (loc["line"], loc["col"]) == (7, 14)
    assert loc["inlined_from"] is None


def test_parse_mir_location_walks_the_inline_chain_to_user_code():
    """The immediate location is a ROCm header; the last link is the kernel."""
    loc = D.parse_mir_location(MIR_INLINED)
    assert loc["file"].endswith("amd_hip_runtime.h")
    assert loc["line"] == 253
    assert loc["inlined_from"] == {"file": "t.hip.cpp", "line": 3}


def test_parse_mir_location_ignores_lines_without_debug_location():
    assert D.parse_mir_location("  %3:vgpr_32(s32) = COPY $vgpr0") is None
    assert D.parse_mir_location("bb.0 (%ir-block.4):") is None


def test_parse_mir_location_ignores_memory_operand_comments():
    """`:: (load ...)` sits between the location and the comment; don't be fooled."""
    line = (
        "  %6:sreg_32 = S_LOAD_DWORD_IMM %4, 24, 0, debug-location !21 :: "
        "(dereferenceable invariant load (s32) from %ir.6, align 8); k.hip.cpp:12:5"
    )
    loc = D.parse_mir_location(line)
    assert (loc["file"], loc["line"], loc["col"]) == ("k.hip.cpp", 12, 5)


def test_parse_mir_location_without_a_comment():
    assert D.parse_mir_location("  %0 = COPY %1, debug-location !21") is None


def test_annotate_mir_lines_is_positional():
    text = "bb.0:\n" + MIR_DIRECT + "\n  S_ENDPGM 0\n"
    ann = D.annotate_mir_lines(text)
    assert len(ann) == len(text.split("\n"))
    assert [a is not None for a in ann] == [False, True, False, False]


def test_mir_locations_match_the_real_dump():
    """Guard the format against an LLVM upgrade changing the comment syntax."""
    mir = FIXTURES / "debug_lines_isel.mir"
    if not mir.is_file():
        pytest.skip("MIR fixture not captured")
    locs = [loc for loc in D.annotate_mir_lines(mir.read_text()) if loc]
    assert len(locs) > 5
    assert any(loc["file"].endswith("t.hip.cpp") for loc in locs)


# --------------------------------------------------------------------------
# Source -> IR -> assembly correlation
# --------------------------------------------------------------------------


def test_build_correlation_links_all_three_levels(ir, asm):
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    key = f"{SOURCE_NAME}:7"  # c[i] = x + y
    hit = corr["map"][key]
    assert hit["ll_total"] > 0 and hit["s_total"] > 0
    assert any("fadd" in text for _, text in hit["ll"])
    assert any("v_add_f32" in text or "add" in text for _, text in hit["s"])


def test_build_correlation_attributes_inlined_code_to_the_call_site(ir):
    """Code inlined from a header is attributed to the caller line too.

    Otherwise clicking a `foo(...)` call in the source is a dead end: at -O3 the
    callee is inlined and every instruction is stamped with the callee's own
    (header) line, so the caller line would map to nothing.
    """
    corr = D.build_correlation(ir_text=ir)
    header_hits = {
        tuple(pair)
        for key, h in corr["map"].items()
        if key.startswith(HEADER_NAME)
        for pair in map(tuple, h["ll"])
    }
    source_hits = {
        tuple(pair)
        for key, h in corr["map"].items()
        if key.startswith(SOURCE_NAME)
        for pair in map(tuple, h["ll"])
    }
    assert header_hits, "fixture should inline header code"
    assert header_hits & source_hits, "inlined IR should also appear under the caller line"


def test_build_correlation_attributes_inlined_asm_to_the_call_site(ir, asm):
    """The GCN pane must not be a dead end at a call site.

    `.loc` on inlined machine code names only the callee (header) line, so
    without the IR `inlinedAt` bridge the caller line maps to no assembly and
    the Correlate view shows "no instructions here".
    """
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    header_s = {
        tuple(pair)
        for key, h in corr["map"].items()
        if key.startswith(HEADER_NAME)
        for pair in map(tuple, h["s"])
    }
    source_s = {
        tuple(pair)
        for key, h in corr["map"].items()
        if key.startswith(SOURCE_NAME)
        for pair in map(tuple, h["s"])
    }
    assert header_s, "fixture should inline header code into assembly"
    assert header_s & source_s, "inlined assembly should also appear under the caller line"


def test_build_correlation_records_line_numbers(ir, asm):
    """The numbers must index back into stage_final.ll / stage_final.s."""
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    ll_lines = ir.split("\n")
    for _, hit in corr["map"].items():
        for n, text in hit["ll"]:
            assert ll_lines[n - 1].strip() == text


# --------------------------------------------------------------------------
# Reverse indices for multi-directional navigation
# --------------------------------------------------------------------------


def test_build_correlation_emits_reverse_indices(ir, asm):
    """The interned reverse tables must be present and index into `keys`."""
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    assert corr["keys"], "keys table should not be empty"
    assert corr["ll_index"] and corr["s_index"]
    for idx in corr["ll_index"].values():
        assert 0 <= idx < len(corr["keys"])
    for idx in corr["s_index"].values():
        assert 0 <= idx < len(corr["keys"])


def test_reverse_index_round_trips_with_the_forward_map(ir, asm):
    """ll_index[n] -> key must be a key whose forward `ll` list contains line n.

    This is the invariant the viewer relies on to pivot from an IR line back to
    its source line (and thence to the assembly).
    """
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    keys = corr["keys"]
    for n_str, idx in corr["ll_index"].items():
        n = int(n_str) if isinstance(n_str, str) else n_str
        key = keys[idx]
        forward = corr["map"][key]["ll"]
        # n is the IR line's own (innermost) source line, so it must appear in
        # that source key's forward list (unless capped away)
        if len(forward) < corr["cap"]:
            assert any(pair[0] == n for pair in forward)


def test_reverse_asm_index_points_at_the_innermost_source_line(ir, asm):
    """s_index maps each asm line to its own `.loc` line, not a call site."""
    corr = D.build_correlation(ir_text=ir, asm_text=asm)
    keys = corr["keys"]
    # at least one assembly line should resolve to the header (inlined) source
    resolved = {keys[idx].rsplit(":", 1)[0] for idx in corr["s_index"].values()}
    assert any(p == HEADER_NAME or p == SOURCE_NAME for p in resolved)


def test_build_correlation_caps_but_reports_the_true_total():
    """One source line of a templated kernel can emit 250k instructions."""
    asm = '\t.file\t1 "k.c"\n\t.loc\t1 5 1\n' + "\tv_mov_b32 v0, 0\n" * 50
    corr = D.build_correlation(asm_text=asm, cap=10)
    hit = corr["map"]["k.c:5"]
    assert len(hit["s"]) == 10
    assert hit["s_total"] == 50
    assert corr["cap"] == 10


def test_build_correlation_canonicalises_paths():
    asm = '\t.file\t1 "k.c"\n\t.loc\t1 3 1\n\ts_endpgm\n'
    corr = D.build_correlation(asm_text=asm, base_dir="/src")
    assert "/src/k.c:3" in corr["map"]


def test_build_correlation_skips_directives_and_labels():
    asm = "\n".join(
        ['\t.file\t1 "k.c"', "\t.loc\t1 5 1", "\t.p2align 4", "BB0:", "\ts_endpgm"]
    )
    assert corr_lines(D.build_correlation(asm_text=asm), "k.c:5", "s") == ["s_endpgm"]


def test_build_correlation_ignores_ir_without_a_resolvable_file():
    """A dangling scope gives a line but no file; it must not make a bucket."""
    corr = D.build_correlation(ir_text="  ret void, !dbg !9\n!9 = !DILocation(line: 2, scope: !99)")
    assert corr["map"] == {}


def test_build_correlation_empty_inputs():
    assert D.build_correlation() == {
        "cap": D.MAX_CORRELATED_LINES,
        "map": {},
        "keys": [],
        "ll_index": {},
        "s_index": {},
    }


def test_build_correlation_is_json_serialisable(ir, asm):
    payload = json.loads(json.dumps(D.build_correlation(ir_text=ir, asm_text=asm)))
    assert payload["map"]


def corr_lines(corr, key, which):
    return [text for _, text in corr["map"][key][which]]


# --------------------------------------------------------------------------
# Path canonicalisation
# --------------------------------------------------------------------------


def test_canonical_path_resolves_against_the_compile_dir():
    assert D.canonical_path("t.hip.cpp", "/tmp/dbg") == "/tmp/dbg/t.hip.cpp"


def test_canonical_path_leaves_absolute_paths_alone():
    assert D.canonical_path("/a/b/k.cpp", "/tmp/dbg") == "/a/b/k.cpp"


def test_canonical_path_normalises_dot_segments():
    assert D.canonical_path("../inc/k.hpp", "/a/b") == "/a/inc/k.hpp"
    assert D.canonical_path("/a/./b/../k.cpp") == "/a/k.cpp"


def test_canonical_path_without_a_base_is_a_noop():
    assert D.canonical_path("t.hip.cpp") == "t.hip.cpp"


def test_build_source_index_merges_relative_and_absolute_spellings(tmp_path):
    """A single compile emits both spellings of the primary file; one entry."""
    src = tmp_path / "k.hip.cpp"
    src.write_text("int a;\nint b;\n")
    asm = "\n".join(
        [
            f'\t.file\t0 "{tmp_path}" "{src}"',
            '\t.file\t2 "k.hip.cpp"',
            "\t.loc\t0 1 1",
            "\tv_mov_b32 v0, 0",
            "\t.loc\t2 1 1",
            "\ts_endpgm",
        ]
    )
    index = D.build_source_index(asm_text=asm, out_dir=tmp_path, base_dir=tmp_path)
    assert [f.path for f in index.files] == [str(src)]
    assert index.asm_counts == {f"{src}:1": 2}
    assert not index.files[0].missing


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def test_parse_asm_file_table_dwarf5_indices(asm):
    """DWARF 5 numbers the primary file 0, which an off-by-one would drop."""
    table = D.parse_asm_file_table(asm)
    assert table[0] == SOURCE_NAME
    assert table[1] == HEADER_NAME


def test_parse_asm_file_table_joins_directory_and_name():
    assert D.parse_asm_file_table('\t.file\t3 "/a/b" "c.hpp"') == {3: "/a/b/c.hpp"}


def test_parse_asm_file_table_single_string_is_whole_path():
    assert D.parse_asm_file_table('\t.file\t2 "/a/b/c.hpp"') == {2: "/a/b/c.hpp"}


def test_parse_asm_file_table_implicit_index():
    text = '\t.file\t"one.c"\n\t.file\t"two.c"\n'
    assert D.parse_asm_file_table(text) == {1: "one.c", 2: "two.c"}


def test_count_asm_lines_attributes_instructions(asm):
    counts = D.count_asm_lines(asm)
    assert counts, "fixture should carry .loc directives"
    assert counts[f"{SOURCE_NAME}:7"] > 0  # c[i] = x + y
    assert sum(counts.values()) > 20


def test_count_asm_lines_ignores_directives_and_labels():
    text = "\n".join(
        [
            '\t.file\t1 "k.c"',
            "\t.loc\t1 5 3",
            "\t.p2align\t4",
            "BB0_1:",
            "\tv_add_f32_e32 v0, v1, v2",
            "\t; a comment",
            "\ts_endpgm",
        ]
    )
    assert D.count_asm_lines(text) == {"k.c:5": 2}


def test_count_asm_lines_loc_applies_until_the_next_one():
    text = "\n".join(
        [
            '\t.file\t1 "k.c"',
            "\t.loc\t1 5 3",
            "\ts_mov_b32 s0, 0",
            "\ts_mov_b32 s1, 0",
            "\t.loc\t1 6 3",
            "\ts_endpgm",
        ]
    )
    assert D.count_asm_lines(text) == {"k.c:5": 2, "k.c:6": 1}


def test_count_asm_lines_before_any_loc_is_unattributed():
    assert D.count_asm_lines("\ts_nop 0\n") == {}


def test_annotate_asm_lines_is_positional(asm):
    ann = D.annotate_asm_lines(asm)
    assert len(ann) == len(asm.split("\n"))
    assert any(a and a.startswith(SOURCE_NAME) for a in ann)


# --------------------------------------------------------------------------
# The index
# --------------------------------------------------------------------------


def test_build_source_index_copies_sources(tmp_path):
    src = tmp_path / "k.hip.cpp"
    src.write_text("int a;\nint b;\n")
    asm = f'\t.file\t1 "{src}"\n\t.loc\t1 2 1\n\tv_mov_b32 v0, 0\n'

    index = D.build_source_index(asm_text=asm, out_dir=tmp_path)
    entry = index.files[0]
    assert entry.path == str(src)
    assert entry.name == "k.hip.cpp"
    assert entry.lines == 3
    copied = tmp_path / "sources" / entry.artifact
    assert copied.read_text() == src.read_text()
    assert index.asm_counts == {f"{src}:2": 1}


def test_build_source_index_marks_missing_files(tmp_path):
    index = D.build_source_index(asm_text='\t.file\t1 "/nope/gone.cpp"', out_dir=tmp_path)
    assert index.files[0].missing
    assert not index.files[0].artifact


def test_build_source_index_search_roots_recover_moved_files(tmp_path):
    """Paths baked into debug info go stale as soon as a build tree moves."""
    real = tmp_path / "tree" / "k.hip.cpp"
    real.parent.mkdir()
    real.write_text("int a;\n")
    index = D.build_source_index(
        asm_text='\t.file\t1 "/elsewhere/k.hip.cpp"',
        out_dir=tmp_path,
        search_roots=[tmp_path / "tree"],
    )
    assert index.files[0].artifact
    assert not index.files[0].missing


def test_build_source_index_skips_huge_files(tmp_path, monkeypatch):
    big = tmp_path / "big.cpp"
    big.write_text("x" * 4096)
    monkeypatch.setattr(D, "MAX_SOURCE_BYTES", 1024)
    index = D.build_source_index(asm_text=f'\t.file\t1 "{big}"', out_dir=tmp_path)
    assert "larger than" in index.files[0].missing


def test_build_source_index_artifact_names_do_not_collide(tmp_path):
    """Two `kernel.hpp` from different directories must not overwrite each other."""
    names = {D._artifact_name("/a/kernel.hpp"), D._artifact_name("/b/kernel.hpp")}
    assert len(names) == 2
    assert all(n.endswith("kernel.hpp") for n in names)


def test_build_source_index_unions_ir_and_asm_paths(ir, asm):
    index = D.build_source_index(ir_text=ir, asm_text=asm)
    paths = {f.path for f in index.files}
    assert {SOURCE_NAME, HEADER_NAME} <= paths


def test_build_source_index_without_out_dir_does_not_copy(tmp_path):
    src = tmp_path / "k.cpp"
    src.write_text("int a;\n")
    index = D.build_source_index(asm_text=f'\t.file\t1 "{src}"')
    assert index.files[0].lines == 2
    assert not index.files[0].artifact
    assert not (tmp_path / "sources").exists()


def test_build_source_index_empty_inputs():
    index = D.build_source_index()
    assert index.files == [] and index.asm_counts == {}


def test_source_index_to_dict_is_json_serialisable(ir, asm):
    payload = json.dumps(D.build_source_index(ir_text=ir, asm_text=asm).to_dict())
    assert '"asm_counts"' in payload and '"files"' in payload
