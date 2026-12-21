"""Tests for NVIDIA debuginfo extensions in `claudebolt.debuginfo`.

Uses real captured sm_100a CuTe / Triton TileIR / PTX / nvdisasm fixtures in
``tests/fixtures/`` alongside focused synthetic cases for inlining, MLIR
``fused`` / ``callsite`` / inline locations, and source region comments.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claudebolt import debuginfo as D

FIXTURES = Path(__file__).parent / "fixtures"
CUTE_SRC = "/tmp/tmp9z8g6e4_/cute_loop_fixture.py"
TILEIR_SRC = "/tmp/tmp9z8g6e4_/tt_fix.py"


@pytest.fixture
def cute_py() -> str:
    return (FIXTURES / "cute_loop_fixture.py").read_text()


@pytest.fixture
def cute_ptx() -> str:
    return (FIXTURES / "cute_loop_fixture.ptx").read_text()


@pytest.fixture
def cute_mlir() -> str:
    return (FIXTURES / "cute_loop_fixture.mlir").read_text()


@pytest.fixture
def cute_sass() -> str:
    return (FIXTURES / "nvdisasm_sm100_cute.txt").read_text()


@pytest.fixture
def triton_tileir() -> str:
    return (FIXTURES / "triton_tileir_final.tileir").read_text()


# --------------------------------------------------------------------------
# Source regions
# --------------------------------------------------------------------------


def test_parse_source_regions_cute_fixture(cute_py):
    regions = D.parse_source_regions(cute_py, path=CUTE_SRC)
    assert regions == [
        {
            "name": "mainloop",
            "file": CUTE_SRC,
            "start_line": 8,
            "end_line": 11,
        }
    ]


def test_parse_source_regions_supports_all_comment_forms_and_nesting():
    src = "\n".join(
        [
            "// CLAUDEBOLT-BEGIN outer",
            "int a = 0;",
            "/* LLVM-MCA-BEGIN middle */",
            'asm volatile("# LLVM-MCA-BEGIN inner\\n\\t");',
            "a += 1;",
            'asm volatile("# LLVM-MCA-END inner");',
            "/* LLVM-MCA-END */",
            "// CLAUDEBOLT-END outer",
            "# LLVM-MCA-BEGIN tail",
            "int b = a;",
            "# LLVM-MCA-END",
        ]
    )
    regions = D.parse_source_regions(src, path="k.cu")
    assert regions == [
        {"name": "outer", "file": "k.cu", "start_line": 1, "end_line": 8},
        {"name": "middle", "file": "k.cu", "start_line": 3, "end_line": 7},
        {"name": "inner", "file": "k.cu", "start_line": 4, "end_line": 6},
        {"name": "tail", "file": "k.cu", "start_line": 9, "end_line": 11},
    ]


def test_parse_source_regions_ignores_unmatched_and_unclosed():
    src = "\n".join(
        [
            "# CLAUDEBOLT-END orphan",
            "# CLAUDEBOLT-BEGIN unclosed",
            "x = 1",
        ]
    )
    assert D.parse_source_regions(src, path="x.py") == []


# --------------------------------------------------------------------------
# nvdisasm SASS
# --------------------------------------------------------------------------


def test_parse_nvdisasm_locations_real_fixture(cute_sass):
    locs = D.parse_nvdisasm_locations(cute_sass)
    sass_lines = cute_sass.split("\n")

    # Only actual instruction lines are included (no comments, hex continuations, labels)
    assert 15 not in locs  # //## File comment
    assert 16 not in locs  # //## File ".nv_debug_ptx_txt"
    assert 18 not in locs  # second hex word
    assert 94 not in locs  # .L_x_1:
    assert all(";" in sass_lines[ln - 1] and "/*" in sass_lines[ln - 1] for ln in locs)

    # First instruction: LDC R1 -> line 3, ptx_line 21
    assert locs[17] == {
        "file": CUTE_SRC,
        "line": 3,
        "inlined_chain": [],
        "ptx_line": 21,
    }
    # Line 28 updates only `.nv_debug_ptx_txt`, keeping source line 10
    assert locs[28]["file"] == CUTE_SRC
    assert locs[28]["line"] == 10
    assert locs[28]["ptx_line"] == 21

    # FFMA -> source line 10, ptx line 40
    assert locs[79] == {
        "file": CUTE_SRC,
        "line": 10,
        "inlined_chain": [],
        "ptx_line": 40,
    }
    # STG.E -> source line 12, ptx line 62
    assert locs[92]["line"] == 12
    assert locs[92]["ptx_line"] == 62
    # EXIT -> source line 14, ptx line 64
    assert locs[97]["line"] == 14
    assert locs[97]["ptx_line"] == 64


def test_parse_nvdisasm_locations_inlined_at_and_multi_file_comments():
    sass = "\n".join(
        [
            '\t.section\t.text.k1,"ax",@progbits',
            '\t//## File "/inc/h.cuh", line 42, inlined at "/src/k.cu", line 100, inlined at "/src/main.cu", line 12',
            '\t//## File ".nv_debug_ptx_txt", line 55',
            "        /*0000*/   FADD R0, R1, R2 ;   /* 0x0000000000000000 */",
            '\t//## File "/inc/inner.cuh", line 7',
            '\t//## File "/src/caller.cu", line 25',
            '\t//## File ".nv_debug_ptx_txt", line 60',
            "        /*0010*/   FMUL R3, R4, R5 ;   /* 0x0000000000000000 */",
            '\t.section\t.text.k2,"ax",@progbits',
            '\t//## File ".nv_debug_ptx_txt", line 9',
            "        /*0000*/   EXIT ;              /* 0x0000000000000000 */",
        ]
    )
    locs = D.parse_nvdisasm_locations(sass)
    assert locs[4] == {
        "file": "/inc/h.cuh",
        "line": 42,
        "inlined_chain": [
            {"file": "/src/k.cu", "line": 100},
            {"file": "/src/main.cu", "line": 12},
        ],
        "ptx_line": 55,
    }
    assert locs[8] == {
        "file": "/inc/inner.cuh",
        "line": 7,
        "inlined_chain": [{"file": "/src/caller.cu", "line": 25}],
        "ptx_line": 60,
    }
    # Second section resets source state cleanly while keeping ptx_line
    assert locs[11] == {
        "file": "",
        "line": 0,
        "inlined_chain": [],
        "ptx_line": 9,
    }


# --------------------------------------------------------------------------
# PTX
# --------------------------------------------------------------------------


def test_parse_ptx_file_table_handles_trailing_file_directive(cute_ptx):
    assert D.parse_ptx_file_table(cute_ptx) == {1: CUTE_SRC}


def test_annotate_ptx_lines_real_fixture(cute_ptx):
    ann = D.annotate_ptx_lines(cute_ptx)
    assert len(ann) == len(cute_ptx.split("\n"))
    # Directives, comments, braces, empty lines are None
    assert ann[0] is None
    assert ann[21] is None  # .reg
    assert ann[23] is None  # .loc 1 3 0
    assert ann[65] is None  # }
    assert ann[66] is None  # .file 1 ...
    # Real PTX instructions map to source lines
    assert ann[25] == f"{CUTE_SRC}:3"   # line 26: ld.param.b64
    assert ann[29] == f"{CUTE_SRC}:5"   # line 30: mov.u32
    assert ann[39] == f"{CUTE_SRC}:10"  # line 40: fma.rn.f32
    assert ann[61] == f"{CUTE_SRC}:12"  # line 62: st.global.b32
    assert ann[63] == f"{CUTE_SRC}:14"  # line 64: ret;


def test_annotate_ptx_lines_skips_labels_and_comments():
    ptx = "\n".join(
        [
            '\t.file 1 "/src/k.cu"',
            "\t.loc 1 8 4",
            "$L__BB0_1:",
            "\t// comment",
            "\tadd.f32 %f1, %f2, %f3;",
            "}",
        ]
    )
    ann = D.annotate_ptx_lines(ptx)
    assert ann == [None, None, None, None, "/src/k.cu:8", None]


# --------------------------------------------------------------------------
# MLIR / TileIR
# --------------------------------------------------------------------------


def test_parse_mlir_locations_cute_fixture(cute_mlir):
    locs = D.parse_mlir_locations(cute_mlir)
    assert len(locs) == len(cute_mlir.split("\n"))
    # Line 12: arith.constant ... loc(#loc6) -> "-":24:17
    assert locs[11] == {"file": "-", "line": 24, "col": 17, "inlined_chain": []}
    # Line 19: cute.memref.load ... loc(#loc13) -> "-":27:14
    assert locs[18] == {"file": "-", "line": 27, "col": 14, "inlined_chain": []}
    # Line 31: #loc25 = loc(unknown)
    assert locs[30] is None
    # Definition lines are None
    assert locs[50] is None
    assert locs[69] is None


def test_parse_mlir_locations_triton_tileir_fixture(triton_tileir):
    locs = D.parse_mlir_locations(triton_tileir)
    assert len(locs) == len(triton_tileir.split("\n"))
    # Line 17: load_ptr_tko ... loc(#loc21) -> #cuda_tile.di_loc<#loc7> -> tt_fix.py:9:16
    assert locs[16] == {"file": TILEIR_SRC, "line": 9, "col": 16, "inlined_chain": []}
    # Line 25: addf ... loc(#loc25) -> #loc11 -> tt_fix.py:11:33
    assert locs[24] == {"file": TILEIR_SRC, "line": 11, "col": 33, "inlined_chain": []}
    # Line 26: store_ptr_tko ... loc(#loc26) -> #loc12 -> tt_fix.py:11:29
    assert locs[25] == {"file": TILEIR_SRC, "line": 11, "col": 29, "inlined_chain": []}
    # Definition lines at bottom are None
    assert all(loc is None for loc in locs[30:])


def test_parse_mlir_locations_fused_callsite_named_inline_and_cycle():
    mlir = "\n".join(
        [
            '  %0 = op.a loc("inline.py":7:2)',
            "  %1 = op.b loc(#loc2)",
            "  %2 = op.c loc(#loc3)",
            "  %3 = op.d loc(#loc4)",
            '  %4 = op.e(%x loc("arg.py":1:1)) loc(unknown)',
            "  %5 = op.f loc(#loc5)",
            '#loc0 = loc("/src/caller.py":20:4)',
            '#loc1 = loc("/src/callee.py":10:8)',
            '#loc2 = loc(fused<"opt">[#loc1, #loc0])',
            "#loc3 = loc(callsite(#loc1 at #loc0))",
            '#loc4 = loc("var_name"(#loc0))',
            "#loc5 = loc(callsite(#loc5 at #loc5))",
        ]
    )
    locs = D.parse_mlir_locations(mlir)
    assert locs[0] == {"file": "inline.py", "line": 7, "col": 2, "inlined_chain": []}
    assert locs[1] == {"file": "/src/callee.py", "line": 10, "col": 8, "inlined_chain": []}
    assert locs[2] == {
        "file": "/src/callee.py",
        "line": 10,
        "col": 8,
        "inlined_chain": [{"file": "/src/caller.py", "line": 20, "col": 4}],
    }
    assert locs[3] == {"file": "/src/caller.py", "line": 20, "col": 4, "inlined_chain": []}
    # Trailing loc(unknown) must not fall back to parameter loc
    assert locs[4] is None
    # Cyclic #loc reference terminates safely
    assert locs[5] is None


# --------------------------------------------------------------------------
# build_source_index
# --------------------------------------------------------------------------


def test_build_source_index_nvidia_sass_ptx_and_regions(cute_ptx, cute_sass, tmp_path):
    index = D.build_source_index(
        ptx_text=cute_ptx,
        sass_text=cute_sass,
        out_dir=tmp_path,
        search_roots=[FIXTURES],
    )
    assert [f.path for f in index.files] == [CUTE_SRC]
    entry = index.files[0]
    assert not entry.missing
    assert entry.artifact
    assert entry.regions == [
        {"name": "mainloop", "file": CUTE_SRC, "start_line": 8, "end_line": 11}
    ]
    assert index.regions == entry.regions
    assert index.asm_counts[f"{CUTE_SRC}:10"] > 0

    payload = json.loads(json.dumps(index.to_dict()))
    assert payload["regions"] == entry.regions
    assert payload["files"][0]["regions"] == entry.regions


def test_build_source_index_mlir_collects_paths_and_skips_dash(triton_tileir, cute_mlir):
    index_tile = D.build_source_index(mlir_text=triton_tileir)
    assert [f.path for f in index_tile.files] == [TILEIR_SRC]

    index_cute = D.build_source_index(mlir_text=cute_mlir)
    assert index_cute.files == []


# --------------------------------------------------------------------------
# build_correlation
# --------------------------------------------------------------------------


def test_build_correlation_nvidia_ptx_sass(cute_ptx, cute_sass):
    corr = D.build_correlation(ptx_text=cute_ptx, sass_text=cute_sass)
    assert corr["panes"] == [
        {"ext": "src", "label": "Source"},
        {"ext": "ptx", "label": "PTX"},
        {"ext": "sass", "label": "SASS"},
    ]
    key = f"{CUTE_SRC}:10"
    hit = corr["map"][key]
    assert "ll" not in hit and "s" not in hit
    assert hit["ptx_total"] > 0 and hit["sass_total"] > 0
    assert any("fma.rn.f32" in text for _, text in hit["ptx"])
    assert any("FFMA" in text for _, text in hit["sass"])

    # Direct PTX <-> SASS links via .nv_debug_ptx_txt
    assert corr["sass_to_ptx"]["79"] == 40
    assert 79 in corr["ptx_to_sass"]["40"]

    # Reverse indices resolve to the same source key
    keys = corr["keys"]
    assert keys[corr["ptx_index"][40]] == key
    assert keys[corr["sass_index"][79]] == key

    # JSON round-trip succeeds cleanly
    payload = json.loads(json.dumps(corr))
    assert payload["sass_to_ptx"]["79"] == 40


def test_build_correlation_nvidia_ptx_sass_respects_cap():
    ptx = '\t.file 1 "k.cu"\n\t.loc 1 5 1\n' + "\tmov.u32 %r1, 0;\n" * 10
    sass = (
        '\t//## File "k.cu", line 5\n'
        '\t//## File ".nv_debug_ptx_txt", line 3\n'
        + "        /*0000*/   NOP ;\n" * 12
    )
    corr = D.build_correlation(ptx_text=ptx, sass_text=sass, cap=4)
    hit = corr["map"]["k.cu:5"]
    assert len(hit["ptx"]) == 4 and hit["ptx_total"] == 10
    assert len(hit["sass"]) == 4 and hit["sass_total"] == 12


def test_build_correlation_nvidia_tileir_sass(triton_tileir):
    sass = "\n".join(
        [
            f'\t//## File "{TILEIR_SRC}", line 9',
            "        /*0000*/   LDG.E R0, [R2.64] ;   /* 0x0 */",
            f'\t//## File "{TILEIR_SRC}", line 11',
            "        /*0010*/   FADD R1, R0, R3 ;     /* 0x0 */",
        ]
    )
    corr = D.build_correlation(mlir_text=triton_tileir, sass_text=sass)
    assert corr["panes"] == [
        {"ext": "src", "label": "Source"},
        {"ext": "tileir", "label": "TileIR"},
        {"ext": "sass", "label": "SASS"},
    ]
    hit9 = corr["map"][f"{TILEIR_SRC}:9"]
    assert "ll" not in hit9 and "s" not in hit9 and "ptx" not in hit9
    assert hit9["tileir_total"] > 0 and hit9["sass_total"] == 1
    assert any("load_ptr_tko" in text for _, text in hit9["tileir"])
    assert corr["keys"][corr["tileir_index"][17]] == f"{TILEIR_SRC}:9"
    assert corr["keys"][corr["sass_index"][2]] == f"{TILEIR_SRC}:9"

    # Custom mlir_ext / mlir_label
    corr_custom = D.build_correlation(
        mlir_text=triton_tileir,
        sass_text=sass,
        mlir_ext="ttgir",
        mlir_label="TTGIR",
    )
    assert corr_custom["panes"][1] == {"ext": "ttgir", "label": "TTGIR"}
    assert "ttgir_index" in corr_custom
    assert corr_custom["map"][f"{TILEIR_SRC}:11"]["ttgir_total"] > 0

    payload = json.loads(json.dumps(corr))
    assert payload["map"][f"{TILEIR_SRC}:11"]["sass_total"] == 1


def test_build_correlation_nvidia_fans_out_inlined_sass():
    sass = "\n".join(
        [
            '\t//## File "/inc/helper.cuh", line 10, inlined at "/src/k.cu", line 42',
            "        /*0000*/   FFMA R0, R1, R2, R3 ;   /* 0x0 */",
        ]
    )
    corr = D.build_correlation(ptx_text="", sass_text=sass)
    assert corr["map"]["/inc/helper.cuh:10"]["sass_total"] == 1
    assert corr["map"]["/src/k.cu:42"]["sass_total"] == 1
    assert corr["keys"][corr["sass_index"][2]] == "/inc/helper.cuh:10"


def test_ptx_only_correlation_and_filters_line_zero():
    ptx = """\
.file 1 "/src/k.py"
.loc 1 0 0
    mov.u32 %r1, 0;
.loc 1 12 4
    add.f32 %f1, %f2, %f3;
"""
    corr = D.build_correlation(ptx_text=ptx)
    assert "/src/k.py:12" in corr["map"]
    assert "/src/k.py:0" not in corr["map"]
    assert not any(k.endswith(":0") for k in corr["keys"])

