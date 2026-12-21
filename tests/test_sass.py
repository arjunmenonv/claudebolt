"""Pure-stdlib unit tests for claudebolt.sass against real SM100 fixtures."""

from __future__ import annotations

from pathlib import Path

from claudebolt import sass

FIXTURES = Path(__file__).parent / "fixtures"
KERNEL_NAME = (
    "kernel_cutlass_k_dot_tensorptrf32gmemo412814_tensorptrf32gmemo412814_"
    "tensorptrf32gmemo1281_0"
)


def _read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Control-word decoding cross-check (cuobjdump vs nvdisasm)
# ---------------------------------------------------------------------------


def test_control_word_matches_cuobjdump_and_nvdisasm_bit_for_bit():
    nv = sass.parse_nvdisasm(_read("nvdisasm_sm100_cute.txt"))
    cu = sass.parse_cuobjdump_sass(_read("cuobjdump_sm100_cute.txt"))

    assert nv["target"] == "sm_100a"
    assert cu["target"] == "sm_100a"
    assert len(nv["functions"]) == 1
    assert len(cu["functions"]) == 1
    assert nv["functions"][0]["name"] == cu["functions"][0]["name"] == KERNEL_NAME

    nv_insns = nv["functions"][0]["instrs"]
    cu_insns = cu["functions"][0]["instrs"]
    assert len(nv_insns) == len(cu_insns) == 40

    for n, c in zip(nv_insns, cu_insns):
        assert n["pc"] == c["pc"]
        assert n["pc_hex"] == c["pc_hex"]
        assert n["lo64"] == c["lo64"]
        assert n["hi64"] == c["hi64"]
        assert n["opcode"] == c["opcode"]
        assert n["ctrl"] == c["ctrl"]
        assert sass.decode_control_word(int(n["hi64"], 16)) == sass.decode_control_word(int(c["hi64"], 16))


def test_decode_control_word_known_values():
    # /*0000*/ LDC: 0x000fe20000000800 -> watdb=0, readb=7(-), wrtdb=7(-), yld=1(-), stall=1
    c0 = sass.decode_control_word(0x000FE20000000800)
    assert c0 == {
        "stall": 1,
        "yield_flag": False,
        "wrtdb": None,
        "readb": None,
        "watdb": 0,
        "wait_barriers": [],
        "ctrl_str": "--:-:-:-:1",
    }

    # /*0010*/ S2R: 0x000e2e0000002100 -> wrtdb=0, yld=1(-), stall=7
    c1 = sass.decode_control_word(0x000E2E0000002100)
    assert c1["wrtdb"] == 0
    assert c1["readb"] is None
    assert c1["wait_barriers"] == []
    assert c1["yield_flag"] is False
    assert c1["stall"] == 7
    assert c1["ctrl_str"] == "--:-:0:-:7"

    # /*0080*/ LDG.E: 0x004ea2000c1e1900 -> watdb=4 (B2), wrtdb=2, yld=1(-), stall=1
    c8 = sass.decode_control_word(0x004EA2000C1E1900)
    assert c8["watdb"] == 4
    assert c8["wait_barriers"] == [2]
    assert c8["wrtdb"] == 2
    assert c8["readb"] is None
    assert c8["stall"] == 1
    assert c8["ctrl_str"] == "04:-:2:-:1"

    # /*0050*/ SHF: 0x001fca00000006ff -> watdb=1 (B0), yld=0(Y), stall=5
    c5 = sass.decode_control_word(0x001FCA00000006FF)
    assert c5["watdb"] == 1
    assert c5["wait_barriers"] == [0]
    assert c5["yield_flag"] is True
    assert c5["stall"] == 5
    assert c5["ctrl_str"] == "01:-:-:Y:5"

    # Verify readb and multiple wait barriers (B0 + B3 = 0b001001 = 9)
    hi = (9 << 52) | (3 << 49) | (5 << 46) | (0 << 45) | (0xC << 41)
    cm = sass.decode_control_word(hi)
    assert cm["watdb"] == 9
    assert cm["wait_barriers"] == [0, 3]
    assert cm["readb"] == 3
    assert cm["wrtdb"] == 5
    assert cm["yield_flag"] is True
    assert cm["stall"] == 12
    assert cm["ctrl_str"] == "09:3:5:Y:c"


def test_parse_nvdisasm_debug_lines_and_ptx_carryforward():
    nv = sass.parse_nvdisasm(_read("nvdisasm_sm100_cute.txt"))
    by_pc = {ins["pc"]: ins for ins in nv["functions"][0]["instrs"]}

    assert by_pc[0x0000]["src_file"].endswith("cute_loop_fixture.py")
    assert by_pc[0x0000]["src_line"] == 3
    assert by_pc[0x0000]["ptx_line"] == 21
    assert by_pc[0x0000]["inlined_chain"] == [
        {"file": "/tmp/tmp9z8g6e4_/cute_loop_fixture.py", "line": 3}
    ]

    # /*0030*/ only emits .nv_debug_ptx_txt line 21 -> inherits source line 10
    assert by_pc[0x0030]["src_line"] == 10
    assert by_pc[0x0030]["ptx_line"] == 21

    # /*0040*/ updates ptx_line back to 34, still line 10
    assert by_pc[0x0040]["src_line"] == 10
    assert by_pc[0x0040]["ptx_line"] == 34

    # /*0160*/ STG.E -> line 12, ptx line 62
    assert by_pc[0x0160]["src_line"] == 12
    assert by_pc[0x0160]["ptx_line"] == 62
    assert by_pc[0x0160]["cls"] == "GMEM"


def test_parse_nvdisasm_without_debug_lines():
    raw = """\
\t.target\tsm_100a
\t.section\t.text.bare_fn,"ax",@progbits
\t.type\tbare_fn,@function
bare_fn:
        /*0000*/                   @P0 EXIT ;                         /* 0x000000000000794d */
                                                                      /* 0x000fea0003800000 */
"""
    nv = sass.parse_nvdisasm(raw)
    assert len(nv["functions"]) == 1
    ins = nv["functions"][0]["instrs"][0]
    assert ins["predicate"] == "@P0"
    assert ins["opcode"] == "EXIT"
    assert ins["operands"] == ""
    assert ins["cls"] == "CTRL"
    assert ins["src_file"] == ""
    assert ins["src_line"] is None
    assert ins["inlined_chain"] == []
    assert ins["ptx_line"] is None


# ---------------------------------------------------------------------------
# 2. Large >64 KiB instruction offsets (/*10000*/, /*10010*/)
# ---------------------------------------------------------------------------


def test_large_pc_offsets_above_64kib():
    cu_text = """\
\t.target\tsm_100a
Function : big_kernel
.headerflags    @"EF_CUDA_SM100"
        /*fff0*/                   NOP;                               /* 0x0000000000007918 */
                                                                      /* 0x000fc00000000000 */
        /*10000*/                  FFMA R0, R1, R2, R3 ;              /* 0x0000000201007223 */
                                                                      /* 0x000fe20000000003 */
        /*10010*/                  EXIT;                              /* 0x000000000000794d */
                                                                      /* 0x000fea0003800000 */
"""
    cu = sass.parse_cuobjdump_sass(cu_text)
    pcs = [(i["pc"], i["pc_hex"], i["opcode"]) for i in cu["functions"][0]["instrs"]]
    assert pcs == [
        (0xFFF0, "fff0", "NOP"),
        (0x10000, "10000", "FFMA"),
        (0x10010, "10010", "EXIT"),
    ]

    nv_text = """\
\t.target\tsm_100a
\t.section\t.text.big_kernel,"ax",@progbits
\t.type\tbig_kernel,@function
big_kernel:
        /*fff0*/                   NOP;                               /* 0x0000000000007918 */
                                                                      /* 0x000fc00000000000 */
        /*10000*/                  FFMA R0, R1, R2, R3 ;              /* 0x0000000201007223 */
                                                                      /* 0x000fe20000000003 */
        /*10010*/                  EXIT;                              /* 0x000000000000794d */
                                                                      /* 0x000fea0003800000 */
"""
    nv = sass.parse_nvdisasm(nv_text)
    assert [i["pc"] for i in nv["functions"][0]["instrs"]] == [0xFFF0, 0x10000, 0x10010]

    plr_text = """\
\t.section\t.text.big_kernel,"ax",@progbits
// +------+------+
// | GPR  | PRED |
// | # 01 | # 0  |
// +------+------+
big_kernel:
        /*10000*/   FFMA R0, R1, R2, R3 ;   // |  3 ^  |  1 ^ |
        /*10010*/   EXIT ;                  // |  1 :  |      |
"""
    plr = sass.parse_life_ranges(plr_text)
    fn_plr = plr["functions"]["big_kernel"]
    assert fn_plr["columns"] == ["GPR", "PRED"]
    assert fn_plr["peaks"] == {"GPR": 3, "PRED": 1}
    assert fn_plr["by_pc"][0x10000] == {"GPR": 3, "PRED": 1}
    assert fn_plr["by_pc"][0x10010] == {"GPR": 1, "PRED": 0}


# ---------------------------------------------------------------------------
# 3. parse_life_ranges on nvdisasm_sm100_plr.txt
# ---------------------------------------------------------------------------


def test_parse_life_ranges_sm100_fixture():
    plr = sass.parse_life_ranges(_read("nvdisasm_sm100_plr.txt"))
    assert list(plr["functions"].keys()) == [KERNEL_NAME]
    fn = plr["functions"][KERNEL_NAME]
    assert fn["columns"] == ["GPR", "UGPR"]
    assert fn["peaks"] == {"GPR": 15, "UGPR": 2}

    expected = {
        0x0000: {"GPR": 1, "UGPR": 0},
        0x0010: {"GPR": 2, "UGPR": 0},
        0x0020: {"GPR": 4, "UGPR": 0},
        0x0030: {"GPR": 4, "UGPR": 2},
        0x0040: {"GPR": 6, "UGPR": 2},
        0x0050: {"GPR": 7, "UGPR": 2},
        0x0060: {"GPR": 7, "UGPR": 2},
        0x0070: {"GPR": 7, "UGPR": 2},
        0x0080: {"GPR": 7, "UGPR": 2},
        0x0090: {"GPR": 9, "UGPR": 2},
        0x00A0: {"GPR": 10, "UGPR": 2},
        0x00B0: {"GPR": 11, "UGPR": 2},
        0x00C0: {"GPR": 12, "UGPR": 2},
        0x00D0: {"GPR": 13, "UGPR": 2},
        0x00E0: {"GPR": 14, "UGPR": 2},
        0x00F0: {"GPR": 15, "UGPR": 2},
        0x0100: {"GPR": 14, "UGPR": 2},
        0x0110: {"GPR": 12, "UGPR": 2},
        0x0120: {"GPR": 11, "UGPR": 2},
        0x0130: {"GPR": 10, "UGPR": 2},
        0x0140: {"GPR": 8, "UGPR": 2},
        0x0150: {"GPR": 6, "UGPR": 2},
        0x0160: {"GPR": 4, "UGPR": 2},
        0x0170: {"GPR": 1, "UGPR": 0},
        0x0180: {"GPR": 1, "UGPR": 0},
    }
    assert fn["by_pc"] == expected


# ---------------------------------------------------------------------------
# 4. parse_bbcfg on nvdisasm_sm100_bbcfg.dot and back-edge detection
# ---------------------------------------------------------------------------


def test_parse_bbcfg_sm100_fixture():
    cfg = sass.parse_bbcfg(_read("nvdisasm_sm100_bbcfg.dot"))
    assert list(cfg["functions"].keys()) == [KERNEL_NAME]
    fn = cfg["functions"][KERNEL_NAME]
    assert f'subgraph "cluster_{KERNEL_NAME}"' in fn["dot"]
    assert len(fn["blocks"]) == 2

    b0, b1 = fn["blocks"]
    assert b0["id"] == KERNEL_NAME
    assert b0["pc_start"] == 0x0000
    assert b0["pc_end"] == 0x0160
    assert b0["pcs"] == list(range(0x0000, 0x0170, 0x10))
    assert len(b0["lines"]) == 23

    assert b1["id"] == ".L_x_1"
    assert b1["pc_start"] == 0x0170
    assert b1["pc_end"] == 0x0170
    assert b1["pcs"] == [0x0170]
    assert b1["lines"] == ["0170: EXIT ;"]

    assert fn["edges"] == [
        {"src": KERNEL_NAME, "dst": ".L_x_1", "is_backedge": False}
    ]


def test_parse_bbcfg_backedge_detection():
    dot = """\
digraph f {
subgraph "cluster_loop_fn" {
"entry"
[label="{<entry>0000:\\ \\ \\ MOV\\ R0,\\ RZ\\ ;\\l}"]
"entry":entry:s -> ".L_loop":entry:n [style=solid];
".L_loop"
[label="{<entry>.L_loop:\\l|<exit0>0010:\\ \\ \\ IADD3\\ R0,\\ R0,\\ 1,\\ RZ\\ ;\\l0020:\\ \\ \\ BRA\\ `.L_loop\\ ;\\l}"]
".L_loop":exit0:s -> ".L_loop":entry:n [style=solid];
".L_loop":exit0:s -> ".L_exit":entry:n [style=solid];
".L_exit"
[label="{<entry>.L_exit:\\l|<exit0>0030:\\ \\ \\ EXIT\\ ;\\l}"]
}
}
"""
    cfg = sass.parse_bbcfg(dot)
    edges = cfg["functions"]["loop_fn"]["edges"]
    assert edges == [
        {"src": "entry", "dst": ".L_loop", "is_backedge": False},
        {"src": ".L_loop", "dst": ".L_loop", "is_backedge": True},
        {"src": ".L_loop", "dst": ".L_exit", "is_backedge": False},
    ]


# ---------------------------------------------------------------------------
# 5. parse_tileiras_remarks on tileiras_remarks.yaml
# ---------------------------------------------------------------------------


def test_parse_tileiras_remarks_fixture():
    remarks = sass.parse_tileiras_remarks(_read("tileiras_remarks.yaml"))
    assert len(remarks) == 6

    kinds = [r["kind"] for r in remarks]
    assert kinds == ["Passed", "Passed", "Failure", "Missed", "Failure", "Failure"]

    assert remarks[0]["pass"] == "Memory"
    assert remarks[0]["name"] == "RemarkMemoryLoadInstructionSelected"
    assert remarks[0]["function"] == "vadd"
    assert remarks[0]["debug_loc"] == {
        "file": "/tmp/tmp9z8g6e4_/ct_fix.py",
        "line": 6,
        "column": 9,
    }
    assert remarks[0]["remark_id"] == 5

    # Repeated Reason lines are deduplicated
    assert remarks[2]["name"] == "RemarkMemoryTmaLoadFailed"
    assert remarks[2]["debug_loc"]["line"] == 6
    assert remarks[2]["reasons"] == [
        'loc("/tmp/tmp9z8g6e4_/ct_fix.py":6:9): base pointer not 16-byte aligned'
    ]
    assert sum(1 for a in remarks[2]["args"] if "Reason" in a) == 1

    # Quoted value containing colon
    assert remarks[3]["kind"] == "Missed"
    assert remarks[3]["debug_loc"]["line"] == 4
    assert (
        remarks[3]["remark"]
        == "Could not narrow tensor_view indexing to i32: index computations may require 64 bits"
    )

    assert remarks[4]["name"] == "RemarkMemoryTmaStoreFailed"
    assert remarks[4]["debug_loc"]["line"] == 8
    assert len(remarks[4]["reasons"]) == 1

    assert remarks[5]["name"] == "RemarkMemoryTmaLoadFailed"
    assert remarks[5]["debug_loc"]["line"] == 7
    assert len(remarks[5]["reasons"]) == 1


# ---------------------------------------------------------------------------
# 6. scope_regions (direct + inlined -gi stacks + BB coverage stats)
# ---------------------------------------------------------------------------


def test_scope_regions_on_sm100_fixture():
    nv = sass.parse_nvdisasm(_read("nvdisasm_sm100_cute.txt"))
    bbcfg = sass.parse_bbcfg(_read("nvdisasm_sm100_bbcfg.dot"))
    # Line 8-11 in cute_loop_fixture.py is `# CLAUDEBOLT-BEGIN/END mainloop`
    regions = [
        {
            "name": "mainloop",
            "file": str(FIXTURES / "cute_loop_fixture.py"),
            "start_line": 8,
            "end_line": 11,
        }
    ]
    scoped = sass.scope_regions(nv, bbcfg, regions)
    assert len(scoped) == 1
    r = scoped[0]
    assert r["name"] == "mainloop"
    assert r["function"] == KERNEL_NAME

    # Line 10 instructions in nvdisasm_sm100_cute.txt:
    # 0020..0040, 0060..0080, 00a0..0100, 0120..0150 (17 instructions)
    expected_pcs = [
        0x0020, 0x0030, 0x0040, 0x0060, 0x0070, 0x0080,
        0x00A0, 0x00B0, 0x00C0, 0x00D0, 0x00E0, 0x00F0, 0x0100,
        0x0120, 0x0130, 0x0140, 0x0150,
    ]
    assert r["attributed_pcs"] == expected_pcs
    assert len(r["enclosing_bbs"]) == 1
    bb_cov = r["enclosing_bbs"][0]
    assert bb_cov["id"] == KERNEL_NAME
    assert bb_cov["total"] == 23
    assert bb_cov["attributed"] == 17
    assert bb_cov["line0"] == 0
    assert bb_cov["other"] == 6
    assert bb_cov["attributed"] + bb_cov["line0"] + bb_cov["other"] == bb_cov["total"]


def test_scope_regions_inlined_gi_stack_and_line0():
    raw = """\
\t.target\tsm_100a
\t.section\t.text.inlined_k,"ax",@progbits
\t.type\tinlined_k,@function
inlined_k:
\t//## File "/src/helper.cuh", line 12, inlined at "/src/kernel.cu", line 55
        /*0000*/                   FFMA R0, R1, R2, R3 ;              /* 0x0000000201007223 */
                                                                      /* 0x000fe20000000003 */
\t//## File "/src/kernel.cu", line 0
        /*0010*/                   NOP;                               /* 0x0000000000007918 */
                                                                      /* 0x000fc00000000000 */
\t//## File "/src/kernel.cu", line 80
        /*0020*/                   EXIT ;                             /* 0x000000000000794d */
                                                                      /* 0x000fea0003800000 */
"""
    dot = """\
digraph f {
subgraph "cluster_inlined_k" {
"bb0"
[label="{<entry>0000:\\ FFMA\\ ;\\l0010:\\ NOP\\ ;\\l0020:\\ EXIT\\ ;\\l}"]
}
}
"""
    parsed = sass.parse_nvdisasm(raw)
    ins0 = parsed["functions"][0]["instrs"][0]
    assert ins0["inlined_chain"] == [
        {"file": "/src/helper.cuh", "line": 12},
        {"file": "/src/kernel.cu", "line": 55},
    ]
    bbcfg = sass.parse_bbcfg(dot)
    scoped = sass.scope_regions(
        parsed,
        bbcfg,
        [{"name": "outer_loop", "file": "/src/kernel.cu", "start_line": 50, "end_line": 60}],
    )
    assert len(scoped) == 1
    assert scoped[0]["attributed_pcs"] == [0x0000]
    assert scoped[0]["enclosing_bbs"] == [
        {
            "id": "bb0",
            "pc_start": 0x0000,
            "pc_end": 0x0020,
            "total": 3,
            "attributed": 1,
            "line0": 1,
            "other": 1,
        }
    ]


# ---------------------------------------------------------------------------
# 7. Opcode classification, summary, and full build_sass_artifact
# ---------------------------------------------------------------------------


def test_classify_sass_opcode():
    assert sass.classify_sass_opcode("UTCQMMA") == "TC/MMA"
    assert sass.classify_sass_opcode("HMMA.16816.F32") == "TC/MMA"
    assert sass.classify_sass_opcode("UTMALDG.2D") == "TMA"
    assert sass.classify_sass_opcode("LDG.E.128") == "GMEM"
    assert sass.classify_sass_opcode("STG.E") == "GMEM"
    assert sass.classify_sass_opcode("LDS.128") == "SMEM"
    assert sass.classify_sass_opcode("FFMA") == "FALU"
    assert sass.classify_sass_opcode("IMAD.WIDE.U32") == "IALU"
    assert sass.classify_sass_opcode("MUFU.EX2") == "SFU"
    assert sass.classify_sass_opcode("BRA") == "CTRL"
    assert sass.classify_sass_opcode("BAR.SYNC") == "SYNC"
    assert sass.classify_sass_opcode("LDCU.64") == "MOV/LDC"
def test_usetmaxreg_not_misclassified_as_tma():
    assert sass.classify_sass_opcode("USETMAXREG.DEALLOC.CTAPOOL") == "REG"
    assert sass.classify_sass_opcode("SETMAXREG.INC.SYNC.ALIGNED") == "REG"
    assert sass.classify_sass_opcode("UVIRTCOUNT.DEALLOC.SMPOOL") == "REG"
    assert sass.classify_sass_opcode("UTMALDG.2D") == "TMA"
    assert sass.classify_sass_opcode("UTMASTG.2D") == "TMA"
    assert sass.classify_sass_opcode("UTMACCTL.PF") == "TMA"
    assert sass.classify_sass_opcode("UTMACMDFLUSH") == "TMA"
    # Explicit allowlist: arbitrary prefix matches must fall through to OTHER.
    assert sass.classify_sass_opcode("TMAFOO") == "OTHER"
    assert sass.classify_sass_opcode("UTMA_UNKNOWN") == "OTHER"
    assert sass.classify_sass_opcode("LDTM.16dp32bit_t0_t15.x32") == "TMEM"
    assert sass.classify_sass_opcode("STTM.16dp32bit_t0_t15.x32") == "TMEM"
    assert sass.classify_sass_opcode("UTCATOMSWS.AND") == "TMEM"
    assert sass.classify_sass_opcode("VOTEU.ANY") == "SYNC"
    assert sass.classify_sass_opcode("I2FP.F32.U32") == "FALU"


def test_parse_life_ranges_inherits_cols_for_subfunctions():
    plr = """\
\t.section\t.text.my_kernel,"ax",@progbits
\t// +-------+------+------+-------+
\t// |  GPR  | PRED | UGPR | UPRED |
\t// +-------+------+------+-------+
\t/*0000*/   NOP ;   // |   1   |   0  |   2  |   0   |
\t.type\t$__internal_0_trap,@function
$__internal_0_trap:
\t/*0010*/   BPT.TRAP 0x1 ;   // |   3   |   1  |   0  |   0   |
"""
    res = sass.parse_life_ranges(plr)
    assert res["functions"]["my_kernel"]["peaks"]["GPR"] == 1
    assert res["functions"]["$__internal_0_trap"]["peaks"]["GPR"] == 3
    assert res["functions"]["$__internal_0_trap"]["peaks"]["PRED"] == 1


def test_parse_bbcfg_dominator_backedge():
    # Cold block at lower PC reachable via forward jump from entry is NOT a back-edge.
    dot = """\
digraph CFG {
  subgraph "cluster_fn" {
    cold [label="{0000: NOP}"];
    entry [label="{0010: BRA cold}"];
    entry -> cold;
    loop [label="{0020: BRA loop}"];
    entry -> loop;
    loop -> loop;
  }
}
"""
    res = sass.parse_bbcfg(dot)
    edges = {(e["src"], e["dst"]): e["is_backedge"] for e in res["functions"]["fn"]["edges"]}
    assert edges[("entry", "cold")] is False
    assert edges[("loop", "loop")] is True

    assert sass.classify_sass_opcode("UNKNOWN_OP") == "OTHER"


def test_build_sass_artifact_merges_all_and_matches_json_counts():
    nv_text = _read("nvdisasm_sm100_cute.txt")
    plr_text = _read("nvdisasm_sm100_plr.txt")
    bbcfg_dot = _read("nvdisasm_sm100_bbcfg.dot")
    json_text = _read("nvdisasm_sm100_json.json")

    counts = sass.parse_nvdisasm_json_counts(json_text)
    assert counts == {KERNEL_NAME: 40}

    art = sass.build_sass_artifact(
        nv_text,
        plr_text=plr_text,
        bbcfg_dot=bbcfg_dot,
        json_text=json_text,
        source_regions=[
            {
                "name": "mainloop",
                "file": str(FIXTURES / "cute_loop_fixture.py"),
                "start_line": 8,
                "end_line": 11,
            }
        ],
    )
    assert art["available"] is True
    assert art["target"] == "sm_100a"
    assert len(art["functions"]) == 1

    fn = art["functions"][0]
    assert fn["name"] == KERNEL_NAME
    assert len(fn["instrs"]) == counts[KERNEL_NAME] == 40
    assert fn["live_columns"] == ["GPR", "UGPR"]
    assert fn["peaks"] == {"GPR": 15, "UGPR": 2}
    assert fn["instrs"][0]["live"] == {"GPR": 1, "UGPR": 0}
    assert fn["instrs"][0xF]["live"] == {"GPR": 15, "UGPR": 2}
    # Trailing NOPs past 0180 have no PLR row
    assert fn["instrs"][-1]["opcode"] == "NOP"
    assert fn["instrs"][-1]["live"] == {}

    s = fn["summary"]
    assert s["n_instrs"] == 40
    assert len(s["stall_hist"]) == 16
    assert sum(s["stall_hist"]) == 40
    assert s["total_stall"] == sum(idx * cnt for idx, cnt in enumerate(s["stall_hist"]))
    assert s["class_counts"]["NOP"] == 15
    assert s["class_counts"]["GMEM"] == 9  # 8 LDG.E + 1 STG.E
    assert s["class_counts"]["FALU"] == 4  # 4 FFMA
    assert s["class_counts"]["CTRL"] == 2  # EXIT + BRA
    assert s["yield_count"] > 0
    assert set(s["barrier_counts"].keys()) == {"wr", "rd", "wait"}
    assert list(s["barrier_counts"]["wr"].keys()) == [f"B{i}" for i in range(6)]
    assert s["barrier_counts"]["wr"]["B0"] > 0

    assert art["json_meta"]["counts"] == {KERNEL_NAME: 40}
    assert art["json_meta"]["meta"]["SM"]["version"] == {"major": 10, "minor": 0}
    assert KERNEL_NAME in art["bbcfg"]["functions"]
    assert len(art["regions"]) == 1
    assert art["regions"][0]["name"] == "mainloop"


def test_build_sass_artifact_empty_returns_unavailable():
    art = sass.build_sass_artifact("")
    assert art["available"] is False
    assert art["functions"] == []


def test_parse_life_ranges_inherits_cols_for_subfunctions():
    plr = """\
	.section	.text.my_kernel,"ax",@progbits
	// +-------+------+------+-------+
	// |  GPR  | PRED | UGPR | UPRED |
	// +-------+------+------+-------+
	/*0000*/   NOP ;   // |   1   |   0  |   2  |   0   |
	.type	$__internal_0_trap,@function
$__internal_0_trap:
	/*0010*/   BPT.TRAP 0x1 ;   // |   3   |   1  |   0  |   0   |
"""
    res = sass.parse_life_ranges(plr)
    assert res["functions"]["my_kernel"]["peaks"]["GPR"] == 1
    assert res["functions"]["$__internal_0_trap"]["peaks"]["GPR"] == 3
    assert res["functions"]["$__internal_0_trap"]["peaks"]["PRED"] == 1


def test_parse_bbcfg_dominator_backedge():
    dot = """\
digraph CFG {
  subgraph "cluster_fn" {
    entry [label="{0010: BRA cold}"];
    cold [label="{0000: NOP}"];
    loop [label="{0020: BRA loop}"];
    entry -> cold;
    entry -> loop;
    loop -> loop;
  }
}
"""
    res = sass.parse_bbcfg(dot)
    edges = {(e["src"], e["dst"]): e["is_backedge"] for e in res["functions"]["fn"]["edges"]}
    assert edges[("entry", "cold")] is False
    assert edges[("loop", "loop")] is True

