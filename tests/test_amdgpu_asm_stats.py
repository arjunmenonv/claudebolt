"""Structural asm/MCA statistics (scripts/amdgpu_asm_stats.py).

These are the reproducible replacement for eyeballing ``stage_final.s`` in the
viewer.  The fixture below is a hand-computed miniature kernel: an MCA-marked
mainloop that interleaves ``ds_load`` / ``v_wmma`` / ``ds_store`` followed by a
divergent ``if(cond){ global_store }`` drain guarded by ``saveexec`` /
``s_cbranch_execz`` / exec-restore.  Every asserted number is derived by hand
from that text, so a regression in the classifier or the block splitter shows
up as a concrete mismatch.
"""

from __future__ import annotations

import json

import pytest

from scripts import amdgpu_asm_stats as A


# A miniature but structurally faithful gfx1201 kernel.
KERNEL_ASM = (
    "myk:                                    ; @myk\n"
    "\ts_load_b32 s0, s[0:1], 0x0\n"
    "\t# LLVM-MCA-BEGIN mainloop\n"
    ".LBB0_1:\n"
    "\tds_load_b128 v[4:7], v0\n"
    "\tv_wmma_f16_16x16x16_f16 v[8:15], v[4:7], v[16:23], v[8:15]\n"
    "\tv_wmma_f16_16x16x16_f16 v[8:15], v[4:7], v[16:23], v[8:15]\n"
    "\ts_wait_loadcnt 0x0\n"
    "\tds_store_b128 v0, v[8:11]\n"
    "\tv_add_f32_e32 v2, v2, v3\n"
    "\ts_add_i32 s2, s2, -1\n"
    "\ts_cbranch_scc1 .LBB0_1\n"
    "\t# LLVM-MCA-END\n"
    "\ts_and_saveexec_b32 s4, s5\n"
    "\ts_cbranch_execz .LBB0_3\n"
    "\tglobal_store_b64 v[0:1], v[8:9], off\n"
    ".LBB0_3:\n"
    "\ts_or_b32 exec_lo, exec_lo, s4\n"
    "\ts_endpgm\n"
    ".Lfunc_end0:\n"
    "\t.amdgpu_metadata\n"
    "amdhsa.kernels: []\n"
)


# --------------------------------------------------------------------------
# classify(): opcode-family bucketing, nothing kernel-specific
# --------------------------------------------------------------------------


@pytest.mark.parametrize("line,expected", [
    ("v_wmma_f16_16x16x16_f16 v[8:15], v[4:7], v[16:23], v[8:15]", A.MMA),
    ("v_mfma_f32_16x16x16f16 a[0:3], v[0:1], v[2:3], a[0:3]", A.MMA),
    ("v_dot2_f32_f16 v0, v1, v2, v3", A.DOT),
    ("v_dual_dot2acc_f32_f16 v0, v1, v2 :: v_dual_mov_b32 v3, 0", A.DOT),
    ("ds_load_b128 v[4:7], v0", A.LDS_LOAD),
    ("ds_store_b128 v0, v[8:11]", A.LDS_STORE),
    ("global_load_b128 v[4:7], v[0:1], off", A.G_LOAD),
    ("global_store_b64 v[0:1], v[8:9], off", A.G_STORE),
    ("buffer_load_b32 v0, v1, s[0:3], 0 offen", A.G_LOAD),
    ("s_wait_loadcnt 0x0", A.WAIT),
    ("s_waitcnt vmcnt(0)", A.WAIT),
    ("s_barrier", A.BARRIER),
    ("s_branch .LBB0_5", A.BRANCH),
    ("s_cbranch_execz .LBB0_5", A.BRANCH),
    ("s_endpgm", A.BRANCH),
    ("s_and_saveexec_b32 s4, s5", A.EXEC),
    ("s_or_b32 exec_lo, exec_lo, s4", A.EXEC),
    ("s_add_i32 s2, s2, -1", A.SALU),
    ("v_add_f32_e32 v2, v2, v3", A.VALU),
    ("", A.OTHER),
])
def test_classify_families(line, expected):
    assert A.classify(line) == expected


def test_dual_mov_is_valu_not_dot():
    assert A.classify("v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v1, 0") == A.VALU


# --------------------------------------------------------------------------
# parse_blocks(): true basic blocks (split at labels and after branches)
# --------------------------------------------------------------------------


def _blocks():
    lines = A.mca._kernel_region_lines(KERNEL_ASM, "myk")
    return A.parse_blocks(lines)


def test_parse_blocks_boundaries_and_roles():
    blocks = _blocks()
    roles = [b.role for b in blocks]
    sizes = [b.size for b in blocks]
    assert sizes == [1, 8, 2, 1, 2]
    assert roles == ["salu", "mma+mem", "control", "global", "control"]
    # the mainloop block carries both compute and memory -> interleaved
    loop = blocks[1]
    assert loop.label == ".LBB0_1"
    assert loop.counts[A.MMA] == 2
    assert loop.counts[A.LDS_LOAD] == 1 and loop.counts[A.LDS_STORE] == 1


def test_parse_blocks_skips_mca_marker_comments():
    # `# LLVM-MCA-BEGIN/END` lines must never count as instructions
    for b in _blocks():
        assert not any(i.startswith("#") for i in b.insns)


def test_bb_stats_headline_numbers():
    bb = A.bb_stats(_blocks())
    assert bb["n_nonempty"] == 5
    assert bb["size"]["max"] == 8
    assert bb["mma_plus_mem"] == 1
    assert bb["mma_only"] == 0
    assert bb["roles"]["control"] == 2
    assert bb["largest"][0]["label"] == ".LBB0_1"


# --------------------------------------------------------------------------
# region selection matches claudebolt.mca (marker > mainloop > kernel)
# --------------------------------------------------------------------------


def test_region_auto_picks_the_mca_marker():
    stream, info = A.region_stream(KERNEL_ASM, "myk", "auto")
    assert info.get("label") == "mainloop"
    # marker body strips the label and the drain guards that follow END
    assert len(stream) == 8
    assert not any(A.mca._LABEL_RE.match(s) for s in stream)  # labels stripped
    assert not any("saveexec" in s for s in stream)


# --------------------------------------------------------------------------
# (b) branch / EXEC inventory — region vs whole kernel
# --------------------------------------------------------------------------


def test_branch_inventory_region_excludes_drain_guards():
    stream, _ = A.region_stream(KERNEL_ASM, "myk", "auto")
    inv = A.branch_inventory(stream)
    assert inv["saveexec"] == 0          # the if-guard lives after the marker
    assert inv["cbranch_execz"] == 0
    assert inv["cbranch_scc1"] == 1      # the loop back-edge
    assert inv["total_branches"] == 1


def test_branch_inventory_whole_kernel_sees_the_guards():
    stream, _ = A.region_stream(KERNEL_ASM, "myk", "kernel")
    inv = A.branch_inventory(stream)
    assert inv["saveexec"] == 1
    assert inv["cbranch_execz"] == 1
    assert inv["exec_restore"] == 1      # s_or_b32 exec_lo, exec_lo, s4


# --------------------------------------------------------------------------
# (c) class mix
# --------------------------------------------------------------------------


def test_class_mix_of_the_mainloop():
    stream, _ = A.region_stream(KERNEL_ASM, "myk", "auto")
    mix = A.class_mix(stream)
    assert mix["total"] == 8
    assert mix["mma"] == 2
    assert mix["lds"] == 2 and mix["global"] == 0
    assert mix["mma_pct"] == pytest.approx(25.0)
    assert mix["counts"][A.MMA] == 2


# --------------------------------------------------------------------------
# (d) interleaving / adjacency / drain tail
# --------------------------------------------------------------------------


def test_interleaving_metrics():
    stream, _ = A.region_stream(KERNEL_ASM, "myk", "auto")
    il = A.interleaving(stream, window=4)
    assert il["n_mma"] == 2
    # both WMMA ops sit within 1-2 instrs of an LDS op
    assert il["nearest_lds"]["min"] == 1
    assert il["nearest_lds"]["max"] == 2
    assert il["nearest_lds"]["frac_within_window"] == pytest.approx(1.0)
    assert il["nearest_global"] == {"n": 0}   # no global op in the marked loop
    assert il["longest_mma_run"] == 2
    # after the last WMMA: wait, ds_store, v_add, s_add, s_cbranch => 5
    tail = il["tail_after_last_mma"]
    assert tail["total"] == 5
    assert tail["lds"] == 1 and tail["valu"] == 1 and tail["branch"] == 1


# --------------------------------------------------------------------------
# drivers
# --------------------------------------------------------------------------


def test_analyze_asm_end_to_end():
    res = A.analyze_asm(KERNEL_ASM, kernel=None, region="auto", window=4)
    assert res["kernel"] == "myk"
    assert res["n_kernels_in_tu"] == 1
    assert res["bb"]["mma_plus_mem"] == 1
    assert res["mix"]["mma"] == 2
    assert res["interleave"]["longest_mma_run"] == 2
    # the report renders without raising and mentions each section
    txt = A.report(res, "fixture")
    for tag in ("(a) basic blocks", "(b) branch", "(c) region", "(d) MMA"):
        assert tag in txt


def test_analyze_mca_json(tmp_path):
    doc = {
        "region": {"label": "mainloop"},
        "instructions": [
            {"text": "ds_load_b128 v[4:7], v0"},
            {"text": "v_wmma_f16_16x16x16_f16 v[8:15], v[4:7], v[16:23], v[8:15]"},
            {"text": "global_store_b64 v[0:1], v[8:9], off"},
        ],
    }
    p = tmp_path / "mca.json"
    p.write_text(json.dumps(doc))
    res = A.analyze_input(p, None, "auto", 4)
    assert "note" in res["bb"]                     # no BB structure from json
    assert res["mix"]["mma"] == 1
    assert res["mix"]["global"] == 1
    assert res["interleave"]["nearest_global"]["min"] == 1


def test_list_kernels(capsys):
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "stage_final.s")
        with open(s, "w") as f:
            f.write(KERNEL_ASM)
        assert A.main([d, "--list-kernels"]) == 0
    assert "myk" in capsys.readouterr().out


def test_compare_smoke(capsys):
    import tempfile, os
    paths = []
    for name in ("a", "b"):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "stage_final.s"), "w") as f:
            f.write(KERNEL_ASM)
        paths.append(d)
    assert A.main(["--compare", *paths]) == 0
    out = capsys.readouterr().out
    assert "compare" in out and "interleaving" in out
