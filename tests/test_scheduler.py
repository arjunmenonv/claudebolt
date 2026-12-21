"""Unit tests for the machine-scheduler trace parser and artifact builder.

These need no ROCm and no ``llc``: they run against a checked-in slice of a real
``llc -debug-only=machine-scheduler`` trace (``fixtures/sched_trace_mainloop.txt``)
captured from the ldspipe conv kernel — two regions bracketed by the
``# LLVM-MCA-BEGIN/-END mainloop_ldspipe`` markers.
"""

from __future__ import annotations

from claudebolt import scheduler as sch

from .conftest import FIXTURES, fixture_text

TRACE = "sched_trace_mainloop.txt"


def _regions():
    return sch.parse_trace(fixture_text(TRACE).splitlines())


# --------------------------------------------------------------------------
# parse_trace
# --------------------------------------------------------------------------

def test_parses_expected_regions():
    regions = _regions()
    assert len(regions) == 2
    bbs = {r["bb"] for r in regions}
    assert bbs == {76, 79}
    for r in regions:
        assert r["kernel"].startswith("_ZN4conv")
        assert r["region_instrs"] is not None


def test_su_fields_populated():
    r = next(r for r in _regions() if r["bb"] == 76)
    assert len(r["sus"]) == 12
    su0 = r["sus"][0]
    # real values from the fixture
    assert su0["id"] == 0
    assert su0["opcode"] == "S_ADD_I32"
    assert su0["latency"] == 2
    assert su0["depth"] == 0
    assert su0["height"] == 14
    assert su0["loc"] == "include/conv_kernel.hpp:939:34"
    assert su0["rp_diff"]  # non-empty pressure-diff string
    # every SU carries integer latency/depth/height or None, never crashes
    for su in r["sus"]:
        assert su["latency"] is None or isinstance(su["latency"], int)


def test_edges_have_direction_kind_and_latency():
    r = next(r for r in _regions() if r["bb"] == 76)
    assert r["edges"], "region should have DAG edges"
    e = r["edges"][0]
    assert set(e) >= {"src", "dst", "kind", "latency", "artificial"}
    assert any(edge["kind"] == "Data" for edge in r["edges"])
    # successors of a real SU point forward to SU ids or the Exit sentinel
    assert all(isinstance(edge["latency"], int) for edge in r["edges"])


def test_final_schedule_is_a_permutation_of_sus():
    r = next(r for r in _regions() if r["bb"] == 76)
    assert len(r["schedule"]) == len(r["sus"])
    assert set(r["schedule"]) == {su["id"] for su in r["sus"]}


def test_decisions_capture_ready_cands_and_pick():
    r = next(r for r in _regions() if r["bb"] == 76)
    assert r["decisions"]
    # at least one decision names a chosen SU and a candidate with a reason
    with_pick = [d for d in r["decisions"] if d["scheduled"] is not None]
    assert with_pick
    d = with_pick[0]
    assert isinstance(d["scheduled"], int)
    assert all("su" in c and "reason" in c for c in d["cands"])
    # ready queues are lists of SU ids keyed by queue name (TopQ.A/BotQ.A/...)
    assert all(isinstance(v, list) for v in d["ready"].values())


def test_markers_detected():
    regions = _regions()
    begin = [m for r in regions for m in r["markers"] if m["kind"] == "begin"]
    end = [m for r in regions for m in r["markers"] if m["kind"] == "end"]
    assert len(begin) == 1 and len(end) == 1
    assert begin[0]["name"] == "mainloop_ldspipe"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def test_opcode_extraction():
    assert sch.opcode("%1:sgpr_256 = S_LOAD_DWORDX8_IMM %2:sgpr_64, 0, 0") == "S_LOAD_DWORDX8_IMM"
    assert sch.opcode("S_CMP_GE_I32 %1, %2, implicit-def $scc") == "S_CMP_GE_I32"
    assert sch.opcode("%3:vgpr_32 = nsw V_ADD_U32_e64 %4, %5, 0, implicit $exec") == "V_ADD_U32_e64"
    assert sch.opcode("$exec_lo = S_MOV_B32_term %6") == "S_MOV_B32_term"


def test_parse_loc_and_inline_stack():
    mi = "%1 = FOO, debug-location !88; include/a.hpp:945:37 @[ include/b.hpp:539:13 @[ include/c.hpp:1586:5 ] ]"
    loc, stack = sch.parse_loc(mi)
    assert loc == "include/a.hpp:945:37"
    assert stack == ["include/b.hpp:539:13", "include/c.hpp:1586:5"]
    assert sch.parse_loc("%1 = V_MOV_B32_e32 0, implicit $exec") == (None, [])


# --------------------------------------------------------------------------
# scope_regions
# --------------------------------------------------------------------------

def test_scope_keeps_marked_regions():
    kept = sch.scope_regions(_regions())
    assert {r["bb"] for r in kept} == {76, 79}
    assert all(r["mca_region"] == "mainloop_ldspipe" for r in kept)


def test_scope_fallback_when_no_markers():
    regions = _regions()
    for r in regions:
        r["markers"] = []
    kept = sch.scope_regions(regions)
    # no markers -> single largest region per kernel
    assert len(kept) == 1
    assert kept[0]["bb"] == 76  # the 12-SU region beats the 3-SU one
    assert "auto" in kept[0]["mca_region"]


def test_scope_dedupes_reschedule_stages():
    # two stages of the same (kernel, bb) collapse to the last occurrence
    regions = _regions()
    first = next(r for r in regions if r["bb"] == 76)
    stage2 = dict(first)
    stage2["schedule"] = list(reversed(first["schedule"]))
    stage2["markers"] = first["markers"]
    kept = sch.scope_regions(regions + [stage2])
    bb76 = [r for r in kept if r["bb"] == 76]
    assert len(bb76) == 1
    # the last stage's order wins (then trimmed to the SUs after the BEGIN marker)
    marker_pos = stage2["schedule"].index(first["markers"][0]["su"])
    assert bb76[0]["schedule"] == stage2["schedule"][marker_pos + 1:]


# --------------------------------------------------------------------------
# verify_schedule
# --------------------------------------------------------------------------

_ASM = """
foo:
  # LLVM-MCA-BEGIN mainloop
  s_add_u32 s0, s1, s2
  v_wmma_f16 v0, v1, v2
  s_wait_alu 0
  # LLVM-MCA-END mainloop
"""


def test_verify_identical_is_one():
    v = sch.verify_schedule(_ASM, _ASM)
    assert v["available"] and v["ratio"] == 1.0
    assert v["n_debug"] == v["n_shipped"] == 3


def test_verify_partial_mismatch_below_one():
    changed = _ASM.replace("s_wait_alu 0", "s_nop 0\n  s_endpgm")
    v = sch.verify_schedule(changed, _ASM)
    assert v["available"] and 0.0 < v["ratio"] < 1.0


def test_verify_unavailable_without_markers():
    v = sch.verify_schedule("s_nop 0\n", "s_nop 0\n")
    assert v["available"] is False
    assert "mainloop" in v["reason"]


# --------------------------------------------------------------------------
# build_artifact + source resolver
# --------------------------------------------------------------------------

def test_src_resolver_matches_correlation_keys():
    corr = [
        "/home/x/conv/include/conv_kernel.hpp:939",
        "/home/x/conv/include/conv_ops.hpp:239",
    ]
    resolve = sch._src_resolver(corr)
    # relative trace loc resolves to the absolute correlation key
    assert resolve("include/conv_kernel.hpp:939:34") == corr[0]
    # unknown line falls back to the relative path:line so the SU still shows
    assert resolve("include/conv_kernel.hpp:9999:1") == "include/conv_kernel.hpp:9999"
    assert resolve(None) is None


def test_scope_regions_trims_to_marker_bracket():
    # the BEGIN region of the fixture holds 11 prologue SUs scheduled before the
    # marker: they are outside the bracket and must be hidden, not shown as
    # mainloop work (on a branch-free kernel this is the whole prologue)
    kept = sch.scope_regions(_regions())
    begin = next(r for r in kept if r["bb"] == 76)
    assert begin["trimmed"] == 11 and len(begin["sus"]) == 1
    assert all(e["src"] in {su["id"] for su in begin["sus"]} for e in begin["edges"])


def test_build_artifact_indexes_sus_by_source():
    # marker-free copies so no SU is trimmed away by the bracket
    kept = [dict(r, markers=[]) for r in _regions()]
    corr = ["/home/x/conv/include/conv_kernel.hpp:939"]
    art = sch.build_artifact(
        kept, {"available": False}, arch="gfx1201", llc="/x/llc", corr_keys=corr
    )
    assert art["available"] and art["arch"] == "gfx1201"
    assert art["kernels"]
    # the resolved correlation key indexes at least one SU
    assert art["src_index"].get("/home/x/conv/include/conv_kernel.hpp:939")
    # every SU has a globally-unique gid
    gids = [su["gid"] for k in art["kernels"] for r in k["regions"] for su in r["sus"]]
    assert len(gids) == len(set(gids))


def test_build_artifact_caps_decisions():
    kept = sch.scope_regions(_regions())
    art = sch.build_artifact(
        kept, {"available": False}, arch="gfx1201", llc="/x/llc",
        max_decisions_per_region=2,
    )
    for k in art["kernels"]:
        for r in k["regions"]:
            assert len(r["decisions"]) <= 2
            assert r["n_decisions"] >= len(r["decisions"])


# --------------------------------------------------------------------------
# collector guards (no llc needed)
# --------------------------------------------------------------------------

def test_build_skips_without_ll(tmp_path):
    data = sch.build(tmp_path)
    assert data["available"] is False
    assert "stage_final.ll" in data["reason"]


def test_build_skips_without_llc(tmp_path, monkeypatch):
    (tmp_path / "stage_final.ll").write_text("; ir\n")
    monkeypatch.delenv(sch.LLC_ENV, raising=False)
    monkeypatch.setattr(sch, "find_llc", lambda explicit=None: None)
    data = sch.build(tmp_path)
    assert data["available"] is False
    assert "llc" in data["reason"]


def test_fixture_is_checked_in():
    assert (FIXTURES / TRACE).is_file()


# --------------------------------------------------------------------------
# viewer integration
# --------------------------------------------------------------------------

def test_viewer_picks_up_scheduler_json(tmp_path):
    import json

    from claudebolt import viewer

    kept = sch.scope_regions(_regions())
    art = sch.build_artifact(
        kept, sch.verify_schedule(_ASM, _ASM), arch="gfx1201", llc="/x/llc"
    )
    (tmp_path / "run.json").write_text(json.dumps({"backend": "hip"}))
    (tmp_path / "scheduler.json").write_text(json.dumps(art))

    model = viewer.build_model(tmp_path)
    assert model["scheduler"]["available"] is True
    html = viewer.render_html(model)
    assert 'data-p="scheduler"' in html          # top-level tab
    assert 'id="scheduler"' in html               # panel
    assert "renderScheduler" in html              # renderer present


def test_viewer_without_scheduler_json(tmp_path):
    import json

    from claudebolt import viewer

    (tmp_path / "run.json").write_text(json.dumps({"backend": "hip"}))
    model = viewer.build_model(tmp_path)
    assert model["scheduler"] is None
    # the tab still exists; its renderer shows the opt-in hint at runtime
    assert 'data-p="scheduler"' in viewer.render_html(model)


# ---- toolchain version check -------------------------------------------------
from claudebolt.scheduler import _parse_version_string, toolchain_check  # noqa: E402


def test_parse_version_string_clang_and_llc():
    c = _parse_version_string(
        "HIP version: 7.13.99004 AMD clang version 23.0.0git "
        "(https://github.com/ROCm/llvm-project.git 43215c73116c407735c85a180d174f718798c328+PATCHED:2506c552d8428e2cc1778bef048b20f818e06bb3)",
        "/opt/rocm/bin/hipcc")
    assert c["major"] == 23 and c["version"] == "23.0.0git"
    assert c["hash"] == "43215c73116c407735c85a180d174f718798c328"
    l = _parse_version_string("AOMP-24.0-80 Source ID:24.0-80-36357b LLVM version 24.0.0git Optimized build with assertions.", "llc")
    assert l["major"] == 24 and l["hash"] is None


def test_toolchain_check_uses_recorded_compiler_version(tmp_path):
    # llc path that does not exist -> llc fields None, compiler from the recorded string
    t = toolchain_check("/nonexistent/hipcc", str(tmp_path / "llc"),
                        compiler_version="AMD clang version 23.0.0git (x 43215c73116c407735c85a180d174f718798c328)")
    assert t["compiler"]["major"] == 23
    assert t["llc"]["major"] is None
    assert t["major_match"] is False and t["hash_match"] is None


def test_kbb_header_accepts_ir_block_name_suffix():
    for line in ("kern:%bb.5", "kern:%bb.5 for.body52", "kern:%bb.5   for.body52  "):
        m = sch._KBB_RE.match(line)
        assert m and m["kernel"] == "kern" and m["bb"] == "5"
    assert not sch._KBB_RE.match("  kern:%bb.5")


def test_trim_to_markers_sequential_pairs_keeps_both():
    r = {
        "sus": [{"id": i} for i in range(6)],
        "edges": [],
        "schedule": [0, 1, 2, 3, 4, 5],
        "decisions": [],
        "markers": [
            {"kind": "begin", "name": "a", "su": 0},
            {"kind": "end", "name": "a", "su": 2},
            {"kind": "begin", "name": "b", "su": 3},
            {"kind": "end", "name": "b", "su": 5},
        ],
    }
    trimmed = sch._trim_to_markers(r)
    assert [s["id"] for s in trimmed["sus"]] == [1, 4]


def test_verify_schedule_scopes_to_target_kernel():
    asm_a = """\
k_a:
    # LLVM-MCA-BEGIN mainloop
    v_add_f32 v0, v1, v2
    # LLVM-MCA-END mainloop
.Lfunc_end0:
k_b:
    # LLVM-MCA-BEGIN mainloop
    s_nop 0
    s_nop 0
    s_nop 0
    # LLVM-MCA-END mainloop
.Lfunc_end1:
"""
    asm_b = """\
k_a:
    # LLVM-MCA-BEGIN mainloop
    v_add_f32 v0, v1, v2
    # LLVM-MCA-END mainloop
.Lfunc_end0:
k_b:
    # LLVM-MCA-BEGIN mainloop
    v_mul_f32 v0, v1, v2
    # LLVM-MCA-END mainloop
.Lfunc_end1:
"""
    v = sch.verify_schedule(asm_a, asm_b, kernel="k_a")
    assert v["available"] is True
    assert v["ratio"] == 1.0

