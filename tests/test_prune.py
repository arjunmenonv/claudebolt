"""Tests for `claudebolt.prune`.

Synthetic IR / assembly / disassembly stand in for the multi-megabyte real
artifacts: the slicing logic only cares about ``define`` blocks, ``<sym>:`` /
``.Lfunc_end`` labels and ``<addr> <sym>:`` section headers, which are cheap to
fabricate and unambiguous to assert on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claudebolt import prune

LL = """\
; ModuleID = 'm'
source_filename = "m"
target triple = "amdgcn-amd-amdhsa"
declare void @ext()
define protected amdgpu_kernel void @keepme() {
  ret void
}
define protected amdgpu_kernel void @dropme() {
  ret void
}
!0 = !DIFile(filename: "k.hip.cpp", directory: "/src")
"""

ASM = """\
\t.text
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
\t.globl\tkeepme
\t.p2align\t8
\t.type\tkeepme,@function
keepme:                                 ; @keepme
.Lfunc_begin0:
\t.file\t0 "/build" "/src/kernel.cpp" md5 0xabc
\t.file\t1 "/src" "header.hpp"
\ts_nop 0
.Lfunc_end0:
\t.globl\tdropme
\t.type\tdropme,@function
dropme:                                 ; @dropme
\ts_nop 1
.Lfunc_end1:
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .offset:         0
        .size:           4
        .value_kind:     by_value
    .name:           keepme
    .symbol:         keepme.kd
  - .args:
      - .offset:         0
        .size:           4
        .value_kind:     by_value
    .name:           dropme
    .symbol:         dropme.kd
amdhsa.version:
  - 1
  - 2
\t.end_amdgpu_metadata
"""

DISASM = """\
prog.o:\tfile format elf64-amdgpu
Disassembly of section .text:
0000000000001000 <keepme>:
    s_nop 0
0000000000002000 <dropme>:
    s_nop 1
"""


def test_slice_ll_keeps_only_the_requested_define():
    out = prune.slice_ll(LL, {"keepme"})
    assert "@keepme()" in out
    assert "@dropme()" not in out
    # header, declares and the debug metadata table survive (correlation needs it)
    assert "source_filename" in out
    assert "declare void @ext()" in out
    assert "!DIFile" in out


def test_slice_asm_keeps_body_and_metadata_drops_others():
    out = prune.slice_asm(ASM, {"keepme"})
    assert "keepme:" in out and "s_nop 0" in out
    assert "dropme:" not in out and "s_nop 1" not in out
    # the introducing directives ride along, so it still reads as assembly
    assert ".globl\tkeepme" in out
    # the resource metadata note is preserved, but only the kept kernel's entry
    assert ".amdgpu_metadata" in out and ".end_amdgpu_metadata" in out
    assert ".name:           keepme" in out
    assert ".name:           dropme" not in out
    assert "amdhsa.version:" in out
    # the .file table survives even when the first kernel is pruned — without
    # it .loc directives cannot resolve to source paths and correlation breaks
    assert '.file\t0 "/build"' in out
    assert '.file\t1 "/src"' in out
    assert ".amdgcn_target" in out


def test_slice_disasm_keeps_only_matching_sections():
    out = prune.slice_disasm(DISASM, {"keepme"})
    assert "<keepme>:" in out and "s_nop 0" in out
    assert "<dropme>:" not in out and "s_nop 1" not in out
    assert "file format" in out  # the objdump header is kept


@pytest.fixture
def resources() -> dict:
    return {
        "arch": "gfx1201",
        "limits": {},
        "kernels": [
            {"name": "_Zkeep", "demangled": "conv<Tile_KB64>", "short": "conv<Tile_KB64>"},
            {"name": "_Zdrop", "demangled": "conv<Tile_KB128>", "short": "conv<Tile_KB128>"},
        ],
        "warnings": [
            {"kind": "spill", "kernel": "conv<Tile_KB64>", "text": "x"},
            {"kind": "spill", "kernel": "conv<Tile_KB128>", "text": "y"},
        ],
        "primary": "_Zdrop",
    }


def test_resolve_kernels_matches_demangled_substring(resources):
    matched, unmatched = prune.resolve_kernels(resources["kernels"], ["KB64"])
    assert [k["name"] for k in matched] == ["_Zkeep"]
    assert unmatched == []


def test_resolve_kernels_reports_a_fragment_that_matched_nothing(resources):
    matched, unmatched = prune.resolve_kernels(resources["kernels"], ["KB64, ZZZ"])
    assert [k["name"] for k in matched] == ["_Zkeep"]
    assert unmatched == ["ZZZ"]  # comma-split, and the typo is surfaced


def test_resolve_kernels_plus_is_and_within_a_fragment():
    kernels = [
        {"name": "_Zldspipe", "demangled": "conv<Layer_3x3s1_128, Spl_LdsPipe>", "short": "ls"},
        {"name": "_Zpipev2", "demangled": "conv<Layer_3x3s1_128, Spl_PipeV2>", "short": "p2"},
        {"name": "_Zc256", "demangled": "conv<Layer_3x3s1_256, Spl_LdsPipe>", "short": "c2"},
    ]
    matched, unmatched = prune.resolve_kernels(kernels, ["Layer_3x3s1_128+Spl_LdsPipe"])
    assert [k["name"] for k in matched] == ["_Zldspipe"]  # only the one with BOTH terms
    assert unmatched == []


def test_resolve_kernels_and_or_combine(resources):
    # OR across fragments, AND within one: KB64 alone plus an impossible AND
    matched, unmatched = prune.resolve_kernels(
        resources["kernels"], ["KB64", "Tile_KB128+ZZZ"]
    )
    assert [k["name"] for k in matched] == ["_Zkeep"]
    assert unmatched == ["Tile_KB128+ZZZ"]  # the AND fragment matched nothing


def test_prune_resources_filters_kernels_warnings_and_primary(resources):
    out = prune.prune_resources(resources, {"_Zkeep"})
    assert [k["name"] for k in out["kernels"]] == ["_Zkeep"]
    assert out["primary"] == "_Zkeep"
    assert [w["kernel"] for w in out["warnings"]] == ["conv<Tile_KB64>"]
    # the input is not mutated
    assert len(resources["kernels"]) == 2


def test_prune_run_slices_a_run_directory_in_place(tmp_path, resources):
    d = tmp_path / "run"
    d.mkdir()
    (d / "stage_final.ll").write_text(LL)
    (d / "stage_final.s").write_text(ASM)
    (d / "stage_final.disasm").write_text(DISASM)
    (d / "resources.json").write_text(json.dumps(resources))
    (d / "run.json").write_text(json.dumps({"kernel_name": "conv", "meta": {}}))

    summary = prune.prune_run(d, ["KB64"], regen_viewer=False)

    assert summary["kept_count"] == 1 and summary["total_kernels"] == 2
    assert "@dropme()" not in (d / "stage_final.ll").read_text()
    assert "dropme:" not in (d / "stage_final.s").read_text()
    assert [k["name"] for k in json.loads((d / "resources.json").read_text())["kernels"]] == [
        "_Zkeep"
    ]
    run = json.loads((d / "run.json").read_text())
    assert run["meta"]["kept_kernels"] == ["_Zkeep"]


def test_prune_run_raises_when_nothing_matches(tmp_path, resources):
    d = tmp_path / "run"
    d.mkdir()
    (d / "resources.json").write_text(json.dumps(resources))
    with pytest.raises(ValueError, match="no kernel matched"):
        prune.prune_run(d, ["does-not-exist"], regen_viewer=False)
