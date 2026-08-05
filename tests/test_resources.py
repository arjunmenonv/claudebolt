"""Resource-parsing and occupancy tests (DESIGN.md §10.3, M4)."""

from __future__ import annotations

import pytest

from claudebolt import resources as R


# --------------------------------------------------------------------------
# Metadata parsing
# --------------------------------------------------------------------------


def test_parse_vgpr_sgpr_lds_scratch(fixtures_dir):
    meta = (fixtures_dir / "resources_meta.txt").read_text()
    kernels = R.parse_amdgpu_metadata(meta)
    assert len(kernels) == 1
    k = kernels[0]
    assert k.name == "tiny_add"
    assert k.vgpr == 7
    assert k.agpr == 0  # from `.set tiny_add.num_agpr, 0`
    assert k.sgpr == 11
    assert k.lds_bytes == 0
    assert k.scratch_bytes == 0
    assert k.vgpr_spills == 0 and k.sgpr_spills == 0
    assert k.kernarg_bytes == 288
    assert k.max_flat_workgroup_size == 1024
    assert k.wavefront_size == 32


def test_parse_from_full_assembly(kernel_asm):
    kernels = R.parse_amdgpu_metadata(kernel_asm)
    assert [k.name for k in kernels] == ["tiny_add"]
    assert kernels[0].vgpr == 7
    assert R.parse_target_arch(kernel_asm) == "gfx1201"


def test_parse_handles_missing_metadata():
    assert R.parse_amdgpu_metadata("v_mov_b32 v0, 0\n") == []
    assert R.parse_target_arch("nothing here") is None


def test_collect_resources_reports_missing_metadata():
    out = R.collect_resources("s_endpgm\n")
    assert out["kernels"] == []
    assert any("no .amdgpu_metadata" in w for w in out["warnings"])


def test_collect_resources_payload(kernel_asm):
    out = R.collect_resources(kernel_asm)
    assert out["arch"] == "gfx1201"
    assert out["primary"] == "tiny_add"
    assert out["limits"]["vgpr_per_simd"] == 1536
    assert out["limits"]["vgpr_per_thread_cap"] == 255
    k = out["kernels"][0]
    assert k["vgpr"] == 7
    assert k["occupancy"]["arch"] == "gfx1201"


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------


def _occupancy_reference_reference(vgpr, sgpr, lds, block_threads):
    """Independent transcription of occupancy_reference.py::print_occupancy_stats."""
    SIMDS_PER_WGP, VGPR_PER_SIMD, VGPR_GRAN = 4, 1536, 16
    SGPR_PER_SIMD, SGPR_GRAN, WAVES_PER_SIMD = 800, 16, 16
    LDS_PER_WGP, LDS_GRAN = 128 * 1024, 512

    def roundup(x, g):
        return ((x + g - 1) // g) * g

    warps = max(1, (block_threads + 31) // 32)
    waves_hw = SIMDS_PER_WGP * WAVES_PER_SIMD
    waves_regs = SIMDS_PER_WGP * (VGPR_PER_SIMD // roundup(vgpr, VGPR_GRAN)) if vgpr else waves_hw
    waves_sgpr = SIMDS_PER_WGP * (SGPR_PER_SIMD // roundup(sgpr, SGPR_GRAN)) if sgpr else waves_hw
    blk_regs = waves_regs // warps
    blk_sgpr = waves_sgpr // warps
    blk_lds = LDS_PER_WGP // roundup(lds, LDS_GRAN) if lds else waves_hw
    blk_waves = waves_hw // warps
    blocks = max(0, min(blk_regs, blk_sgpr, blk_lds, blk_waves))
    return blocks, blocks * warps


@pytest.mark.parametrize(
    "vgpr,sgpr,lds,threads",
    [
        (248, 96, 20992, 256),  # the conv kernel's known numbers
        (7, 11, 0, 1024),  # the tiny fixture kernel
        (64, 32, 8192, 512),
        (128, 48, 65536, 256),
        (0, 0, 0, 64),  # nothing recorded -> HW cap only
    ],
)
def test_occupancy_matches_occupancy_reference(vgpr, sgpr, lds, threads):
    got = R.derive_occupancy(vgpr, sgpr, lds, threads)
    blocks, warps = _occupancy_reference_reference(vgpr, sgpr, lds, threads)
    assert got["blocks_per_wgp"] == blocks
    assert got["warps_per_wgp"] == warps


def test_occupancy_derivation_known_conv_numbers():
    """248 VGPR / 20,992 B LDS at 256 threads/block on gfx1201."""
    occ = R.derive_occupancy(vgpr=248, sgpr=96, lds_bytes=20992, block_threads=256)
    assert occ["warps_per_block"] == 8
    # 1536 // roundup(248,16)=256 -> 6 waves/SIMD -> 24 waves/WGP -> 3 blocks
    assert occ["block_lim_regs"] == 3
    # 131072 // 20992 -> 6 blocks
    assert occ["block_lim_lds"] == 6
    assert occ["blocks_per_wgp"] == 3
    assert occ["warps_per_wgp"] == 24
    assert occ["waves_per_simd"] == 6.0
    assert occ["limited_by"] == ["vgpr"]
    # comfortably above the spec's 2-waves/SIMD target, and under the 255 cap
    assert occ["waves_per_simd"] >= 2
    assert occ["over_vgpr_cap"] is False


def test_occupancy_flags_lds_as_the_limiter():
    occ = R.derive_occupancy(vgpr=32, sgpr=32, lds_bytes=64 * 1024, block_threads=256)
    assert occ["limited_by"] == ["lds"]
    assert occ["blocks_per_wgp"] == 2


def test_occupancy_flags_the_vgpr_encoding_cap():
    occ = R.derive_occupancy(vgpr=256, sgpr=32, lds_bytes=0, block_threads=256)
    assert occ["over_vgpr_cap"] is True


def test_hw_limits_lookup():
    assert R.hw_limits("gfx1201") is R.GFX1201
    assert R.hw_limits(None) is R.GFX1201
    unknown = R.hw_limits("gfx942")
    assert unknown.name == "gfx942"
    assert unknown.vgpr_per_simd == 1536  # falls back to the modelled defaults


def test_spill_and_cap_warnings():
    asm = """
	.amdgpu_metadata
---
amdhsa.kernels:
  - .group_segment_fixed_size: 20992
    .max_flat_workgroup_size: 256
    .name:           spiller
    .private_segment_fixed_size: 64
    .sgpr_count:     96
    .sgpr_spill_count: 4
    .symbol:         spiller.kd
    .vgpr_count:     256
    .vgpr_spill_count: 12
    .wavefront_size: 32
amdhsa.target:   amdgcn-amd-amdhsa--gfx1201
...
	.end_amdgpu_metadata
"""
    out = R.collect_resources(asm)
    joined = " ".join(out["warnings"])
    assert "register spilling detected" in joined
    assert "encoding cap" in joined
    assert out["kernels"][0]["scratch_bytes"] == 64
    assert out["kernels"][0]["lds_bytes"] == 20992


def test_block_threads_override_beats_max_flat_workgroup_size(kernel_asm):
    default = R.collect_resources(kernel_asm)["kernels"][0]["occupancy"]
    override = R.collect_resources(kernel_asm, block_threads=64)["kernels"][0]["occupancy"]
    assert default["block_threads"] == 1024  # .max_flat_workgroup_size
    assert override["block_threads"] == 64
    assert override["warps_per_block"] == 2
