"""NVIDIA resource-parsing and occupancy tests."""

from __future__ import annotations

import pytest

from claudebolt import resources as R


CUTLASS_KERNEL = (
    "kernel_cutlass_k_dot_tensorptrf32gmemo412814_"
    "tensorptrf32gmemo412814_tensorptrf32gmemo1281_0"
)


# --------------------------------------------------------------------------
# Hardware limits lookup & normalization
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arch,expected_name,expected_smem,expected_warps,expected_blocks",
    [
        ("sm_80", "sm_80", 164 * 1024, 64, 32),
        ("sm_86", "sm_86", 100 * 1024, 48, 16),
        ("sm_89", "sm_89", 100 * 1024, 48, 24),
        ("sm_90", "sm_90", 228 * 1024, 64, 32),
        ("sm_90a", "sm_90a", 228 * 1024, 64, 32),
        ("sm_100", "sm_100", 228 * 1024, 64, 32),
        ("sm_100a", "sm_100a", 228 * 1024, 64, 32),
        ("sm_103", "sm_103", 228 * 1024, 64, 32),
        ("sm_103a", "sm_103a", 228 * 1024, 64, 32),
        ("sm_110", "sm_110", 228 * 1024, 64, 32),
        ("sm_110a", "sm_110a", 228 * 1024, 64, 32),
        ("sm_120", "sm_120", 100 * 1024, 48, 24),
        ("sm_120a", "sm_120a", 100 * 1024, 48, 24),
        ("sm_121", "sm_121", 100 * 1024, 48, 24),
        ("sm_121a", "sm_121a", 100 * 1024, 48, 24),
    ],
)
def test_nv_hw_limits_table(arch, expected_name, expected_smem, expected_warps, expected_blocks):
    lim = R.nv_hw_limits(arch)
    assert lim.name == expected_name
    assert lim.max_smem_per_sm == expected_smem
    assert lim.max_warps_per_sm == expected_warps
    assert lim.max_blocks_per_sm == expected_blocks
    assert lim.regs_per_sm == 65536
    assert lim.reg_alloc_gran == 256
    assert lim.warp_alloc_gran == 4
    assert lim.smem_alloc_gran == 128


@pytest.mark.parametrize(
    "raw,expected_name",
    [
        ("sm_100a", "sm_100a"),
        ("SM100a", "sm_100a"),
        ("compute_100", "sm_100"),
        ("compute_100a", "sm_100a"),
        ("SM80", "sm_80"),
        ("compute_89", "sm_89"),
        (None, "sm_100a"),
    ],
)
def test_nv_hw_limits_normalization(raw, expected_name):
    lim = R.nv_hw_limits(raw)
    assert lim.name == expected_name


def test_nv_hw_limits_unknown_falls_back_to_defaults():
    lim = R.nv_hw_limits("sm_999")
    assert lim.name == "sm_999"
    assert lim.regs_per_sm == 65536
    assert lim.max_smem_per_sm == 228 * 1024


# --------------------------------------------------------------------------
# cuobjdump --dump-resource-usage parsing
# --------------------------------------------------------------------------


def test_parse_cuobjdump_res_usage_fixture(fixtures_dir):
    text = (fixtures_dir / "cuobjdump_res_usage.txt").read_text()
    entries = R.parse_cuobjdump_res_usage(text)
    assert len(entries) == 1
    k = entries[0]
    assert k["name"] == CUTLASS_KERNEL
    assert k["regs"] == 20
    assert k["stack_bytes"] == 0
    assert k["shared_bytes"] == 0
    assert k["local_bytes"] == 0
    assert k["constant"] == {0: 920}
    assert k["const0_bytes"] == 920
    assert k["texture"] == 0
    assert k["surface"] == 0
    assert k["sampler"] == 0
    assert k["global_bytes"] == 0


def test_parse_cuobjdump_res_usage_multiple_functions_and_constants():
    text = """
Resource usage:
 Common:
  GLOBAL:128
 Function k_first:
  REG:64 STACK:16 SHARED:4096 LOCAL:32 CONSTANT[0]:512 CONSTANT[2]:64 TEXTURE:1 SURFACE:2 SAMPLER:3
 Function k_second:
  REG:128 STACK:0 SHARED:16384 LOCAL:0
  CONSTANT[0]:768 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
    entries = R.parse_cuobjdump_res_usage(text)
    assert [e["name"] for e in entries] == ["k_first", "k_second"]
    assert entries[0]["global_bytes"] == 128
    assert entries[0]["regs"] == 64
    assert entries[0]["stack_bytes"] == 16
    assert entries[0]["shared_bytes"] == 4096
    assert entries[0]["local_bytes"] == 32
    assert entries[0]["constant"] == {0: 512, 2: 64}
    assert entries[0]["const0_bytes"] == 512
    assert entries[0]["texture"] == 1
    assert entries[0]["surface"] == 2
    assert entries[0]["sampler"] == 3
    assert entries[1]["shared_bytes"] == 16384
    assert entries[1]["const0_bytes"] == 768
    assert entries[1]["global_bytes"] == 128


def test_parse_cuobjdump_res_usage_empty():
    assert R.parse_cuobjdump_res_usage("") == []
    assert R.parse_cuobjdump_res_usage("nothing relevant here\n") == []


# --------------------------------------------------------------------------
# ptxas -v parsing
# --------------------------------------------------------------------------


def test_parse_ptxas_verbose_fixture(fixtures_dir):
    text = (fixtures_dir / "ptxas_verbose.txt").read_text()
    info = R.parse_ptxas_verbose(text)
    assert list(info.keys()) == [CUTLASS_KERNEL]
    k = info[CUTLASS_KERNEL]
    assert k["arch"] == "sm_100a"
    assert k["regs"] == 20
    assert k["barriers"] == 0
    assert k["stack_bytes"] == 0
    assert k["spill_stores"] == 0
    assert k["spill_loads"] == 0
    assert k["compile_time_ms"] == pytest.approx(2.758)


def test_parse_ptxas_verbose_spills_smem_cmem():
    text = """
ptxas info    : Compiling entry function 'my_spiller' for 'sm_90a'
ptxas info    : Function properties for my_spiller
    64 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads
ptxas info    : Used 255 registers, used 4 barriers, 32768 bytes smem, 512 bytes cmem[0], 16 bytes cmem[2]
"""
    info = R.parse_ptxas_verbose(text)
    assert "my_spiller" in info
    k = info["my_spiller"]
    assert k["arch"] == "sm_90a"
    assert k["stack_bytes"] == 64
    assert k["spill_stores"] == 32
    assert k["spill_loads"] == 48
    assert k["regs"] == 255
    assert k["barriers"] == 4
    assert k["smem_bytes"] == 32768
    assert k["cmem"] == {0: 512, 2: 16}
    assert k["const0_bytes"] == 512


def test_parse_ptxas_verbose_empty():
    assert R.parse_ptxas_verbose("") == {}


# --------------------------------------------------------------------------
# NVIDIA occupancy
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "regs,block_threads,expected_blocks,expected_warps,expected_pct",
    [
        (32, 256, 8, 64, 100.0),
        (64, 256, 4, 32, 50.0),
        (128, 256, 2, 16, 25.0),
        (255, 256, 1, 8, 12.5),
        (255, 128, 2, 8, 12.5),
        (48, 256, 5, 40, 62.5),
        (20, 256, 8, 64, 100.0),
        (0, 256, 8, 64, 100.0),
    ],
)
def test_derive_nv_occupancy_regs_sm100(
    regs, block_threads, expected_blocks, expected_warps, expected_pct
):
    occ = R.derive_nv_occupancy(regs, 0, block_threads, R.nv_hw_limits("sm_100a"))
    assert occ["blocks_per_sm"] == expected_blocks
    assert occ["warps_per_sm"] == expected_warps
    assert occ["occupancy_pct"] == pytest.approx(expected_pct)
    assert occ["reg_cap"] == 255
    assert occ["over_reg_cap"] is False


def test_derive_nv_occupancy_smem_limited():
    lim = R.nv_hw_limits("sm_100a")
    occ = R.derive_nv_occupancy(32, 100 * 1024, 256, lim)
    assert occ["block_lim_smem"] == 2
    assert occ["blocks_per_sm"] == 2
    assert occ["warps_per_sm"] == 16
    assert occ["occupancy_pct"] == pytest.approx(25.0)
    assert occ["limited_by"] == ["smem"]


def test_derive_nv_occupancy_smem_over_block_limit():
    lim = R.nv_hw_limits("sm_86")
    occ = R.derive_nv_occupancy(32, 100 * 1024, 256, lim)  # > 99 KiB per-block cap
    assert occ["block_lim_smem"] == 0
    assert occ["blocks_per_sm"] == 0
    assert occ["warps_per_sm"] == 0
    assert occ["limited_by"] == ["smem"]


def test_derive_nv_occupancy_blocks_limited():
    lim = R.nv_hw_limits("sm_86")
    occ = R.derive_nv_occupancy(16, 0, 32, lim)
    assert occ["block_lim_blocks"] == 16
    assert occ["blocks_per_sm"] == 16
    assert occ["warps_per_sm"] == 16
    assert occ["limited_by"] == ["blocks"]


def test_derive_nv_occupancy_over_reg_cap():
    occ = R.derive_nv_occupancy(256, 0, 256, R.nv_hw_limits("sm_90a"))
    assert occ["over_reg_cap"] is True


# --------------------------------------------------------------------------
# collect_nvidia_resources end-to-end
# --------------------------------------------------------------------------


def test_collect_nvidia_resources_from_fixtures(fixtures_dir):
    res_text = (fixtures_dir / "cuobjdump_res_usage.txt").read_text()
    ptxas_text = (fixtures_dir / "ptxas_verbose.txt").read_text()
    peaks = {CUTLASS_KERNEL: {"gpr": 18, "ugpr": 4, "pred": 2}}

    out = R.collect_nvidia_resources(
        res_text,
        block_threads=256,
        ptxas_log=ptxas_text,
        liveness_peaks=peaks,
    )
    assert out["vendor"] == "nvidia"
    assert out["arch"] == "sm_100a"
    assert out["primary"] == CUTLASS_KERNEL
    assert out["limits"]["max_smem_per_sm"] == 228 * 1024
    assert out["warnings"] == []

    assert len(out["kernels"]) == 1
    k = out["kernels"][0]
    assert k["name"] == CUTLASS_KERNEL
    assert k["regs"] == 20
    assert k["stack_bytes"] == 0
    assert k["shared_bytes"] == 0
    assert k["local_bytes"] == 0
    assert k["const0_bytes"] == 920
    assert k["spill_stores"] == 0
    assert k["spill_loads"] == 0
    assert k["barriers"] == 0
    assert k["peak_live_gpr"] == 18
    assert k["peak_live_ugpr"] == 4
    assert k["peak_live_pred"] == 2
    assert k["occupancy"]["occupancy_pct"] == pytest.approx(100.0)


def test_collect_nvidia_resources_missing_metadata():
    out = R.collect_nvidia_resources("", arch="sm_100a")
    assert out["vendor"] == "nvidia"
    assert out["kernels"] == []
    assert out["warnings"][0]["kind"] == "no_metadata"


def test_collect_nvidia_resources_spill_and_over_reg_cap_warnings():
    res_text = """
Resource usage:
 Common:
  GLOBAL:0
 Function spiller:
  REG:256 STACK:64 SHARED:8192 LOCAL:64 CONSTANT[0]:320 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
    ptxas_text = """
ptxas info    : Compiling entry function 'spiller' for 'sm_90a'
ptxas info    : Function properties for spiller
    64 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 256 registers, used 2 barriers
"""
    out = R.collect_nvidia_resources(res_text, ptxas_log=ptxas_text)
    assert {w["kind"] for w in out["warnings"]} == {"spill", "over_reg_cap"}
    assert all(w["kernel"] == "spiller" for w in out["warnings"])


def test_collect_nvidia_resources_kernel_name_preferred():
    res_text = """
Resource usage:
 Function first_k:
  REG:16 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:0 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function second_k:
  REG:64 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:0 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
    out = R.collect_nvidia_resources(res_text, arch="sm_100a", kernel_name="second_k")
    assert out["primary"] == "second_k"
    assert [k["name"] for k in out["kernels"]] == ["second_k", "first_k"]


def test_amd_collect_resources_has_vendor_amd(kernel_asm):
    out = R.collect_resources(kernel_asm)
    assert out["vendor"] == "amd"


def test_collect_nvidia_resources_ptx_launch_hints_and_dynamic_smem():
    from claudebolt import resources
    ptx = """\
.extern .shared .align 1024 .b8 __dynamic_shmem__0[];
.visible .entry my_k(.param .u64 p0)
.reqntid 128, 1, 1
{
    ret;
}
"""
    res_usage = """\
Function my_k:
 REG:39 STACK:0 SHARED:1024 LOCAL:0 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
    out = resources.collect_nvidia_resources(
        res_usage, arch="sm_100a", ptx_text=ptx, dynamic_smem_bytes=213120
    )
    k = out["kernels"][0]
    assert k["occupancy"]["block_threads"] == 128
    assert k["dynamic_smem_bytes"] == 213120
    assert k["occupancy"]["blocks_per_sm"] == 1
    assert k["occupancy"]["occupancy_pct"] == 6.25
    assert k["occupancy"]["limited_by"] == ["smem"]

    out_unknown = resources.collect_nvidia_resources(res_usage, arch="sm_100a", ptx_text=ptx)
    assert out_unknown["kernels"][0]["shared_is_static_only"] is True
    assert any(w["kind"] == "dynamic_smem" for w in out_unknown["warnings"])


def test_parse_ptx_launch_hints_scopes_extern_shared_per_entry():
    from claudebolt import resources

    ptx = """\
.visible .entry k_dyn(.param .u64 p0)
.reqntid 128, 1, 1
{
    .extern .shared .align 128 .b8 smem[];
    ret;
}

.visible .entry k_static(.param .u64 p0)
.reqntid 256, 1, 1
{
    .shared .align 16 .b8 static_buf[256];
    ret;
}
"""
    hints = resources.parse_ptx_launch_hints(ptx)
    assert hints["k_dyn"]["has_extern_smem"] is True
    assert hints["k_dyn"]["reqntid"] == 128
    assert hints["k_static"]["has_extern_smem"] is False
    assert hints["k_static"]["reqntid"] == 256


