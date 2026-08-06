"""Kernel resource usage (VGPR/SGPR/LDS/scratch) and static occupancy.

Resource numbers are read straight out of the ``.amdgpu_metadata`` YAML note
that ``hipcc -S`` embeds in the GCN assembly, plus the ``.set <kernel>.num_*``
symbols the assembler emits next to it.

The occupancy model is a deliberate transcription of
``project/conv/python/scripts/occupancy_reference.py::print_occupancy_stats`` so the
banner in the viewer and the rocprof-derived table agree by construction
(DESIGN.md §8 "Verification").
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any


# --------------------------------------------------------------------------
# Hardware limits
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HwLimits:
    """Per-target hardware limits used by the occupancy model."""

    name: str
    simds_per_wgp: int = 4
    vgpr_per_simd: int = 1536
    vgpr_alloc_gran: int = 16
    vgpr_per_thread_cap: int = 255
    sgpr_per_simd: int = 800
    sgpr_alloc_gran: int = 16
    waves_per_simd: int = 16
    lds_per_wgp: int = 128 * 1024
    lds_alloc_gran: int = 512
    wave_size: int = 32


#: gfx1201 / RDNA4 GPU (RDNA4) — see conv/design/spec.md "Hardware details".
GFX1201 = HwLimits(name="gfx1201")

_HW_LIMITS: dict[str, HwLimits] = {
    "gfx1200": HwLimits(name="gfx1200"),
    "gfx1201": GFX1201,
}


def hw_limits(arch: str | None) -> HwLimits:
    """Limits for `arch`, defaulting to the gfx1201 model."""
    if not arch:
        return GFX1201
    return _HW_LIMITS.get(arch, HwLimits(name=arch))


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

# the first key of a kernel entry shares its line with the YAML "- " bullet
_META_KEY_RE = re.compile(r"^\s*(?:-\s+)?\.(?P<key>[a-z0-9_]+):\s*(?P<val>\S.*?)\s*$")
_SET_RE = re.compile(r"^\s*\.set\s+(?P<kernel>[\w$.]+)\.(?P<key>\w+),\s*(?P<val>-?\d+)\s*$")

#: metadata keys we lift into resources.json
_KERNEL_KEYS = {
    "name": str,
    "symbol": str,
    "sgpr_count": int,
    "vgpr_count": int,
    "agpr_count": int,
    "sgpr_spill_count": int,
    "vgpr_spill_count": int,
    "group_segment_fixed_size": int,
    "private_segment_fixed_size": int,
    "kernarg_segment_size": int,
    "max_flat_workgroup_size": int,
    "wavefront_size": int,
    "workgroup_processor_mode": int,
    "uses_dynamic_stack": str,
}


# --------------------------------------------------------------------------
# Symbol names
# --------------------------------------------------------------------------

#: tools that turn `_ZN4conv11conv_kernelI...` back into C++, in preference order
_DEMANGLERS = ("llvm-cxxfilt", "c++filt")


def demangle(names: Sequence[str]) -> dict[str, str]:
    """Map each Itanium-mangled name in `names` to its C++ spelling.

    One subprocess for the whole batch: a templated kernel file has hundreds of
    instantiations, and the viewer is unreadable while they are all mangled.
    Names that cannot be demangled map to themselves.
    """
    out = {n: n for n in names}
    wanted = [n for n in dict.fromkeys(names) if n.startswith("_Z")]
    if not wanted:
        return out
    for tool in _DEMANGLERS:
        exe = shutil.which(tool)
        if not exe:
            continue
        try:
            proc = subprocess.run(
                [exe],
                input="\n".join(wanted),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        lines = proc.stdout.split("\n")
        if len(lines) < len(wanted):
            continue
        for mangled, plain in zip(wanted, lines):
            plain = plain.strip()
            if plain:
                out[mangled] = plain
        break
    return out


def short_name(demangled: str) -> str:
    """A compact label: no return type, no parameters, no namespaces.

    ``void conv::conv_kernel<conv::ConvKernel<conv::Layer_3x3s1_128, ...>>(...)``
    becomes ``conv_kernel<ConvKernel<Layer_3x3s1_128, ...>>``, which is what
    actually distinguishes one instantiation from another.
    """
    s = demangled.strip()
    # drop the trailing parameter list, matching from the right so the template
    # arguments (which contain their own parentheses) survive
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        if s[i] == ")":
            depth += 1
        elif s[i] == "(":
            depth -= 1
            if depth == 0:
                s = s[:i]
                break
    # a leading return type is everything before the last top-level space
    depth = 0
    cut = 0
    for i, ch in enumerate(s):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == " " and depth == 0:
            cut = i + 1
    s = s[cut:]
    s = re.sub(r"\b[A-Za-z_]\w*::", "", s)
    # GNU c++filt writes `> > >` where llvm-cxxfilt writes `>>>`; normalise so
    # the label does not depend on which demangler the host happens to have
    while "> >" in s:
        s = s.replace("> >", ">>")
    return s.strip() or demangled


@dataclass
class KernelResources:
    """Resource usage of one kernel symbol."""

    name: str = ""
    demangled: str = ""
    short: str = ""
    vgpr: int = 0
    agpr: int = 0
    sgpr: int = 0
    vgpr_spills: int = 0
    sgpr_spills: int = 0
    lds_bytes: int = 0
    scratch_bytes: int = 0
    kernarg_bytes: int = 0
    max_flat_workgroup_size: int = 0
    wavefront_size: int = 32
    occupancy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(kind, raw: str):
    raw = raw.strip()
    if kind is int:
        try:
            return int(raw)
        except ValueError:
            return 0
    return raw


def parse_amdgpu_metadata(asm_text: str) -> list[KernelResources]:
    """Extract per-kernel resource usage from GCN assembly (or a metadata note).

    Returns one `KernelResources` per kernel found; an empty list if `asm_text`
    carries no ``.amdgpu_metadata`` note.
    """
    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_meta = False
    in_args = False

    for line in asm_text.split("\n"):
        stripped = line.strip()
        if stripped.startswith(".amdgpu_metadata"):
            in_meta = True
            continue
        if stripped.startswith(".end_amdgpu_metadata"):
            in_meta = False
            continue
        if not in_meta:
            continue

        if stripped.startswith("- .args:") or stripped == ".args:":
            in_args = True
            continue
        # a new kernel entry starts with "- .<key>:" at 2-space indent
        if re.match(r"^\s{0,4}-\s+\.\w+:", line) and not in_args:
            cur = {}
            kernels.append(cur)
        if in_args and re.match(r"^\s{2,4}\.\w+:", line):
            in_args = False  # back out to kernel-level keys

        m = _META_KEY_RE.match(line)
        if not m:
            continue
        key = m.group("key")
        if key not in _KERNEL_KEYS or in_args:
            continue
        if cur is None:
            cur = {}
            kernels.append(cur)
        if key == "name" and "name" in cur:
            cur = {}
            kernels.append(cur)
        cur[key] = _coerce(_KERNEL_KEYS[key], m.group("val"))

    # `.set <kernel>.num_agpr, N` etc. carry numbers the YAML note omits
    sets: dict[str, dict[str, int]] = {}
    for line in asm_text.split("\n"):
        m = _SET_RE.match(line)
        if m:
            sets.setdefault(m.group("kernel"), {})[m.group("key")] = int(m.group("val"))

    out: list[KernelResources] = []
    for k in kernels:
        if not k.get("name"):
            continue
        extra = sets.get(k["name"], {})
        out.append(
            KernelResources(
                name=k["name"],
                vgpr=int(k.get("vgpr_count", extra.get("num_vgpr", 0))),
                agpr=int(extra.get("num_agpr", k.get("agpr_count", 0))),
                sgpr=int(k.get("sgpr_count", extra.get("numbered_sgpr", 0))),
                vgpr_spills=int(k.get("vgpr_spill_count", 0)),
                sgpr_spills=int(k.get("sgpr_spill_count", 0)),
                lds_bytes=int(k.get("group_segment_fixed_size", 0)),
                scratch_bytes=int(
                    k.get("private_segment_fixed_size", extra.get("private_seg_size", 0))
                ),
                kernarg_bytes=int(k.get("kernarg_segment_size", 0)),
                max_flat_workgroup_size=int(k.get("max_flat_workgroup_size", 0)),
                wavefront_size=int(k.get("wavefront_size", 32)),
            )
        )
    return out


def parse_target_arch(asm_text: str) -> str | None:
    """Read the target arch out of ``amdhsa.target: amdgcn-amd-amdhsa--gfx1201``."""
    m = re.search(r"^amdhsa\.target:\s*\S*--(?P<arch>gfx\w+)", asm_text, re.M)
    return m.group("arch") if m else None


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------


def _roundup(x: int, g: int) -> int:
    return ((x + g - 1) // g) * g


def derive_occupancy(
    vgpr: int,
    sgpr: int,
    lds_bytes: int,
    block_threads: int,
    limits: HwLimits = GFX1201,
) -> dict[str, Any]:
    """Static occupancy for one workgroup, computed per WGP.

    Mirrors ``occupancy_reference.py --occupancy-stats`` exactly: a threadblock maps to a
    WGP (HIP's default compilation mode), so every budget is expressed in waves
    per WGP and then divided by the workgroup's wave count.
    """
    block_threads = max(1, int(block_threads))
    warps_per_block = max(1, (block_threads + limits.wave_size - 1) // limits.wave_size)

    waves_hw = limits.simds_per_wgp * limits.waves_per_simd
    waves_regs = (
        limits.simds_per_wgp * (limits.vgpr_per_simd // _roundup(vgpr, limits.vgpr_alloc_gran))
        if vgpr
        else waves_hw
    )
    waves_sgpr = (
        limits.simds_per_wgp * (limits.sgpr_per_simd // _roundup(sgpr, limits.sgpr_alloc_gran))
        if sgpr
        else waves_hw
    )

    blk_regs = waves_regs // warps_per_block
    blk_sgpr = waves_sgpr // warps_per_block
    blk_lds = (
        limits.lds_per_wgp // _roundup(lds_bytes, limits.lds_alloc_gran)
        if lds_bytes
        else waves_hw  # LDS is not the limiter
    )
    blk_waves = waves_hw // warps_per_block

    blocks_per_wgp = max(0, min(blk_regs, blk_sgpr, blk_lds, blk_waves))
    warps_per_wgp = blocks_per_wgp * warps_per_block

    limiters = {
        "vgpr": blk_regs,
        "sgpr": blk_sgpr,
        "lds": blk_lds,
        "waves": blk_waves,
    }
    limited_by = [k for k, v in limiters.items() if v == blocks_per_wgp] or ["waves"]

    return {
        "arch": limits.name,
        "block_threads": block_threads,
        "warps_per_block": warps_per_block,
        "block_lim_regs": blk_regs,
        "block_lim_sgpr": blk_sgpr,
        "block_lim_lds": blk_lds,
        "block_lim_waves": blk_waves,
        "blocks_per_wgp": blocks_per_wgp,
        "warps_per_wgp": warps_per_wgp,
        "waves_per_simd": warps_per_wgp / limits.simds_per_wgp,
        "limited_by": limited_by,
        "vgpr_cap": limits.vgpr_per_thread_cap,
        "over_vgpr_cap": vgpr > limits.vgpr_per_thread_cap,
    }


def collect_resources(
    asm_text: str,
    arch: str | None = None,
    block_threads: int | None = None,
    kernel_name: str | None = None,
) -> dict[str, Any]:
    """Build the ``resources.json`` payload from GCN assembly text."""
    arch = arch or parse_target_arch(asm_text)
    limits = hw_limits(arch)
    kernels = parse_amdgpu_metadata(asm_text)
    if kernel_name:
        preferred = [k for k in kernels if k.name == kernel_name]
        kernels = preferred + [k for k in kernels if k.name != kernel_name]

    payload: dict[str, Any] = {
        "arch": arch,
        "limits": asdict(limits),
        "kernels": [],
        "warnings": [],
    }
    if not kernels:
        payload["warnings"].append(
            {
                "kind": "no_metadata",
                "kernel": "",
                "text": "no .amdgpu_metadata note found in the assembly; "
                "resource usage unavailable",
            }
        )
        return payload

    # one subprocess for every instantiation, not one per warning
    plain = demangle([k.name for k in kernels])

    for k in kernels:
        k.demangled = plain.get(k.name, k.name)
        k.short = short_name(k.demangled)
        threads = block_threads or k.max_flat_workgroup_size or 256
        k.occupancy = derive_occupancy(k.vgpr + k.agpr, k.sgpr, k.lds_bytes, threads, limits)
        if k.vgpr_spills or k.sgpr_spills:
            payload["warnings"].append(
                {
                    "kind": "spill",
                    "kernel": k.short,
                    "text": f"register spilling detected (vgpr_spills={k.vgpr_spills}, "
                    f"sgpr_spills={k.sgpr_spills})",
                }
            )
        if k.occupancy["over_vgpr_cap"]:
            payload["warnings"].append(
                {
                    "kind": "over_vgpr_cap",
                    "kernel": k.short,
                    "text": f"{k.vgpr + k.agpr} VGPRs exceeds the "
                    f"{limits.vgpr_per_thread_cap}-register encoding cap",
                }
            )
        payload["kernels"].append(k.to_dict())

    payload["primary"] = payload["kernels"][0]["name"]
    return payload
