"""Kernel resource usage (VGPR/SGPR/LDS/scratch) and static occupancy.

Resource numbers are read straight out of the ``.amdgpu_metadata`` YAML note
that ``hipcc -S`` embeds in the GCN assembly, plus the ``.set <kernel>.num_*``
symbols the assembler emits next to it.

The occupancy model is a deliberate transcription of
the reference rocprof-based occupancy calculator so the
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


#: gfx1201 (RDNA4) hardware limits.
GFX1201 = HwLimits(name="gfx1201")

_HW_LIMITS: dict[str, HwLimits] = {
    "gfx90a": HwLimits(
        name="gfx90a",
        simds_per_wgp=4,
        vgpr_per_simd=512,
        vgpr_alloc_gran=8,
        vgpr_per_thread_cap=256,
        sgpr_per_simd=800,
        sgpr_alloc_gran=16,
        waves_per_simd=8,
        lds_per_wgp=64 * 1024,
        lds_alloc_gran=512,
        wave_size=64,
    ),
    "gfx942": HwLimits(
        name="gfx942",
        simds_per_wgp=4,
        vgpr_per_simd=512,
        vgpr_alloc_gran=8,
        vgpr_per_thread_cap=256,
        sgpr_per_simd=800,
        sgpr_alloc_gran=16,
        waves_per_simd=8,
        lds_per_wgp=64 * 1024,
        lds_alloc_gran=512,
        wave_size=64,
    ),
    "gfx1030": HwLimits(
        name="gfx1030",
        simds_per_wgp=4,
        vgpr_per_simd=1024,
        vgpr_alloc_gran=8,
        vgpr_per_thread_cap=255,
        sgpr_per_simd=800,
        sgpr_alloc_gran=16,
        waves_per_simd=16,
        lds_per_wgp=128 * 1024,
        lds_alloc_gran=512,
        wave_size=32,
    ),
    "gfx1100": HwLimits(
        name="gfx1100",
        simds_per_wgp=4,
        vgpr_per_simd=1536,
        vgpr_alloc_gran=12,
        vgpr_per_thread_cap=255,
        sgpr_per_simd=800,
        sgpr_alloc_gran=16,
        waves_per_simd=16,
        lds_per_wgp=128 * 1024,
        lds_alloc_gran=512,
        wave_size=32,
    ),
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

    Mirrors the reference occupancy calculator exactly: a threadblock maps to a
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
        "vendor": "amd",
        "arch": arch,
        "limits": asdict(limits),
        "kernels": [],
        "warnings": [],
    }
    if arch and arch not in _HW_LIMITS:
        payload["warnings"].append(
            {
                "kind": "unknown_arch_limits",
                "kernel": "",
                "text": f"no explicit hardware limits table for {arch!r}; "
                "using gfx1201 (RDNA4, wave32) fallback for occupancy",
            }
        )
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


# --------------------------------------------------------------------------
# NVIDIA hardware limits, parsing, and occupancy
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NvHwLimits:
    """Per-SM hardware limits for NVIDIA CUDA GPUs (SM80+)."""

    name: str
    regs_per_sm: int = 65536
    max_regs_per_block: int = 65536
    max_regs_per_thread: int = 255
    reg_alloc_gran: int = 256  # regs per warp allocation granule
    warp_alloc_gran: int = 4  # warps per SM allocation granule (4 sub-partitions)
    warp_size: int = 32
    max_warps_per_sm: int = 64
    max_blocks_per_sm: int = 32
    max_smem_per_sm: int = 228 * 1024
    max_smem_per_block: int = 227 * 1024
    smem_alloc_gran: int = 128


#: Default NVIDIA target (Blackwell DC).
SM100A = NvHwLimits(name="sm_100a")

_NV_HW_LIMITS: dict[str, NvHwLimits] = {
    "sm_80": NvHwLimits(
        name="sm_80",
        max_smem_per_sm=164 * 1024,
        max_smem_per_block=163 * 1024,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
    ),
    "sm_86": NvHwLimits(
        name="sm_86",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=16,
    ),
    "sm_89": NvHwLimits(
        name="sm_89",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
    ),
    "sm_90": NvHwLimits(name="sm_90"),
    "sm_90a": NvHwLimits(name="sm_90a"),
    "sm_100": NvHwLimits(name="sm_100"),
    "sm_100a": SM100A,
    "sm_103": NvHwLimits(name="sm_103"),
    "sm_103a": NvHwLimits(name="sm_103a"),
    "sm_110": NvHwLimits(name="sm_110"),
    "sm_110a": NvHwLimits(name="sm_110a"),
    "sm_120": NvHwLimits(
        name="sm_120",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
    ),
    "sm_120a": NvHwLimits(
        name="sm_120a",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
    ),
    "sm_121": NvHwLimits(
        name="sm_121",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
    ),
    "sm_121a": NvHwLimits(
        name="sm_121a",
        max_smem_per_sm=100 * 1024,
        max_smem_per_block=99 * 1024,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
    ),
}


def _normalize_nv_arch(arch: str) -> str:
    """Normalize spellings like ``SM100a``, ``sm_100a``, or ``compute_100``."""
    s = arch.strip().lower()
    if s.startswith("arch="):
        s = s[5:]
    m = re.match(r"^(?:sm|compute)?_?(\d+)([af]?)$", s)
    if not m:
        return s
    return f"sm_{m.group(1)}{m.group(2)}"


def nv_hw_limits(arch: str | None) -> NvHwLimits:
    """NVIDIA SM limits for `arch`, defaulting to the ``sm_100a`` model."""
    if not arch:
        return SM100A
    norm = _normalize_nv_arch(arch)
    return _NV_HW_LIMITS.get(norm, NvHwLimits(name=norm))


# --------------------------------------------------------------------------
# cuobjdump / ptxas parsers
# --------------------------------------------------------------------------

_CUOBJDUMP_FUNC_RE = re.compile(r"^\s*Function\s+(?P<name>\S+):\s*$")
_CUOBJDUMP_COMMON_RE = re.compile(r"^\s*Common:\s*$")
_CUOBJDUMP_KV_RE = re.compile(
    r"\b(?P<key>REG|STACK|SHARED|LOCAL|TEXTURE|SURFACE|SAMPLER|GLOBAL):(?P<val>\d+)\b"
)
_CUOBJDUMP_CONST_RE = re.compile(r"\bCONSTANT\[(?P<idx>\d+)\]:(?P<val>\d+)\b")

_CUOBJDUMP_FIELD_MAP = {
    "REG": "regs",
    "STACK": "stack_bytes",
    "SHARED": "shared_bytes",
    "LOCAL": "local_bytes",
    "TEXTURE": "texture",
    "SURFACE": "surface",
    "SAMPLER": "sampler",
    "GLOBAL": "global_bytes",
}


def parse_cuobjdump_res_usage(text: str) -> list[dict[str, Any]]:
    """Parse ``cuobjdump --dump-resource-usage`` output.

    Extracts per-function ``REG``, ``STACK``, ``SHARED``, ``LOCAL``,
    ``CONSTANT[N]`` (dict plus ``const0_bytes``), ``TEXTURE``, ``SURFACE``,
    ``SAMPLER``, and ``GLOBAL`` from the preceding ``Common:`` block if present.
    """
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_common = False
    common_global = 0

    for line in text.splitlines():
        if _CUOBJDUMP_COMMON_RE.match(line):
            in_common = True
            cur = None
            continue
        m_fn = _CUOBJDUMP_FUNC_RE.match(line)
        if m_fn:
            in_common = False
            cur = {
                "name": m_fn.group("name"),
                "regs": 0,
                "stack_bytes": 0,
                "shared_bytes": 0,
                "local_bytes": 0,
                "constant": {},
                "const0_bytes": 0,
                "texture": 0,
                "surface": 0,
                "sampler": 0,
                "global_bytes": common_global,
            }
            entries.append(cur)
            continue

        if in_common:
            for m_kv in _CUOBJDUMP_KV_RE.finditer(line):
                if m_kv.group("key") == "GLOBAL":
                    common_global = int(m_kv.group("val"))
            continue

        if cur is None:
            continue

        for m_kv in _CUOBJDUMP_KV_RE.finditer(line):
            field_name = _CUOBJDUMP_FIELD_MAP[m_kv.group("key")]
            cur[field_name] = int(m_kv.group("val"))
        for m_c in _CUOBJDUMP_CONST_RE.finditer(line):
            idx = int(m_c.group("idx"))
            val = int(m_c.group("val"))
            cur["constant"][idx] = val
            if idx == 0:
                cur["const0_bytes"] = val

    return entries


_PTXAS_COMPILING_RE = re.compile(
    r"Compiling entry function '(?P<name>[^']+)'(?:\s+for\s+'(?P<arch>[^']+)')?"
)
_PTXAS_PROPS_RE = re.compile(r"Function properties for\s+(?P<name>\S+)")
_PTXAS_STACK_SPILL_RE = re.compile(
    r"(?P<stack>\d+)\s+bytes stack frame,\s*"
    r"(?P<spill_stores>\d+)\s+bytes spill stores,\s*"
    r"(?P<spill_loads>\d+)\s+bytes spill loads"
)
_PTXAS_USED_REGS_RE = re.compile(r"Used\s+(?P<regs>\d+)\s+registers")
_PTXAS_BARRIERS_RE = re.compile(r"used\s+(?P<barriers>\d+)\s+barriers")
_PTXAS_SMEM_RE = re.compile(r"(?P<smem>\d+)\s+bytes smem\b")
_PTXAS_LMEM_RE = re.compile(r"(?P<lmem>\d+)\s+bytes lmem\b")
_PTXAS_CMEM_RE = re.compile(r"(?P<val>\d+)\s+bytes cmem\[(?P<idx>\d+)\]")
_PTXAS_COMPILE_TIME_RE = re.compile(r"Compile time\s*=\s*(?P<ms>[\d.]+)\s*ms")


def _ensure_ptxas_entry(out: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    return out.setdefault(
        name,
        {
            "regs": 0,
            "barriers": 0,
            "stack_bytes": 0,
            "spill_stores": 0,
            "spill_loads": 0,
            "smem_bytes": 0,
            "lmem_bytes": 0,
            "cmem": {},
            "const0_bytes": 0,
        },
    )


def parse_ptxas_verbose(text: str) -> dict[str, dict[str, Any]]:
    """Parse ``ptxas -v`` / ``--ptxas-options=-v`` diagnostics per kernel."""
    out: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None

    for line in text.splitlines():
        m = _PTXAS_COMPILING_RE.search(line)
        if m:
            cur_name = m.group("name")
            entry = _ensure_ptxas_entry(out, cur_name)
            if m.group("arch"):
                entry["arch"] = m.group("arch")
            continue

        m = _PTXAS_PROPS_RE.search(line)
        if m:
            cur_name = m.group("name")
            _ensure_ptxas_entry(out, cur_name)
            continue

        if cur_name is None:
            continue

        entry = _ensure_ptxas_entry(out, cur_name)

        m = _PTXAS_STACK_SPILL_RE.search(line)
        if m:
            entry["stack_bytes"] = int(m.group("stack"))
            entry["spill_stores"] = int(m.group("spill_stores"))
            entry["spill_loads"] = int(m.group("spill_loads"))
            continue

        m = _PTXAS_USED_REGS_RE.search(line)
        if m:
            entry["regs"] = int(m.group("regs"))
            mb = _PTXAS_BARRIERS_RE.search(line)
            if mb:
                entry["barriers"] = int(mb.group("barriers"))
            ms = _PTXAS_SMEM_RE.search(line)
            if ms:
                entry["smem_bytes"] = int(ms.group("smem"))
            ml = _PTXAS_LMEM_RE.search(line)
            if ml:
                entry["lmem_bytes"] = int(ml.group("lmem"))
            for mc in _PTXAS_CMEM_RE.finditer(line):
                idx = int(mc.group("idx"))
                val = int(mc.group("val"))
                entry["cmem"][idx] = val
                if idx == 0:
                    entry["const0_bytes"] = val
            continue

        # standalone smem / cmem lines emitted by some ptxas versions
        ms = _PTXAS_SMEM_RE.search(line)
        if ms:
            entry["smem_bytes"] = int(ms.group("smem"))
        for mc in _PTXAS_CMEM_RE.finditer(line):
            idx = int(mc.group("idx"))
            val = int(mc.group("val"))
            entry["cmem"][idx] = val
            if idx == 0:
                entry["const0_bytes"] = val

        mt = _PTXAS_COMPILE_TIME_RE.search(line)
        if mt:
            entry["compile_time_ms"] = float(mt.group("ms"))

    return out


# --------------------------------------------------------------------------
# NVIDIA occupancy
# --------------------------------------------------------------------------


def derive_nv_occupancy(
    regs: int,
    smem_bytes: int,
    block_threads: int,
    limits: NvHwLimits = SM100A,
) -> dict[str, Any]:
    """Static per-SM occupancy for an NVIDIA CUDA kernel (SM80+).

    Follows the SM80+/SM90+/SM100+ register-file allocation rules:
    - ``regs_per_warp = roundup(regs * warp_size, reg_alloc_gran)`` (256-reg
      allocation unit per warp; 0 when ``regs == 0``).
    - ``warps_per_sm_regs`` rounds ``regs_per_sm // regs_per_warp`` down to a
      multiple of ``warp_alloc_gran`` (4 warps across the SM's 4 warp-scheduler
      sub-partitions), capped at ``max_warps_per_sm``.
    - Reference SM80/SM90/SM100 checks at 256 threads/block (8 warps):
      32 regs -> 64 warps (100%), 64 regs -> 32 warps (50%),
      128 regs -> 16 warps (25%), 255 regs -> 8 warps (12.5%).
    - Shared memory is rounded up to ``smem_alloc_gran`` (128 B).
    """
    block_threads = max(1, int(block_threads))
    warps_per_block = max(1, (block_threads + limits.warp_size - 1) // limits.warp_size)
    regs = max(0, int(regs))
    smem_bytes = max(0, int(smem_bytes))

    if regs > 0:
        regs_per_warp = _roundup(regs * limits.warp_size, limits.reg_alloc_gran)
        warps_per_sm_regs = min(
            limits.max_warps_per_sm,
            ((limits.regs_per_sm // regs_per_warp) // limits.warp_alloc_gran)
            * limits.warp_alloc_gran,
        )
        if regs_per_warp * warps_per_block > limits.max_regs_per_block:
            block_lim_regs = 0
        else:
            block_lim_regs = warps_per_sm_regs // warps_per_block
    else:
        block_lim_regs = limits.max_warps_per_sm

    if smem_bytes > limits.max_smem_per_block:
        block_lim_smem = 0
    elif smem_bytes > 0:
        block_lim_smem = limits.max_smem_per_sm // _roundup(smem_bytes, limits.smem_alloc_gran)
    else:
        # zero static shared memory should not spuriously tie as a limiter
        block_lim_smem = limits.max_warps_per_sm

    block_lim_warps = limits.max_warps_per_sm // warps_per_block
    block_lim_blocks = limits.max_blocks_per_sm

    blocks_per_sm = max(
        0,
        min(block_lim_regs, block_lim_smem, block_lim_warps, block_lim_blocks),
    )
    warps_per_sm = blocks_per_sm * warps_per_block
    occupancy_pct = (
        round(100.0 * warps_per_sm / limits.max_warps_per_sm, 2)
        if limits.max_warps_per_sm
        else 0.0
    )

    limiters = {
        "regs": block_lim_regs,
        "smem": block_lim_smem,
        "warps": block_lim_warps,
        "blocks": block_lim_blocks,
    }
    limited_by = [k for k, v in limiters.items() if v == blocks_per_sm] or ["blocks"]

    return {
        "arch": limits.name,
        "block_threads": block_threads,
        "warps_per_block": warps_per_block,
        "block_lim_regs": block_lim_regs,
        "block_lim_smem": block_lim_smem,
        "block_lim_warps": block_lim_warps,
        "block_lim_blocks": block_lim_blocks,
        "blocks_per_sm": blocks_per_sm,
        "warps_per_sm": warps_per_sm,
        "occupancy_pct": occupancy_pct,
        "limited_by": limited_by,
        "reg_cap": limits.max_regs_per_thread,
        "over_reg_cap": regs > limits.max_regs_per_thread,
    }


_PTX_ENTRY_RE = re.compile(r"\.entry\s+(?P<name>[\w.$]+)\s*\(")
_PTX_REQNTID_RE = re.compile(
    r"\.reqntid\s+(?P<x>\d+)(?:\s*,\s*(?P<y>\d+))?(?:\s*,\s*(?P<z>\d+))?"
)
_PTX_MAXNTID_RE = re.compile(
    r"\.maxntid\s+(?P<x>\d+)(?:\s*,\s*(?P<y>\d+))?(?:\s*,\s*(?P<z>\d+))?"
)
_PTX_EXTERN_SMEM_RE = re.compile(r"\.extern\s+\.shared\b")


def parse_ptx_launch_hints(ptx_text: str) -> dict[str, dict[str, Any]]:
    """Extract per-entry ``.reqntid`` / ``.maxntid`` and dynamic-SMEM hints from PTX.

    Tracks brace depth so an ``.extern .shared`` declaration inside one
    ``.entry`` body applies only to that entry, while a module-scope
    ``.extern .shared`` declaration (outside any ``.entry``) applies to all
    entries in the module.
    """
    if not ptx_text:
        return {}
    module_extern_smem = False
    hints: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    brace_depth = 0
    saw_entry_brace = False
    for line in ptx_text.splitlines():
        stripped = line.split("//", 1)[0]
        if cur_name is None:
            me = _PTX_ENTRY_RE.search(stripped)
            if me:
                cur_name = me.group("name")
                hints.setdefault(
                    cur_name,
                    {"reqntid": None, "maxntid": None, "has_extern_smem": False},
                )
                brace_depth = stripped.count("{") - stripped.count("}")
                saw_entry_brace = "{" in stripped
                if saw_entry_brace and brace_depth <= 0:
                    cur_name = None
                    saw_entry_brace = False
                    brace_depth = 0
                continue
            if _PTX_EXTERN_SMEM_RE.search(stripped):
                module_extern_smem = True
            continue

        if _PTX_EXTERN_SMEM_RE.search(stripped):
            hints[cur_name]["has_extern_smem"] = True
        mr = _PTX_REQNTID_RE.search(stripped)
        if mr and hints[cur_name]["reqntid"] is None:
            x = int(mr.group("x"))
            y = int(mr.group("y") or 1)
            z = int(mr.group("z") or 1)
            hints[cur_name]["reqntid"] = x * y * z
        else:
            mm = _PTX_MAXNTID_RE.search(stripped)
            if mm and hints[cur_name]["maxntid"] is None:
                x = int(mm.group("x"))
                y = int(mm.group("y") or 1)
                z = int(mm.group("z") or 1)
                hints[cur_name]["maxntid"] = x * y * z

        if "{" in stripped:
            saw_entry_brace = True
        brace_depth += stripped.count("{") - stripped.count("}")
        if saw_entry_brace and brace_depth <= 0:
            cur_name = None
            saw_entry_brace = False
            brace_depth = 0

    if module_extern_smem:
        for info in hints.values():
            info["has_extern_smem"] = True
    return hints


def collect_nvidia_resources(
    res_usage_text: str,
    arch: str | None = None,
    block_threads: int | None = None,
    ptxas_log: str = "",
    liveness_peaks: dict[str, dict[str, int]] | None = None,
    kernel_name: str | None = None,
    ptx_text: str = "",
    dynamic_smem_bytes: int = 0,
) -> dict[str, Any]:
    """Build the ``resources.json`` payload from NVIDIA ``cuobjdump``/``ptxas`` outputs."""
    parsed = parse_cuobjdump_res_usage(res_usage_text) if res_usage_text else []
    ptxas = parse_ptxas_verbose(ptxas_log) if ptxas_log else {}
    ptx_hints = parse_ptx_launch_hints(ptx_text) if ptx_text else {}

    if not parsed and ptxas:
        for name, info in ptxas.items():
            parsed.append(
                {
                    "name": name,
                    "regs": info.get("regs", 0),
                    "stack_bytes": info.get("stack_bytes", 0),
                    "shared_bytes": info.get("smem_bytes", 0),
                    "local_bytes": info.get("lmem_bytes", 0),
                    "constant": dict(info.get("cmem", {})),
                    "const0_bytes": info.get("const0_bytes", 0),
                    "texture": 0,
                    "surface": 0,
                    "sampler": 0,
                    "global_bytes": 0,
                }
            )

    if not arch:
        for info in ptxas.values():
            if info.get("arch"):
                arch = info["arch"]
                break

    limits = nv_hw_limits(arch)

    if kernel_name:
        preferred = [k for k in parsed if k["name"] == kernel_name]
        parsed = preferred + [k for k in parsed if k["name"] != kernel_name]

    payload: dict[str, Any] = {
        "vendor": "nvidia",
        "arch": arch,
        "limits": asdict(limits),
        "kernels": [],
        "warnings": [],
    }
    if not parsed:
        payload["warnings"].append(
            {
                "kind": "no_metadata",
                "kernel": "",
                "text": "no cuobjdump resource usage found; resource usage unavailable",
            }
        )
        return payload

    plain = demangle([k["name"] for k in parsed])
    peaks = liveness_peaks or {}

    for k in parsed:
        name = k["name"]
        demangled = plain.get(name, name)
        short = short_name(demangled)
        ptx = ptxas.get(name, {})
        hint = ptx_hints.get(name, {})

        regs = int(k.get("regs") or ptx.get("regs", 0))
        stack_bytes = int(k.get("stack_bytes") or ptx.get("stack_bytes", 0))
        shared_bytes = int(k.get("shared_bytes") or ptx.get("smem_bytes", 0))
        local_bytes = int(k.get("local_bytes") or ptx.get("lmem_bytes", 0))
        const0_bytes = int(k.get("const0_bytes") or ptx.get("const0_bytes", 0))
        spill_stores = int(ptx.get("spill_stores", 0))
        spill_loads = int(ptx.get("spill_loads", 0))
        barriers = int(ptx.get("barriers", 0))

        dyn_smem = max(0, int(dynamic_smem_bytes or 0))
        has_extern_smem = bool(hint.get("has_extern_smem")) or dyn_smem > 0
        total_smem = shared_bytes + dyn_smem

        threads = (
            block_threads
            or hint.get("reqntid")
            or hint.get("maxntid")
            or 256
        )

        live = peaks.get(name) or {}
        peak_live_gpr = live.get("peak_live_gpr", live.get("gpr"))
        peak_live_ugpr = live.get("peak_live_ugpr", live.get("ugpr"))
        peak_live_pred = live.get("peak_live_pred", live.get("pred"))

        occupancy = derive_nv_occupancy(regs, total_smem, threads, limits)
        if has_extern_smem and dyn_smem == 0:
            payload["warnings"].append(
                {
                    "kind": "dynamic_smem",
                    "kernel": short,
                    "text": "kernel uses extern .shared (dynamic SMEM); cuobjdump reports static "
                    "SMEM only, so actual occupancy may be lower at launch",
                }
            )

        if spill_stores or spill_loads:
            payload["warnings"].append(
                {
                    "kind": "spill",
                    "kernel": short,
                    "text": f"register spilling detected (spill_stores={spill_stores}, "
                    f"spill_loads={spill_loads})",
                }
            )
        if occupancy["over_reg_cap"]:
            payload["warnings"].append(
                {
                    "kind": "over_reg_cap",
                    "kernel": short,
                    "text": f"{regs} registers exceeds the "
                    f"{limits.max_regs_per_thread}-register per-thread cap",
                }
            )

        kentry: dict[str, Any] = {
            "name": name,
            "demangled": demangled,
            "short": short,
            "regs": regs,
            "stack_bytes": stack_bytes,
            "shared_bytes": shared_bytes,
            "local_bytes": local_bytes,
            "const0_bytes": const0_bytes,
            "spill_stores": spill_stores,
            "spill_loads": spill_loads,
            "barriers": barriers,
            "peak_live_gpr": peak_live_gpr,
            "peak_live_ugpr": peak_live_ugpr,
            "peak_live_pred": peak_live_pred,
            "occupancy": occupancy,
        }
        if dyn_smem > 0:
            kentry["dynamic_smem_bytes"] = dyn_smem
        if has_extern_smem:
            kentry["shared_is_static_only"] = dyn_smem == 0
        payload["kernels"].append(kentry)

    payload["primary"] = payload["kernels"][0]["name"]
    return payload
