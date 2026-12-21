"""Pure-stdlib parser for NVIDIA SASS vendor-tool outputs (SM80/SM90/SM100+).

Parses deterministic outputs from NVIDIA's disassembly toolchain only:

* ``nvdisasm -c -gi -gp -hex`` (instructions, encodings, source/PTX debug lines,
  and inlined call frames)
* ``cuobjdump -sass`` (for encoding cross-checks against ``nvdisasm``)
* ``nvdisasm -c -plr -lrm=narrow`` (exact live register counts per PC and peaks)
* ``nvdisasm -c -bbcfg -poff`` (basic-block CFG DOT output and back-edges)
* ``nvdisasm --emit-json --annotate`` (instruction-count cross-check and meta)
* ``tileiras --remarks=all --remark-format=yaml`` (compiler optimization remarks)

No backend, ``triton``, ``cuda``, or ``cutlass`` imports are allowed here, and no
custom operand-parsing RAW/WAW/WAR dependency DAG is constructed.

The scheduling control-word decoder in ``decode_control_word`` is ported
verbatim from Triton's MIT-licensed ``python/triton/tools/disasm.py``.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

# ---------------------------------------------------------------------------
# Control-word decoder (ported verbatim from Triton's disasm.py)
# ---------------------------------------------------------------------------
# MIT License
#
# Copyright (c) 2020 Da Yan @ HKUST
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


def decode_control_word(hi64: int) -> dict[str, Any]:
    """Decode scheduling control bits from the upper 64 bits of a SASS encoding.

    Ported verbatim from Triton's ``python/triton/tools/disasm.py``. No
    undocumented or speculative bits (such as reuse bits) are decoded.
    """
    enc = int(hi64)
    stall = (enc >> 41) & 0xF
    yld = (enc >> 45) & 0x1
    wrtdb = (enc >> 46) & 0x7
    readb = (enc >> 49) & 0x7
    watdb = (enc >> 52) & 0x3F

    yld_str = "Y" if yld == 0 else "-"
    wrtdb_str = "-" if wrtdb == 7 else str(wrtdb)
    readb_str = "-" if readb == 7 else str(readb)
    watdb_str = "--" if watdb == 0 else f"{watdb:02d}"
    ctrl_str = f"{watdb_str}:{readb_str}:{wrtdb_str}:{yld_str}:{stall:x}"

    return {
        "stall": stall,
        "yield_flag": yld == 0,
        "wrtdb": None if wrtdb == 7 else wrtdb,
        "readb": None if readb == 7 else readb,
        "watdb": watdb,
        "wait_barriers": [b for b in range(6) if watdb & (1 << b)],
        "ctrl_str": ctrl_str,
    }


# ---------------------------------------------------------------------------
# Regexes
# ---------------------------------------------------------------------------

# Use \w{4,} so PC offsets past 64 KiB (e.g. /*10000*/, /*10010*/) keep parsing.
_FLINE_RE = re.compile(
    r"^\s*/\*(?P<pc>\w{4,})\*/\s*(?P<asm>[^;]*;)\s*/\*\s*0x(?P<lo>[0-9a-fA-F]{16})\s*\*/\s*$"
)
_SLINE_RE = re.compile(r"^\s*/\*\s*0x(?P<hi>[0-9a-fA-F]{16})\s*\*/\s*$")
_TARGET_RE = re.compile(r"^\s*\.target\s+(?P<target>\S+)\s*$")
_CUOBJ_FNAME_RE = re.compile(r"^\s*Function\s*:\s*(?P<name>\S+)\s*$")

_NV_SECTION_RE = re.compile(r"^\s*\.section\s+\.text\.(?P<name>[^,\s]+)")
_NV_TYPE_FUNC_RE = re.compile(r"^\s*\.type\s+(?P<name>[^,\s]+)\s*,\s*@function\b")
_NV_LABEL_RE = re.compile(r"^(?P<name>[A-Za-z_.$][A-Za-z0-9_.$]*):\s*(?://.*)?$")
_NV_SYMBOLS_RE = re.compile(r"^//[-]+\s*SYMBOLS\b")
_NV_FILE_LINE_RE = re.compile(
    r'^\s*//##\s*File\s+"(?P<file>[^"]+)"\s*,\s*line\s+(?P<line>\d+)(?P<rest>.*)$'
)
_NV_INLINED_AT_RE = re.compile(
    r'\binlined\s+at\s+"(?P<file>[^"]+)"\s*,\s*line\s+(?P<line>\d+)',
    re.IGNORECASE,
)
_PRED_RE = re.compile(r"^(?P<pred>@!?U?P\w+)\s+(?P<rest>.+)$")

_PLR_INSTR_RE = re.compile(r"^\s*/\*(?P<pc>\w{4,})\*/\s*.*?//\s*\|(?P<cols>.*)\|\s*$")
_PLR_HDR_RE = re.compile(r"//\s*\|(?P<cols>.*)\|\s*$")
_PLR_SEP_RE = re.compile(r"//\s*\+[-+=]+\+\s*$")
_PLR_LEAD_INT_RE = re.compile(r"^\s*(\d+)")

_DOT_CLUSTER_RE = re.compile(r'subgraph\s+"cluster_(?P<name>[^"]+)"\s*\{')
_DOT_LABEL_PC_RE = re.compile(r"^(?:<[A-Za-z0-9_]+>)?\s*(?P<pc>[0-9a-fA-F]{4,}):\s*(?P<text>.*)$")
_DOT_EDGE_RE = re.compile(
    r'^\s*(?:"(?P<src_q>[^"]+)"|(?P<src_u>[^\s:;\[>\-]+))'
    r"(?::[^\s\[>\-]+)*"
    r"\s*->\s*"
    r'(?:"(?P<dst_q>[^"]+)"|(?P<dst_u>[^\s:;\[>\-]+))'
    r"(?::[^\s\[>\-]+)*"
)

_PTX_DEBUG_FILE = ".nv_debug_ptx_txt"

# ---------------------------------------------------------------------------
# Opcode classifier
# ---------------------------------------------------------------------------

_TC_MMA_BASES = frozenset(
    {
        "MMA",
        "HMMA",
        "IMMA",
        "DMMA",
        "BMMA",
        "QMMA",
        "OMMA",
        "GMMA",
        "WGMMA",
        "HGMMA",
        "IGMMA",
        "BGMMA",
        "QGMMA",
        "FGMMA",
        "MMAC",
        "UTCQMMA",
        "UTCMMA",
        "UTCPMMA",
        "UTCMMA2",
        "UTCHMMA",
        "UTMMA",
        "UTCCP",
        "UTCLD",
        "UTCST",
        "LDTM",
        "STTM",
    }
)

_SYNC_BASES = frozenset(
    {
        "BAR",
        "BARRIER",
        "BSYNC",
        "SYNC",
        "SYNCS",
        "MEMBAR",
        "DEPBAR",
        "LDGDEPBAR",
        "ERRBAR",
        "FENCE",
        "UTCBAR",
        "UTCATOMSWS",
        "WARPSYNC",
        "ELECT",
        "VOTE",
        "VOTEU",
        "YIELD",
        "NANOSLEEP",
        "REDUX",
        "MBAR",
        "ARRIVES",
        "MATCH",
        "CCTL",
        "CCTLL",
        "CCTLT",
    }
)

_GMEM_BASES = frozenset(
    {
        "LDG",
        "STG",
        "LD",
        "ST",
        "LDGM",
        "STGM",
        "LDL",
        "STL",
        "ATOM",
        "ATOMG",
        "RED",
        "REDG",
        "LDGSTS",
        "PRFT",
    }
)

_SMEM_BASES = frozenset(
    {
        "LDS",
        "STS",
        "LDSM",
        "STSM",
        "LDMATRIX",
        "STMATRIX",
        "ATOMS",
        "REDS",
        "LDSL",
    }
)

_SFU_BASES = frozenset({"MUFU", "RRO", "FSWZADD"})

_CTRL_BASES = frozenset(
    {
        "BRA",
        "BRAU",
        "BRX",
        "BRXU",
        "UBRA",
        "UBRX",
        "JMP",
        "JMX",
        "JMXU",
        "UJMP",
        "CALL",
        "UCALL",
        "RET",
        "URET",
        "EXIT",
        "UEXIT",
        "PEXIT",
        "BREAK",
        "CONT",
        "BSSY",
        "PBK",
        "PCNT",
        "PRET",
        "PLONGJMP",
        "KILL",
        "BPT",
        "RTT",
        "TRAP",
        "SETMAXREG",
        "USETMAXREG",
        "UVIRTCOUNT",
    }
)

_MOV_LDC_BASES = frozenset(
    {
        "MOV",
        "MOVM",
        "UMOV",
        "LDC",
        "LDCU",
        "ULDC",
        "S2R",
        "CS2R",
        "S2UR",
        "R2UR",
        "R2P",
        "P2R",
        "UP2UR",
        "UR2UP",
        "LEPC",
        "PRMT",
        "UPRMT",
        "SEL",
        "USEL",
        "SHFL",
        "B2R",
        "R2B",
    }
)

_FALU_BASES = frozenset(
    {
        "FADD",
        "FADD2",
        "FADD32I",
        "FMUL",
        "FMUL2",
        "FMUL32I",
        "FFMA",
        "FFMA2",
        "FFMA32I",
        "FSETP",
        "FSEL",
        "FMNMX",
        "FMNMX3",
        "FABS",
        "FNEG",
        "FCHK",
        "FCMP",
        "FRND",
        "FCVT",
        "F2F",
        "F2FP",
        "F2I",
        "I2F",
        "I2FP",
        "F2D",
        "D2F",
        "I2D",
        "D2I",
        "HADD2",
        "HMUL2",
        "HFMA2",
        "HSETP2",
        "HSET2",
        "HMNMX2",
        "DADD",
        "DMUL",
        "DFMA",
        "DSETP",
        "DMNMX",
        "UFMNMX",
    }
)

_IALU_BASES = frozenset(
    {
        "IADD",
        "IADD3",
        "UIADD3",
        "IMAD",
        "IMADSP",
        "UIMAD",
        "IMUL",
        "UIMUL",
        "ISETP",
        "UISETP",
        "ISEL",
        "UISEL",
        "IMNMX",
        "UIMNMX",
        "IABS",
        "INEG",
        "LOP",
        "LOP3",
        "ULOP3",
        "SHF",
        "USHF",
        "SHL",
        "SHR",
        "BFE",
        "BFI",
        "UBFE",
        "UBFI",
        "BREV",
        "UBREV",
        "FLO",
        "UFLO",
        "POPC",
        "UPOPC",
        "PLOP3",
        "UPLOP3",
        "PSET",
        "UPSET",
        "PSETP",
        "UPSETP",
        "P2UR",
        "UR2P",
        "I2I",
        "I2IP",
        "UI2I",
        "BMSK",
        "UBMSK",
        "LEA",
        "ULEA",
        "IDP",
        "DP4A",
        "DP2A",
        "XMAD",
        "ISCADD",
        "SGXT",
        "USGXT",
        "VADD",
        "VMAD",
        "VSETP",
        "VABSDIFF",
        "VABSDIFF4",
        "VIADD",
        "VIMNMX",
        "VIADDMNMX",
    }
)

SASS_CLASSES = (
    "TC/MMA",
    "TMA",
    "GMEM",
    "SMEM",
    "FALU",
    "IALU",
    "SFU",
    "CTRL",
    "SYNC",
    "MOV/LDC",
    "NOP",
    "OTHER",
)


def classify_sass_opcode(opcode: str) -> str:
    """Classify a SASS opcode mnemonic into a coarse hardware-unit category."""
    op = opcode.strip().upper()
    if not op:
        return "OTHER"
    base = op.split(".", 1)[0]

    if base in ("NOP", "UNOP"):
        return "NOP"
    # Match explicit TMA opcodes rather than substring "TMA", which falsely
    # matches USETMAXREG / SETMAXREG (warp-group register pool reallocation).
    if base.startswith(("UTMA", "TMA")):
        return "TMA"
    if base in _SYNC_BASES or base.startswith(("BAR", "BSYNC", "MEMBAR", "DEPBAR", "ERRBAR", "UTCBAR")):
        return "SYNC"
    if (
        base in _TC_MMA_BASES
        or base.endswith("MMA")
        or base.startswith(("UTCQMMA", "UTCMMA", "UTCPMMA", "UTCSHIFT", "WGMMA", "QGMMA", "HGMMA"))
    ):
        return "TC/MMA"
    if base in _GMEM_BASES:
        return "GMEM"
    if base in _SMEM_BASES:
        return "SMEM"
    if base in _SFU_BASES or base.startswith("MUFU"):
        return "SFU"
    if base in _CTRL_BASES:
        return "CTRL"
    if base in _MOV_LDC_BASES:
        return "MOV/LDC"
    if base in _FALU_BASES:
        return "FALU"
    if base in _IALU_BASES:
        return "IALU"
    return "OTHER"


# ---------------------------------------------------------------------------
# Instruction helpers
# ---------------------------------------------------------------------------


def _parse_asm_text(raw_asm: str) -> tuple[str, str, str, str]:
    """Return ``(clean_text, predicate, opcode, operands)`` for a SASS statement."""
    asm = raw_asm.strip()
    if asm.endswith(" ;"):
        asm = asm[:-2].rstrip() + ";"
    body = asm[:-1].strip() if asm.endswith(";") else asm
    pred = ""
    pm = _PRED_RE.match(body)
    if pm:
        pred = pm.group("pred")
        body = pm.group("rest").strip()
    parts = body.split(None, 1)
    opcode = parts[0] if parts else ""
    operands = parts[1].strip() if len(parts) > 1 else ""
    return asm, pred, opcode, operands


# ---------------------------------------------------------------------------
# cuobjdump parser (for encoding cross-check)
# ---------------------------------------------------------------------------


def parse_cuobjdump_sass(text: str) -> dict[str, Any]:
    """Parse ``cuobjdump -sass`` output into per-function instruction lists."""
    target = ""
    functions: list[dict[str, Any]] = []
    cur_fn: dict[str, Any] | None = None

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        tm = _TARGET_RE.match(line)
        if tm and not target:
            target = tm.group("target")
            i += 1
            continue

        fm = _CUOBJ_FNAME_RE.match(line)
        if fm:
            cur_fn = {"name": fm.group("name"), "instrs": []}
            functions.append(cur_fn)
            i += 1
            continue

        m1 = _FLINE_RE.match(line)
        if m1 and cur_fn is not None:
            if i + 1 < len(lines):
                m2 = _SLINE_RE.match(lines[i + 1])
                if m2:
                    pc_hex = m1.group("pc").lower()
                    lo_val = int(m1.group("lo"), 16)
                    hi_val = int(m2.group("hi"), 16)
                    asm_clean, pred, opcode, operands = _parse_asm_text(m1.group("asm"))
                    cur_fn["instrs"].append(
                        {
                            "pc": int(pc_hex, 16),
                            "pc_hex": pc_hex,
                            "predicate": pred,
                            "opcode": opcode,
                            "operands": operands,
                            "text": asm_clean,
                            # Store 64-bit encodings as hex strings to avoid JS Number precision loss
                            # (watdb occupies bits 52..57 > Number.MAX_SAFE_INTEGER).
                            "lo64": f"0x{lo_val:016x}",
                            "hi64": f"0x{hi_val:016x}",
                            "ctrl": decode_control_word(hi_val),
                            "cls": classify_sass_opcode(opcode),
                        }
                    )
                    i += 2
                    continue
        i += 1

    return {"target": target, "functions": functions}


# ---------------------------------------------------------------------------
# nvdisasm -c -gi -gp -hex parser
# ---------------------------------------------------------------------------


def parse_nvdisasm(text: str) -> dict[str, Any]:
    """Parse ``nvdisasm -c -gi -gp -hex`` output.

    Returns::

        {
            "target": "sm_100a",
            "functions": [
                {
                    "name": ...,
                    "line_start": int,
                    "instrs": [
                        {
                            "pc", "pc_hex", "line_no", "predicate", "opcode",
                            "operands", "text", "lo64", "hi64", "ctrl", "cls",
                            "src_file", "src_line", "inlined_chain", "ptx_line",
                        },
                        ...
                    ],
                }
            ],
        }

    ``lo64`` and ``hi64`` are stored as 16-digit lowercase hex strings
    (``"0x..."``) so 64-bit control bits above bit 53 never suffer precision
    loss when serialized to JSON for JavaScript consumers.
    """
    target = ""
    functions: list[dict[str, Any]] = []
    fn_by_name: dict[str, dict[str, Any]] = {}
    cur_fn: dict[str, Any] | None = None
    in_symbols = False

    cur_src_file = ""
    cur_src_line: int | None = None
    cur_inlined_chain: list[dict[str, Any]] = []
    cur_ptx_line: int | None = None

    def _reset_debug() -> None:
        nonlocal cur_src_file, cur_src_line, cur_inlined_chain, cur_ptx_line
        cur_src_file = ""
        cur_src_line = None
        cur_inlined_chain = []
        cur_ptx_line = None

    def _enter_function(name: str, line_no: int, is_label: bool = False) -> dict[str, Any]:
        nonlocal cur_fn
        if cur_fn is not None and cur_fn["name"] == name:
            if is_label:
                cur_fn["line_start"] = line_no
            return cur_fn
        existing = fn_by_name.get(name)
        if existing is not None:
            cur_fn = existing
            if is_label:
                cur_fn["line_start"] = line_no
            _reset_debug()
            return cur_fn
        fn: dict[str, Any] = {"name": name, "line_start": line_no, "instrs": []}
        functions.append(fn)
        fn_by_name[name] = fn
        cur_fn = fn
        _reset_debug()
        return fn

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        line_no = i + 1

        if _NV_SYMBOLS_RE.match(line):
            in_symbols = True
            i += 1
            continue
        if in_symbols:
            i += 1
            continue

        tm = _TARGET_RE.match(line)
        if tm and not target:
            target = tm.group("target")
            i += 1
            continue

        sm = _NV_SECTION_RE.match(line)
        if sm:
            _enter_function(sm.group("name"), line_no, is_label=False)
            i += 1
            continue

        fm = _NV_TYPE_FUNC_RE.match(line)
        if fm:
            _enter_function(fm.group("name"), line_no, is_label=False)
            i += 1
            continue

        dm = _NV_FILE_LINE_RE.match(line)
        if dm:
            fpath = dm.group("file")
            fline = int(dm.group("line"))
            rest = dm.group("rest") or ""
            if fpath == _PTX_DEBUG_FILE:
                cur_ptx_line = fline
            else:
                chain = [{"file": fpath, "line": fline}]
                for im in _NV_INLINED_AT_RE.finditer(rest):
                    chain.append({"file": im.group("file"), "line": int(im.group("line"))})
                cur_inlined_chain = chain
                cur_src_file = fpath
                cur_src_line = fline
            i += 1
            continue

        if line.lstrip().startswith("//##"):
            if cur_inlined_chain:
                for im in _NV_INLINED_AT_RE.finditer(line):
                    cur_inlined_chain.append(
                        {"file": im.group("file"), "line": int(im.group("line"))}
                    )
            i += 1
            continue

        lm = _NV_LABEL_RE.match(line)
        if lm:
            lbl = lm.group("name")
            if not lbl.startswith("."):
                _enter_function(lbl, line_no, is_label=True)
            i += 1
            continue

        m1 = _FLINE_RE.match(line)
        if m1 and cur_fn is not None:
            if i + 1 < len(lines):
                m2 = _SLINE_RE.match(lines[i + 1])
                if m2:
                    pc_hex = m1.group("pc").lower()
                    lo_val = int(m1.group("lo"), 16)
                    hi_val = int(m2.group("hi"), 16)
                    asm_clean, pred, opcode, operands = _parse_asm_text(m1.group("asm"))
                    cur_fn["instrs"].append(
                        {
                            "pc": int(pc_hex, 16),
                            "pc_hex": pc_hex,
                            "line_no": line_no,
                            "predicate": pred,
                            "opcode": opcode,
                            "operands": operands,
                            "text": asm_clean,
                            "lo64": f"0x{lo_val:016x}",
                            "hi64": f"0x{hi_val:016x}",
                            "ctrl": decode_control_word(hi_val),
                            "cls": classify_sass_opcode(opcode),
                            "src_file": cur_src_file,
                            "src_line": cur_src_line,
                            "inlined_chain": [dict(frame) for frame in cur_inlined_chain],
                            "ptx_line": cur_ptx_line,
                        }
                    )
                    i += 2
                    continue
        i += 1

    return {"target": target, "functions": functions}


# ---------------------------------------------------------------------------
# nvdisasm -c -plr -lrm=narrow parser
# ---------------------------------------------------------------------------


def parse_life_ranges(plr_text: str) -> dict[str, Any]:
    """Parse ``nvdisasm -c -plr -lrm=narrow`` register life-range tables.

    Column headers are parsed dynamically because different kernels/arches emit
    different register classes (e.g. ``GPR``, ``UGPR``, ``PRED``, ``UPRED``,
    ``BGPR``).
    """
    functions: dict[str, dict[str, Any]] = {}
    cur_name: str | None = None
    cur_cols: list[str] = []
    cur_by_pc: dict[int, dict[str, int]] = {}
    cur_peaks: dict[str, int] = {}
    saw_sep = False
    in_symbols = False

    def _ensure_fn(name: str, *, inherit_cols: bool = False) -> None:
        nonlocal cur_name, cur_cols, cur_by_pc, cur_peaks, saw_sep
        if cur_name == name:
            return
        prev_cols = list(cur_cols) if inherit_cols else []
        cur_name = name
        if name not in functions:
            functions[name] = {"columns": list(prev_cols), "peaks": {c: 0 for c in prev_cols}, "by_pc": {}}
        elif prev_cols and not functions[name]["columns"]:
            functions[name]["columns"].extend(prev_cols)
            for c in prev_cols:
                functions[name]["peaks"].setdefault(c, 0)
        entry = functions[name]
        cur_cols = entry["columns"]
        cur_by_pc = entry["by_pc"]
        cur_peaks = entry["peaks"]
        saw_sep = False

    for line in plr_text.splitlines():
        if _NV_SYMBOLS_RE.match(line):
            in_symbols = True
            continue
        if in_symbols:
            continue

        sm = _NV_SECTION_RE.match(line)
        if sm:
            _ensure_fn(sm.group("name"), inherit_cols=False)
            continue

        fm = _NV_TYPE_FUNC_RE.match(line)
        if fm:
            # Sub-functions ($__internal_*) inside the same .section do not
            # repeat the | GPR | PRED | ... | header line in nvdisasm -plr.
            _ensure_fn(fm.group("name"), inherit_cols=True)
            continue

        if _PLR_SEP_RE.search(line):
            saw_sep = True
            continue

        im = _PLR_INSTR_RE.match(line)
        if im and cur_name is not None and cur_cols:
            pc = int(im.group("pc"), 16)
            cells = im.group("cols").split("|")
            row: dict[str, int] = {}
            for idx, col in enumerate(cur_cols):
                if idx < len(cells):
                    nm = _PLR_LEAD_INT_RE.match(cells[idx])
                    val = int(nm.group(1)) if nm else 0
                else:
                    val = 0
                row[col] = val
                if val > cur_peaks.get(col, 0):
                    cur_peaks[col] = val
            cur_by_pc[pc] = row
            saw_sep = False
            continue

        if saw_sep and cur_name is not None:
            hm = _PLR_HDR_RE.search(line)
            if hm:
                raw_cells = [c.strip() for c in hm.group("cols").split("|")]
                if raw_cells and all(re.match(r"^[A-Za-z][A-Za-z0-9_]*$", c) for c in raw_cells if c):
                    names = [c for c in raw_cells if c]
                    if names:
                        cur_cols.clear()
                        cur_cols.extend(names)
                        for c in names:
                            cur_peaks.setdefault(c, 0)
                saw_sep = False

    return {"functions": functions}


# ---------------------------------------------------------------------------
# nvdisasm -c -bbcfg -poff DOT parser
# ---------------------------------------------------------------------------


def _unescape_dot_label(raw: str) -> str:
    """Unescape Graphviz Mrecord label escapes while keeping record separators."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in ("l", "n", "r"):
                out.append("\n")
            elif nxt == " ":
                out.append(" ")
            elif nxt == "t":
                out.append("\t")
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_dot_clusters(dot_text: str) -> list[tuple[str, str]]:
    """Extract ``(func_name, raw_cluster_dot)`` pairs respecting quoted strings."""
    clusters: list[tuple[str, str]] = []
    pos = 0
    n = len(dot_text)
    while pos < n:
        m = _DOT_CLUSTER_RE.search(dot_text, pos)
        if not m:
            break
        fn_name = m.group("name")
        start = m.start()
        brace_start = m.end() - 1
        depth = 0
        in_str = False
        escaped = False
        i = brace_start
        while i < n:
            ch = dot_text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        clusters.append((fn_name, dot_text[start : i + 1]))
                        pos = i + 1
                        break
            i += 1
        else:
            clusters.append((fn_name, dot_text[start:]))
            break
    return clusters


def _parse_dot_node_label(raw_label: str) -> tuple[list[int], list[str]]:
    """Extract ``(pcs, instr_lines)`` from an ``nvdisasm -bbcfg -poff`` label."""
    s = raw_label.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    pcs: list[int] = []
    instr_lines: list[str] = []
    # Split record cells on unescaped '|' first, then unescape line breaks.
    segments = re.split(r"(?<!\\)\|", s)
    for seg in segments:
        unesc = _unescape_dot_label(seg)
        for ln in unesc.splitlines():
            stripped = ln.strip()
            if not stripped:
                continue
            pm = _DOT_LABEL_PC_RE.match(stripped)
            if pm:
                pc = int(pm.group("pc"), 16)
                pcs.append(pc)
                instr_lines.append(f"{pm.group('pc').lower()}: {pm.group('text').strip()}")
    return pcs, instr_lines


def _iter_dot_statements(cluster_body: str) -> list[str]:
    """Split a DOT cluster body into logical statements outside quoted strings."""
    stmts: list[str] = []
    buf: list[str] = []
    in_str = False
    escaped = False
    bracket_depth = 0
    for ch in cluster_body:
        if in_str:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
            if bracket_depth == 0:
                stmt = "".join(buf).strip()
                if stmt:
                    stmts.append(stmt)
                buf = []
        elif ch == ";" and bracket_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


_DOT_NODE_DEF_RE = re.compile(
    r'^\s*(?:"(?P<id_q>[^"]+)"|(?P<id_u>[^\s\[=]+))\s*\[label="(?P<label>(?:[^"\\]|\\.)*)"',
    re.DOTALL,
)


def parse_bbcfg(dot_text: str) -> dict[str, Any]:
    """Parse ``nvdisasm -c -bbcfg -poff`` DOT output into blocks and edges."""
    functions: dict[str, dict[str, Any]] = {}
    for fn_name, raw_cluster in _extract_dot_clusters(dot_text):
        first_brace = raw_cluster.find("{")
        last_brace = raw_cluster.rfind("}")
        body = raw_cluster[first_brace + 1 : last_brace] if first_brace >= 0 and last_brace > first_brace else ""

        blocks: list[dict[str, Any]] = []
        block_by_id: dict[str, dict[str, Any]] = {}
        raw_edges: list[tuple[str, str]] = []

        for stmt in _iter_dot_statements(body):
            em = _DOT_EDGE_RE.match(stmt)
            if em and "->" in stmt and not stmt.lstrip().startswith(('node ', 'edge ', 'graph ')):
                src = em.group("src_q") if em.group("src_q") is not None else em.group("src_u")
                dst = em.group("dst_q") if em.group("dst_q") is not None else em.group("dst_u")
                raw_edges.append((src, dst))
                continue

            if stmt.startswith(("node ", "edge ", "graph ", "node[", "edge[", "graph[")):
                continue

            nm = _DOT_NODE_DEF_RE.match(stmt)
            if nm:
                nid = nm.group("id_q") if nm.group("id_q") is not None else nm.group("id_u")
                pcs, instr_lines = _parse_dot_node_label(nm.group("label"))
                blk: dict[str, Any] = {
                    "id": nid,
                    "pcs": pcs,
                    "pc_start": min(pcs) if pcs else None,
                    "pc_end": max(pcs) if pcs else None,
                    "lines": instr_lines,
                }
                blocks.append(blk)
                block_by_id[nid] = blk

        # Compute dominators from the entry block so loop back-edges are true
        # natural-loop back-edges (dst dominates src), not merely lower-PC jumps
        # to compiler-reordered cold blocks.
        dom: dict[str, set[str]] = {}
        if blocks:
            all_ids = [b["id"] for b in blocks]
            all_set = set(all_ids)
            entry_id = all_ids[0]
            preds: dict[str, list[str]] = {bid: [] for bid in all_ids}
            for src, dst in raw_edges:
                if src in all_set and dst in all_set:
                    preds[dst].append(src)
            dom[entry_id] = {entry_id}
            for bid in all_ids[1:]:
                dom[bid] = set(all_set)
            changed = True
            while changed:
                changed = False
                for bid in all_ids[1:]:
                    if not preds[bid]:
                        new_dom = {bid}
                    else:
                        new_dom = set.intersection(*(dom[p] for p in preds[bid])) | {bid}
                    if new_dom != dom[bid]:
                        dom[bid] = new_dom
                        changed = True

        edges: list[dict[str, Any]] = []
        for src, dst in raw_edges:
            sb = block_by_id.get(src)
            db = block_by_id.get(dst)
            if src in dom and dst in dom:
                is_backedge = dst in dom[src]
            else:
                is_backedge = (
                    sb is not None
                    and db is not None
                    and sb["pc_start"] is not None
                    and db["pc_start"] is not None
                    and db["pc_start"] <= sb["pc_start"]
                )
            edges.append({"src": src, "dst": dst, "is_backedge": is_backedge})

        functions[fn_name] = {
            "dot": raw_cluster,
            "blocks": blocks,
            "edges": edges,
        }

    return {"functions": functions}


# ---------------------------------------------------------------------------
# nvdisasm --emit-json [--annotate] parser
# ---------------------------------------------------------------------------


def parse_nvdisasm_json(json_text: str) -> dict[str, Any]:
    """Parse ``nvdisasm --emit-json [--annotate]`` output.

    Returns ``{"meta", "counts", "functions", "annotations"}``.
    """
    if not json_text or not json_text.strip():
        return {"meta": {}, "counts": {}, "functions": {}, "annotations": []}

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        return {"meta": {}, "counts": {}, "functions": {}, "annotations": []}

    meta: dict[str, Any] = {}
    func_list: list[dict[str, Any]] = []
    top_annotations: list[Any] = []

    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            meta = dict(data[0])
            if isinstance(meta.get("annotations"), list):
                top_annotations = list(meta["annotations"])
        if len(data) > 1 and isinstance(data[1], list):
            func_list = [item for item in data[1] if isinstance(item, dict)]
    elif isinstance(data, dict):
        meta = {k: v for k, v in data.items() if k != "functions"}
        if isinstance(data.get("functions"), list):
            func_list = [item for item in data["functions"] if isinstance(item, dict)]
        if isinstance(data.get("annotations"), list):
            top_annotations = list(data["annotations"])

    counts: dict[str, int] = {}
    functions: dict[str, dict[str, Any]] = {}
    for fn in func_list:
        name = fn.get("function-name") or fn.get("name") or ""
        if not name:
            continue
        insns = fn.get("sass-instructions") or []
        counts[name] = len(insns)
        fn_annotations: list[Any] = []
        if fn.get("annotations"):
            fn_annotations = list(fn["annotations"]) if isinstance(fn["annotations"], list) else [fn["annotations"]]
        else:
            for idx, ins in enumerate(insns):
                if isinstance(ins, dict) and "annotations" in ins:
                    fn_annotations.append({"index": idx, "annotations": ins["annotations"]})
        functions[name] = {
            "start": fn.get("start"),
            "length": fn.get("length"),
            "n_instrs": len(insns),
            "other_attributes": fn.get("other-attributes"),
            "annotations": fn_annotations,
        }

    return {
        "meta": meta,
        "counts": counts,
        "functions": functions,
        "annotations": top_annotations,
    }


def parse_nvdisasm_json_counts(json_text: str) -> dict[str, int]:
    """Return ``{func_name: len(sass_instructions)}`` from ``nvdisasm --emit-json``."""
    return parse_nvdisasm_json(json_text)["counts"]


# ---------------------------------------------------------------------------
# tileiras YAML remarks parser (pure stdlib)
# ---------------------------------------------------------------------------

_YAML_DOC_RE = re.compile(r"^---\s*!(?P<kind>[A-Za-z0-9_]+)\s*$")
_YAML_KV_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<val>.*)$")
_YAML_LIST_KV_RE = re.compile(r"^\s*-\s*(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<val>.*)$")
_YAML_INLINE_LOC_RE = re.compile(r"^\{\s*(?P<body>.*)\s*\}$")


def _unquote_yaml(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        inner = inner.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
        return inner
    return s


def _parse_inline_debug_loc(val: str) -> dict[str, Any] | None:
    m = _YAML_INLINE_LOC_RE.match(val.strip())
    if not m:
        return None
    body = m.group("body")
    out: dict[str, Any] = {}
    for pair in re.finditer(
        r"(File|Line|Column)\s*:\s*('(?:''|[^'])*'|\"(?:\\.|[^\"])*\"|[^,}]+)",
        body,
    ):
        k = pair.group(1).lower()
        v = _unquote_yaml(pair.group(2))
        if k in ("line", "column"):
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
        else:
            out[k] = v
    return out or None


def parse_tileiras_remarks(yaml_text: str) -> list[dict[str, Any]]:
    """Parse ``tileiras --remarks=all --remark-format=yaml`` remarks.

    Handles ``--- !Passed`` / ``!Missed`` / ``!Failure`` / ``!Analysis``
    documents, ``Pass``, ``Name``, ``DebugLoc``, ``Function``, and ``Args``
    (deduplicating repeated identical ``Reason:`` lines while preserving order).
    """
    remarks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_args = False
    in_debug_loc = False
    seen_reasons: set[str] = set()

    def _flush() -> None:
        nonlocal cur, in_args, in_debug_loc, seen_reasons
        if cur is not None:
            remarks.append(cur)
        cur = None
        in_args = False
        in_debug_loc = False
        seen_reasons = set()

    for line in yaml_text.splitlines():
        dm = _YAML_DOC_RE.match(line)
        if dm:
            _flush()
            cur = {
                "kind": dm.group("kind"),
                "pass": "",
                "name": "",
                "function": "",
                "debug_loc": None,
                "remark_id": None,
                "remark": "",
                "reasons": [],
                "args": [],
            }
            continue

        if line.strip() == "...":
            _flush()
            continue

        if cur is None:
            continue

        if in_args:
            lm = _YAML_LIST_KV_RE.match(line)
            if lm:
                k = lm.group("key")
                v = _unquote_yaml(lm.group("val"))
                if k == "Reason":
                    if v in seen_reasons:
                        continue
                    seen_reasons.add(v)
                    cur["reasons"].append(v)
                elif k == "RemarkId":
                    try:
                        cur["remark_id"] = int(v)
                    except ValueError:
                        pass
                elif k == "Remark":
                    cur["remark"] = v
                cur["args"].append({k: v})
                continue
            if line.strip() and not line[0].isspace():
                in_args = False
            else:
                continue

        if in_debug_loc:
            if line and line[0].isspace():
                kvm = _YAML_KV_RE.match(line.strip())
                if kvm:
                    dk = kvm.group("key").lower()
                    dv = _unquote_yaml(kvm.group("val"))
                    if cur["debug_loc"] is None:
                        cur["debug_loc"] = {}
                    if dk in ("line", "column"):
                        try:
                            cur["debug_loc"][dk] = int(dv)
                        except ValueError:
                            cur["debug_loc"][dk] = dv
                    else:
                        cur["debug_loc"][dk] = dv
                continue
            in_debug_loc = False

        km = _YAML_KV_RE.match(line)
        if not km:
            continue
        key = km.group("key")
        val = km.group("val").strip()
        if key == "Pass":
            cur["pass"] = _unquote_yaml(val)
        elif key == "Name":
            cur["name"] = _unquote_yaml(val)
        elif key == "Function":
            cur["function"] = _unquote_yaml(val)
        elif key == "DebugLoc":
            if val:
                cur["debug_loc"] = _parse_inline_debug_loc(val)
            else:
                in_debug_loc = True
        elif key == "Args":
            in_args = True

    _flush()
    return remarks


# ---------------------------------------------------------------------------
# Region scoping
# ---------------------------------------------------------------------------


def _norm_path(path: str, base_dir: str | None = None) -> str:
    if not path:
        return ""
    p = path.replace("\\", "/")
    if base_dir and not os.path.isabs(p):
        p = os.path.normpath(os.path.join(base_dir, p)).replace("\\", "/")
    else:
        p = os.path.normpath(p).replace("\\", "/")
    return p


def _instr_frames(ins: dict[str, Any]) -> list[tuple[str, int]]:
    chain = ins.get("inlined_chain") or []
    frames: list[tuple[str, int]] = []
    for frame in chain:
        f = frame.get("file") or ""
        ln = frame.get("line")
        if f and ln is not None:
            frames.append((f, int(ln)))
    if not frames:
        f = ins.get("src_file") or ""
        ln = ins.get("src_line")
        if f and ln is not None:
            frames.append((f, int(ln)))
    return frames


def _match_path_exact_or_suffix(path: str, target: str, base_dir: str | None) -> bool:
    np = _norm_path(path, base_dir)
    nt = _norm_path(target, base_dir)
    if not np or not nt:
        return False
    return np == nt or np.endswith("/" + nt) or nt.endswith("/" + np)


def _match_path_basename(path: str, target: str) -> bool:
    if not path or not target:
        return False
    return os.path.basename(path.replace("\\", "/")) == os.path.basename(target.replace("\\", "/"))


def scope_regions(
    parsed_sass: dict[str, Any],
    bbcfg: dict[str, Any],
    source_regions: list[dict[str, Any]],
    base_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Attribute SASS instructions and enclosing BBs to ``CLAUDEBOLT-BEGIN/END`` regions."""
    results: list[dict[str, Any]] = []
    bbcfg_fns = (bbcfg or {}).get("functions", {})
    sass_fns = (parsed_sass or {}).get("functions", [])

    for region in source_regions:
        r_name = region["name"]
        r_file = region["file"]
        start_line = int(region["start_line"])
        end_line = int(region["end_line"])

        for fn in sass_fns:
            fn_name = fn["name"]
            instrs = fn.get("instrs", [])
            instr_by_pc = {ins["pc"]: ins for ins in instrs}

            # Prefer normalized exact/suffix match; fall back to basename only
            # when the region file has no exact/suffix match anywhere in fn.
            use_basename = not any(
                _match_path_exact_or_suffix(fpath, r_file, base_dir)
                for ins in instrs
                for fpath, _ in _instr_frames(ins)
            )

            attributed_pcs: list[int] = []
            for ins in instrs:
                matched = False
                for fpath, fline in _instr_frames(ins):
                    if not (start_line <= fline <= end_line):
                        continue
                    if use_basename:
                        if _match_path_basename(fpath, r_file):
                            matched = True
                            break
                    elif _match_path_exact_or_suffix(fpath, r_file, base_dir):
                        matched = True
                        break
                if matched:
                    attributed_pcs.append(ins["pc"])

            if not attributed_pcs:
                continue

            attr_set = set(attributed_pcs)
            enclosing_bbs: list[dict[str, Any]] = []
            for bb in bbcfg_fns.get(fn_name, {}).get("blocks", []):
                bb_pcs = bb.get("pcs", [])
                if not any(pc in attr_set for pc in bb_pcs):
                    continue
                total = len(bb_pcs)
                attributed = 0
                line0 = 0
                other = 0
                for pc in bb_pcs:
                    if pc in attr_set:
                        attributed += 1
                    else:
                        ins = instr_by_pc.get(pc)
                        src_line = ins.get("src_line") if ins is not None else None
                        if ins is not None and (src_line == 0 or src_line is None):
                            line0 += 1
                        else:
                            other += 1
                enclosing_bbs.append(
                    {
                        "id": bb["id"],
                        "pc_start": bb["pc_start"],
                        "pc_end": bb["pc_end"],
                        "total": total,
                        "attributed": attributed,
                        "line0": line0,
                        "other": other,
                    }
                )

            results.append(
                {
                    "name": r_name,
                    "function": fn_name,
                    "file": r_file,
                    "start_line": start_line,
                    "end_line": end_line,
                    "attributed_pcs": attributed_pcs,
                    "enclosing_bbs": enclosing_bbs,
                }
            )

    return results


# ---------------------------------------------------------------------------
# Summary & artifact builder
# ---------------------------------------------------------------------------


def summarize_function(fn: dict[str, Any]) -> dict[str, Any]:
    """Compute stall, yield, class, and scoreboard barrier histograms for a function."""
    instrs = fn.get("instrs", [])
    n_instrs = len(instrs)
    stall_hist = [0] * 16
    total_stall = 0
    yield_count = 0
    class_counts: Counter[str] = Counter()
    wr = {f"B{b}": 0 for b in range(6)}
    rd = {f"B{b}": 0 for b in range(6)}
    wait = {f"B{b}": 0 for b in range(6)}

    for ins in instrs:
        ctrl = ins.get("ctrl") or {}
        stall = int(ctrl.get("stall", 0))
        if 0 <= stall < 16:
            stall_hist[stall] += 1
        total_stall += stall
        if ctrl.get("yield_flag"):
            yield_count += 1
        class_counts[ins.get("cls") or "OTHER"] += 1

        wrtdb = ctrl.get("wrtdb")
        if wrtdb is not None and 0 <= wrtdb <= 5:
            wr[f"B{wrtdb}"] += 1
        readb = ctrl.get("readb")
        if readb is not None and 0 <= readb <= 5:
            rd[f"B{readb}"] += 1
        for b in ctrl.get("wait_barriers") or []:
            if 0 <= b <= 5:
                wait[f"B{b}"] += 1

    avg_stall = round(total_stall / n_instrs, 4) if n_instrs else 0.0
    yield_pct = round(100.0 * yield_count / n_instrs, 2) if n_instrs else 0.0

    return {
        "n_instrs": n_instrs,
        "total_stall": total_stall,
        "avg_stall": avg_stall,
        "stall_hist": stall_hist,
        "yield_count": yield_count,
        "yield_pct": yield_pct,
        "class_counts": dict(class_counts),
        "barrier_counts": {"wr": wr, "rd": rd, "wait": wait},
    }


def build_sass_artifact(
    nvdisasm_text: str,
    plr_text: str = "",
    bbcfg_dot: str = "",
    json_text: str = "",
    source_regions: list[dict[str, Any]] | None = None,
    base_dir: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete ``sass.json`` artifact from vendor-tool outputs."""
    if not nvdisasm_text or not nvdisasm_text.strip():
        return {
            "available": False,
            "reason": "no nvdisasm output",
            "target": "",
            "functions": [],
            "bbcfg": {"functions": {}},
            "json_meta": {},
            "regions": [],
        }

    parsed = parse_nvdisasm(nvdisasm_text)
    if not parsed["functions"]:
        return {
            "available": False,
            "reason": "no functions found in nvdisasm output",
            "target": parsed["target"],
            "functions": [],
            "bbcfg": {"functions": {}},
            "json_meta": {},
            "regions": [],
        }

    plr_data = parse_life_ranges(plr_text) if plr_text else {"functions": {}}
    bbcfg_data = parse_bbcfg(bbcfg_dot) if bbcfg_dot else {"functions": {}}
    json_meta = parse_nvdisasm_json(json_text) if json_text else {}

    out_functions: list[dict[str, Any]] = []
    for fn in parsed["functions"]:
        fn_name = fn["name"]
        plr_fn = plr_data["functions"].get(fn_name)
        by_pc = plr_fn["by_pc"] if plr_fn else {}
        peaks = dict(plr_fn["peaks"]) if plr_fn else {}
        live_columns = list(plr_fn["columns"]) if plr_fn else []

        merged_instrs = []
        for ins in fn["instrs"]:
            entry = dict(ins)
            entry["live"] = dict(by_pc.get(ins["pc"], {}))
            merged_instrs.append(entry)

        merged_fn = {
            "name": fn_name,
            "line_start": fn["line_start"],
            "instrs": merged_instrs,
            "live_columns": live_columns,
            "peaks": peaks,
            "summary": summarize_function(fn),
        }
        out_functions.append(merged_fn)

    regions = (
        scope_regions(parsed, bbcfg_data, source_regions, base_dir=base_dir)
        if source_regions
        else []
    )

    return {
        "available": True,
        "target": parsed["target"],
        "functions": out_functions,
        "bbcfg": bbcfg_data,
        "json_meta": json_meta,
        "regions": regions,
    }
