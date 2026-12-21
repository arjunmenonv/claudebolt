"""Correlate generated code back to the source that produced it.

Two independent sources of truth, both switched on by ``-gline-tables-only``:

* **LLVM IR** carries ``!dbg !123`` on instructions, resolved through
  ``!123 = !DILocation(line: 88, column: 7, scope: !456)`` and a chain of
  ``!DILexicalBlock`` / ``!DISubprogram`` scopes down to a ``!DIFile``.
* **GCN assembly** carries DWARF ``.loc <file> <line> <col>`` directives against
  a ``.file`` table, which is how we attribute *machine instructions* to source
  lines - the number an Nsight-style source view actually wants.

Everything here is plain text parsing: no LLVM bindings, no DWARF library.  The
output is `SourceIndex`, which `collect.py` serialises to ``sources.json`` next
to copies of the source files themselves, so the viewer can show source without
reaching back into the user's tree.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: `!123 = !DILocation(line: 88, column: 7, scope: !456, inlinedAt: !789)`
#: `inlinedAt` always points at a `distinct !DILocation`, so accept both spellings
_DILOCATION_RE = re.compile(
    r"^!(?P<id>\d+) = (?:distinct )?!DILocation\("
    r"line:\s*(?P<line>\d+)"
    r"(?:,\s*column:\s*(?P<col>\d+))?"
    r"(?:,\s*scope:\s*!(?P<scope>\d+))?"
    r"(?:,\s*inlinedAt:\s*!(?P<inlined>\d+))?"
)

#: any scope that can carry a `file:` operand (DISubprogram, DILexicalBlock...)
_DISCOPE_RE = re.compile(r"^!(?P<id>\d+) = (?:distinct )?!DI\w+\((?P<body>.*)\)\s*$")

#: `!3 = !DIFile(filename: "conv_kernel.hpp", directory: "/home/...")`
_DIFILE_RE = re.compile(
    r'^!(?P<id>\d+) = !DIFile\(filename:\s*"(?P<name>[^"]*)"'
    r'(?:,\s*directory:\s*"(?P<dir>[^"]*)")?'
)

#: `.file 1 "/dir" "name.hpp"` / `.file 1 "path"` / `.file "path"`
_ASM_FILE_RE = re.compile(
    r'^\s*\.file\s+(?:(?P<idx>\d+)\s+)?"(?P<a>(?:[^"\\]|\\.)*)"' r'(?:\s+"(?P<b>(?:[^"\\]|\\.)*)")?'
)

#: `.loc 1 88 7 prologue_end`
_ASM_LOC_RE = re.compile(r"^\s*\.loc\s+(?P<file>\d+)\s+(?P<line>\d+)(?:\s+(?P<col>\d+))?")

#: a trailing `!dbg !123` on an IR or MIR instruction
_DBG_REF_RE = re.compile(r"!dbg !(?P<id>\d+)")

#: `path:line:col` inside a MIR trailing comment
_MIR_LOC_RE = re.compile(r"(?P<path>[^\s@\[\];:]+):(?P<line>\d+):(?P<col>\d+)")

#: source files bigger than this are indexed but not copied into the run
MAX_SOURCE_BYTES = 2 * 1024 * 1024

#: `# CLAUDEBOLT-BEGIN name`, `// LLVM-MCA-END`, `/* CLAUDEBOLT-BEGIN name */`,
#: `asm volatile("# LLVM-MCA-BEGIN name\n\t" ...)`
_REGION_MARKER_RE = re.compile(
    r"(?:#|//|/\*)\s*(?P<kind>CLAUDEBOLT|LLVM-MCA)-(?P<op>BEGIN|END)"
    r"(?:[ \t]+(?P<name>[^\r\n*/\"'\\,;)]+))?"
)

#: `nvdisasm -c -gi -gp`:
#: `//## File "/path/to/file.py", line 10[, inlined at "/other", line 20]`
_NVDISASM_FILE_RE = re.compile(
    r'^\s*//##\s*File\s+"(?P<file>(?:[^"\\]|\\.)*)"\s*,\s*line\s+(?P<line>\d+)(?P<rest>.*)$'
)
_NVDISASM_INLINED_RE = re.compile(
    r'\binlined\s+at\s+"(?P<file>(?:[^"\\]|\\.)*)"\s*,\s*line\s+(?P<line>\d+)',
    re.IGNORECASE,
)
#: Actual SASS instruction line from `nvdisasm` (with or without `-hex`),
#: e.g. `/*0000*/   LDC R1, c[0x0][0x37c] ;   /* 0x... */`
_SASS_INSN_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s+.*;")

#: MLIR location attribute table entry: `#loc1 = loc(...)` or `#loc14 = #cuda_tile.di_loc<...>`
_MLIR_LOC_DEF_RE = re.compile(r"^\s*(?P<id>#loc\w*)\s*=\s*(?P<rhs>.+?)\s*$")
#: MLIR file:line:col tuple: `"/path/to/file.py":12:5`
_MLIR_FILE_LOC_RE = re.compile(
    r'^"(?P<file>(?:[^"\\]|\\.)*)"\s*:\s*(?P<line>\d+)\s*:\s*(?P<col>\d+)$'
)
#: MLIR named location: `"name"(inner)`
_MLIR_NAMED_LOC_RE = re.compile(r'^"(?:[^"\\]|\\.)*"\s*\((?P<inner>.*)\)\s*$')
#: MLIR `#cuda_tile.di_loc<#loc7 in #di_subprogram>`
_MLIR_CUDA_TILE_DILOC_RE = re.compile(
    r"^#cuda_tile\.di_loc<\s*(?P<ref>#loc\w*)\s+in\s+.*>$"
)
#: MLIR attribute/type alias definition lines (skipped when annotating ops)
_MLIR_DEF_LINE_RE = re.compile(r"^\s*[#!][A-Za-z0-9_.]+\s*=")
#: Match a `loc(` token boundary
_MLIR_LOC_START_RE = re.compile(r"\bloc\(")


# --------------------------------------------------------------------------
# LLVM IR
# --------------------------------------------------------------------------


def parse_ir_locations(text: str) -> dict[int, dict[str, Any]]:
    """Map ``!dbg`` metadata id -> ``{"file", "line", "col", "inlined_at"}``.

    Only the metadata table is read, so this is cheap enough to run per pass.
    Unresolvable scopes yield an entry with an empty ``file`` rather than being
    dropped: a line number alone is still worth showing.
    """
    files: dict[int, str] = {}
    scope_file: dict[int, int] = {}
    locs: dict[int, dict[str, Any]] = {}

    for ln in text.split("\n"):
        if not ln.startswith("!"):
            continue
        m = _DIFILE_RE.match(ln)
        if m:
            name, directory = m.group("name"), m.group("dir") or ""
            files[int(m.group("id"))] = str(Path(directory) / name) if directory else name
            continue
        m = _DILOCATION_RE.match(ln)
        if m:
            locs[int(m.group("id"))] = {
                "line": int(m.group("line")),
                "col": int(m.group("col") or 0),
                "scope": int(m.group("scope")) if m.group("scope") else None,
                "inlined_at": int(m.group("inlined")) if m.group("inlined") else None,
            }
            continue
        m = _DISCOPE_RE.match(ln)
        if m:
            f = re.search(r"\bfile:\s*!(\d+)", m.group("body"))
            if f:
                scope_file[int(m.group("id"))] = int(f.group(1))

    for loc in locs.values():
        scope = loc.pop("scope")
        fid = scope_file.get(scope) if scope is not None else None
        loc["file"] = files.get(fid, "") if fid is not None else ""
    return locs


def annotate_ir_lines(text: str) -> list[dict[str, Any] | None]:
    """Per line of `text`, the source location it came from (or ``None``)."""
    locs = parse_ir_locations(text)
    out: list[dict[str, Any] | None] = []
    for ln in text.split("\n"):
        m = _DBG_REF_RE.search(ln)
        out.append(locs.get(int(m.group("id"))) if m else None)
    return out


# --------------------------------------------------------------------------
# Machine IR
# --------------------------------------------------------------------------


def parse_mir_location(line: str) -> dict[str, Any] | None:
    """The source location a MIR instruction carries, or ``None``.

    MIR prints its ``debug-location !21`` *already resolved*, as a trailing
    comment::

        %0:sreg_64 = COPY %4, debug-location !21; hip_runtime.h:253:58 @[ t.hip.cpp:3:11 ]

    which is the only self-contained location info in a pass dump: LLVM IR
    prints a bare ``!dbg !21`` whose metadata table is absent from
    function-scope dumps *and* renumbered from pass to pass, so it cannot be
    resolved after the fact.  The last entry of the ``@[...]`` inline chain is
    the user's own code, which is the one worth correlating on.
    """
    if "debug-location" not in line:
        return None
    comment = line.rpartition(";")[2]
    found = _MIR_LOC_RE.findall(comment)
    if not found:
        return None
    path, ln, col = found[0]
    root_path, root_line, _ = found[-1]
    return {
        "file": path,
        "line": int(ln),
        "col": int(col),
        "inlined_from": {"file": root_path, "line": int(root_line)} if len(found) > 1 else None,
    }


def annotate_mir_lines(text: str) -> list[dict[str, Any] | None]:
    """Per line of `text`, the source location it carries (or ``None``)."""
    return [parse_mir_location(ln) for ln in text.split("\n")]


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def parse_asm_file_table(text: str) -> dict[int, str]:
    """DWARF ``.file`` index -> path, as spelled in the assembly."""
    table: dict[int, str] = {}
    next_implicit = 1
    for ln in text.split("\n"):
        if ".file" not in ln:
            continue
        m = _ASM_FILE_RE.match(ln)
        if not m:
            continue
        # two quoted strings means "directory" "name"; one means a whole path
        path = str(Path(m.group("a")) / m.group("b")) if m.group("b") else m.group("a")
        if m.group("idx") is not None:
            table[int(m.group("idx"))] = path
        else:
            table[next_implicit] = path
            next_implicit += 1
    return table


def _is_instruction(line: str) -> bool:
    """Whether an assembly line is a real instruction rather than a directive."""
    s = line.strip()
    if not s or s.startswith((".", "//", ";", "#")):
        return False
    return not s.endswith(":")  # labels


def count_asm_lines(text: str) -> dict[str, int]:
    """Machine instructions attributed to each ``"<path>:<line>"``.

    A ``.loc`` directive applies to every instruction that follows it until the
    next one, which is exactly the attribution Nsight Compute shows beside each
    source line.
    """
    table = parse_asm_file_table(text)
    counts: dict[str, int] = {}
    key: str | None = None
    for ln in text.split("\n"):
        m = _ASM_LOC_RE.match(ln)
        if m:
            path = table.get(int(m.group("file")), f"<file {m.group('file')}>")
            key = f"{path}:{m.group('line')}"
            continue
        if key and _is_instruction(ln):
            counts[key] = counts.get(key, 0) + 1
    return counts


def annotate_asm_lines(text: str) -> list[str | None]:
    """Per line of `text`, the ``"<path>:<line>"`` in force there."""
    table = parse_asm_file_table(text)
    out: list[str | None] = []
    key: str | None = None
    for ln in text.split("\n"):
        m = _ASM_LOC_RE.match(ln)
        if m:
            path = table.get(int(m.group("file")), f"<file {m.group('file')}>")
            key = f"{path}:{m.group('line')}"
        out.append(key if _is_instruction(ln) else None)
    return out


# --------------------------------------------------------------------------
# Source regions
# --------------------------------------------------------------------------


def parse_source_regions(text: str, path: str = "") -> list[dict[str, Any]]:
    """Extract named source regions marked with CLAUDEBOLT / LLVM-MCA comments.

    Recognises ``# CLAUDEBOLT-BEGIN <name>`` / ``# CLAUDEBOLT-END``,
    ``# LLVM-MCA-BEGIN <name>`` / ``# LLVM-MCA-END``, C++ ``// ...`` and
    ``/* ... */`` comments, and inline asm strings such as
    ``asm volatile("# LLVM-MCA-BEGIN <name>")``.  Nested and multiple named
    regions are tracked with a stack.

    Returns ``[{"name": str, "file": str, "start_line": int, "end_line": int}]``
    with 1-based inclusive line numbers, sorted by ``(start_line, end_line)``.
    """
    stack: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []

    for lineno, line in enumerate(text.split("\n"), start=1):
        for m in _REGION_MARKER_RE.finditer(line):
            kind = m.group("kind")
            op = m.group("op")
            name = (m.group("name") or "").strip()
            if op == "BEGIN":
                stack.append({"name": name, "kind": kind, "start_line": lineno})
            else:
                match_idx: int | None = None
                if name:
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i]["kind"] == kind and stack[i]["name"] == name:
                            match_idx = i
                            break
                    if match_idx is None:
                        for i in range(len(stack) - 1, -1, -1):
                            if stack[i]["name"] == name:
                                match_idx = i
                                break
                else:
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i]["kind"] == kind:
                            match_idx = i
                            break
                if match_idx is None and stack:
                    match_idx = len(stack) - 1
                if match_idx is not None:
                    entry = stack.pop(match_idx)
                    regions.append(
                        {
                            "name": entry["name"],
                            "file": path,
                            "start_line": entry["start_line"],
                            "end_line": lineno,
                        }
                    )

    regions.sort(key=lambda r: (r["start_line"], r["end_line"]))
    return regions


# --------------------------------------------------------------------------
# PTX
# --------------------------------------------------------------------------


def parse_ptx_file_table(ptx_text: str) -> dict[int, str]:
    """PTX ``.file <idx> "<path>"`` table -> path, as spelled in the PTX."""
    return parse_asm_file_table(ptx_text)


def _is_ptx_instruction(line: str) -> bool:
    """Whether a PTX line is an actual instruction rather than a directive/label."""
    s = line.strip()
    if not s or s.startswith((".", "//", "/*", "*/", "{", "}", "(", ")")):
        return False
    return not s.endswith(":")


def annotate_ptx_lines(ptx_text: str) -> list[str | None]:
    """Per line of `ptx_text`, the ``"<path>:<line>"`` in force there."""
    table = parse_ptx_file_table(ptx_text)
    out: list[str | None] = []
    key: str | None = None
    for ln in ptx_text.split("\n"):
        m = _ASM_LOC_RE.match(ln)
        if m:
            line_no = int(m.group("line"))
            if line_no <= 0:
                key = None
            else:
                path = table.get(int(m.group("file")), f"<file {m.group('file')}>")
                key = f"{path}:{line_no}"
            out.append(None)
            continue
        out.append(key if _is_ptx_instruction(ln) else None)
    return out


# --------------------------------------------------------------------------
# NVIDIA SASS (nvdisasm)
# --------------------------------------------------------------------------


def parse_nvdisasm_locations(sass_text: str) -> dict[int, dict[str, Any]]:
    """Parse ``nvdisasm -c -gi -gp -hex`` location comments for SASS instructions.

    Consecutive ``//## File ...`` comments apply to following SASS instructions
    until updated.  Source locations and ``.nv_debug_ptx_txt`` line references
    persist independently when only one of them is updated.

    Returns ``{1_based_line: {"file", "line", "inlined_chain", "ptx_line"}}``
    ONLY for actual instruction lines (``/*xxxx*/ ... ;``).
    """
    out: dict[int, dict[str, Any]] = {}
    current_src: dict[str, Any] | None = None
    current_inlined_chain: list[dict[str, Any]] = []
    current_ptx_line: int | None = None
    pending_src_chain: list[dict[str, Any]] = []

    for lineno, line in enumerate(sass_text.split("\n"), start=1):
        stripped = line.strip()
        if stripped.startswith(".section"):
            current_src = None
            current_inlined_chain = []
            current_ptx_line = None
            pending_src_chain = []
            continue

        m = _NVDISASM_FILE_RE.match(line)
        if m:
            fpath = m.group("file")
            fline = int(m.group("line"))
            if fpath == ".nv_debug_ptx_txt" or fpath.endswith(".nv_debug_ptx_txt"):
                current_ptx_line = fline
            else:
                pending_src_chain.append({"file": fpath, "line": fline})
                for inl in _NVDISASM_INLINED_RE.finditer(m.group("rest")):
                    pending_src_chain.append(
                        {"file": inl.group("file"), "line": int(inl.group("line"))}
                    )
            continue

        if stripped.startswith("//##"):
            target_chain = pending_src_chain if pending_src_chain else None
            for inl in _NVDISASM_INLINED_RE.finditer(line):
                entry = {"file": inl.group("file"), "line": int(inl.group("line"))}
                if target_chain is not None:
                    target_chain.append(entry)
                elif current_src is not None:
                    current_inlined_chain.append(entry)
            continue

        if _SASS_INSN_RE.match(line):
            if pending_src_chain:
                current_src = pending_src_chain[0]
                current_inlined_chain = pending_src_chain[1:]
                pending_src_chain = []
            if current_src is not None:
                out[lineno] = {
                    "file": current_src["file"],
                    "line": current_src["line"],
                    "inlined_chain": [dict(entry) for entry in current_inlined_chain],
                    "ptx_line": current_ptx_line,
                }
            elif current_ptx_line is not None:
                out[lineno] = {
                    "file": "",
                    "line": 0,
                    "inlined_chain": [],
                    "ptx_line": current_ptx_line,
                }

    return out


# --------------------------------------------------------------------------
# MLIR / TileIR
# --------------------------------------------------------------------------


def _find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Index of matching `close_ch` for `open_ch` at `open_idx`, or -1."""
    depth = 0
    in_str = False
    escaped = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split `text` on `sep` only at delimiter depth 0 and outside quotes."""
    parts: list[str] = []
    paren = bracket = angle = 0
    in_str = False
    escaped = False
    start = 0
    i = 0
    n = len(text)
    sep_len = len(sep)
    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        elif (
            paren == 0
            and bracket == 0
            and angle == 0
            and text.startswith(sep, i)
        ):
            parts.append(text[start:i])
            i += sep_len
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts


def parse_mlir_locations(mlir_text: str) -> list[dict[str, Any] | None]:
    """Resolve MLIR / TileIR location tables and inline ``loc(...)`` markers.

    Handles ``#loc = loc("path":line:col)``, ``loc(fused[...])``,
    ``loc(callsite(callee at caller))``, named ``loc("name"(...))``,
    ``#cuda_tile.di_loc<#locN in #di_subprogram>``, and inline
    ``loc("path":line:col)``.

    Returns a 0-indexed list (one entry per 1-based line of `mlir_text`) where
    each entry is ``{"file": str, "line": int, "col": int, "inlined_chain": [...]}``
    or ``None``.
    """
    table: dict[str, str] = {}
    lines = mlir_text.split("\n")
    for line in lines:
        m = _MLIR_LOC_DEF_RE.match(line)
        if m:
            table[m.group("id")] = m.group("rhs")

    cache: dict[str, dict[str, Any] | None] = {}

    def _clone(loc: dict[str, Any] | None) -> dict[str, Any] | None:
        if loc is None:
            return None
        return {
            "file": loc["file"],
            "line": loc["line"],
            "col": loc["col"],
            "inlined_chain": [dict(entry) for entry in loc["inlined_chain"]],
        }

    def resolve(expr: str, seen: frozenset[str]) -> dict[str, Any] | None:
        s = expr.strip()
        if not s or s == "unknown":
            return None

        if s.startswith("#loc") and re.fullmatch(r"#loc\w*", s):
            if s in seen or s not in table:
                return None
            if not seen and s in cache:
                return _clone(cache[s])
            res = resolve(table[s], seen | {s})
            if not seen:
                cache[s] = res
            return _clone(res)

        dm = _MLIR_CUDA_TILE_DILOC_RE.match(s)
        if dm:
            return resolve(dm.group("ref"), seen)

        if s.startswith("loc(") and _find_matching_delim(s, 3, "(", ")") == len(s) - 1:
            return resolve(s[4:-1], seen)

        fm = _MLIR_FILE_LOC_RE.match(s)
        if fm:
            return {
                "file": fm.group("file"),
                "line": int(fm.group("line")),
                "col": int(fm.group("col")),
                "inlined_chain": [],
            }

        if s.startswith("callsite("):
            end = _find_matching_delim(s, 8, "(", ")")
            if end == len(s) - 1:
                body = s[9:end]
                parts = _split_top_level(body, " at ")
                if len(parts) >= 2:
                    callee = resolve(parts[0], seen)
                    caller = resolve(" at ".join(parts[1:]), seen)
                    if callee is None:
                        return caller
                    if caller is None:
                        return callee
                    chain = (
                        [dict(entry) for entry in callee["inlined_chain"]]
                        + [{"file": caller["file"], "line": caller["line"], "col": caller["col"]}]
                        + [dict(entry) for entry in caller["inlined_chain"]]
                    )
                    return {
                        "file": callee["file"],
                        "line": callee["line"],
                        "col": callee["col"],
                        "inlined_chain": chain,
                    }
            return None

        if s.startswith("fused"):
            rest = s[5:].lstrip()
            if rest.startswith("<"):
                gend = _find_matching_delim(rest, 0, "<", ">")
                if gend != -1:
                    rest = rest[gend + 1 :].lstrip()
            if rest.startswith("["):
                bend = _find_matching_delim(rest, 0, "[", "]")
                if bend == len(rest) - 1:
                    for item in _split_top_level(rest[1:bend], ","):
                        res = resolve(item, seen)
                        if res is not None:
                            return res
            return None

        nm = _MLIR_NAMED_LOC_RE.match(s)
        if nm:
            return resolve(nm.group("inner"), seen)

        return None

    out: list[dict[str, Any] | None] = []
    for line in lines:
        if _MLIR_DEF_LINE_RE.match(line) or "loc(" not in line:
            out.append(None)
            continue
        # Trailing `loc(...)` on an MLIR op line carries the op's own location.
        # Scan backward for the last valid balanced `loc(...)`.
        loc_expr: str | None = None
        for m in reversed(list(_MLIR_LOC_START_RE.finditer(line))):
            open_paren = m.end() - 1
            close_paren = _find_matching_delim(line, open_paren, "(", ")")
            if close_paren == -1:
                continue
            loc_expr = line[m.start() : close_paren + 1]
            break
        out.append(resolve(loc_expr, frozenset()) if loc_expr else None)
    return out


# --------------------------------------------------------------------------
# The source index
# --------------------------------------------------------------------------


@dataclass
class SourceFile:
    """One source file referenced by the debug info."""

    path: str  # as spelled in the debug info
    name: str  # basename, for the picker
    artifact: str = ""  # filename of the copy in <run>/sources/, if any
    lines: int = 0
    missing: str = ""  # why it could not be copied, if it could not
    regions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"path": self.path, "name": self.name, "lines": self.lines}
        if self.artifact:
            d["artifact"] = self.artifact
        if self.missing:
            d["missing"] = self.missing
        if self.regions:
            d["regions"] = self.regions
        return d


@dataclass
class SourceIndex:
    """Everything the viewer's Source tab needs."""

    files: list[SourceFile] = field(default_factory=list)
    #: "<path>:<line>" -> machine instructions attributed to it
    asm_counts: dict[str, int] = field(default_factory=dict)
    #: named source regions parsed from indexed source files
    regions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "files": [f.to_dict() for f in self.files],
            "asm_counts": self.asm_counts,
        }
        if self.regions:
            d["regions"] = self.regions
        return d


def _artifact_name(path: str) -> str:
    """A flat, collision-free filename for a copy of `path`."""
    digest = hashlib.sha1(path.encode()).hexdigest()[:8]
    return f"{digest}_{Path(path).name}"


#: per source line, how many IR / asm lines to keep in the correlation index
MAX_CORRELATED_LINES = 200


def _build_nvidia_correlation(
    *,
    ptx_text: str,
    sass_text: str,
    mlir_text: str,
    mlir_ext: str,
    mlir_label: str,
    base_dir: Path | str | None,
    cap: int,
) -> dict[str, Any]:
    """Build multi-pane correlation for NVIDIA PTX+SASS or MLIR/TileIR+SASS."""
    def canon(p: str) -> str:
        return canonical_path(p, base_dir)

    if ptx_text:
        mid_ext = "ptx"
        mid_label = "PTX"
    elif mlir_text:
        mid_ext = mlir_ext
        mid_label = mlir_label
    else:
        mid_ext = ""
        mid_label = ""

    panes: list[dict[str, str]] = [{"ext": "src", "label": "Source"}]
    if mid_ext:
        panes.append({"ext": mid_ext, "label": mid_label})
    panes.append({"ext": "sass", "label": "SASS"})

    out: dict[str, dict[str, Any]] = {}

    def bucket(key: str) -> dict[str, Any]:
        entry = out.get(key)
        if entry is None:
            entry = {"sass": [], "sass_total": 0}
            if mid_ext:
                entry[mid_ext] = []
                entry[f"{mid_ext}_total"] = 0
            out[key] = entry
        return entry

    keys: list[str] = []
    key_id: dict[str, int] = {}

    def intern(key: str) -> int:
        i = key_id.get(key)
        if i is None:
            i = key_id[key] = len(keys)
            keys.append(key)
        return i

    mid_index: dict[int, int] = {}
    sass_index: dict[int, int] = {}
    ptx_to_sass: dict[str, list[int]] = {}
    sass_to_ptx: dict[str, int] = {}

    if ptx_text:
        ptx_lines = ptx_text.split("\n")
        for n, (line, key) in enumerate(
            zip(ptx_lines, annotate_ptx_lines(ptx_text)), start=1
        ):
            if not key:
                continue
            path, _, ln = key.rpartition(":")
            if not path or path == "-":
                continue
            ckey = f"{canon(path)}:{ln}"
            mid_index[n] = intern(ckey)
            b = bucket(ckey)
            b["ptx_total"] += 1
            if len(b["ptx"]) < cap:
                b["ptx"].append([n, line.strip()])
    elif mlir_text:
        mlir_lines = mlir_text.split("\n")
        for n, (line, loc) in enumerate(
            zip(mlir_lines, parse_mlir_locations(mlir_text)), start=1
        ):
            if not loc or not loc["file"] or loc["file"] == "-":
                continue
            primary = f"{canon(loc['file'])}:{loc['line']}"
            mid_index[n] = intern(primary)
            targets = [primary]
            for anc in loc.get("inlined_chain", ()):
                if anc["file"] and anc["file"] != "-" and anc["line"] > 0:
                    akey = f"{canon(anc['file'])}:{anc['line']}"
                    if akey not in targets:
                        targets.append(akey)
            for tkey in targets:
                b = bucket(tkey)
                b[f"{mid_ext}_total"] += 1
                if len(b[mid_ext]) < cap:
                    b[mid_ext].append([n, line.strip()])

    sass_lines = sass_text.split("\n")
    sass_locs = parse_nvdisasm_locations(sass_text)
    for n, loc in sorted(sass_locs.items()):
        ptx_ln = loc.get("ptx_line")
        if ptx_ln is not None:
            sass_to_ptx[str(n)] = ptx_ln
            ptx_to_sass.setdefault(str(ptx_ln), []).append(n)
        if not loc["file"] or loc["file"] == "-" or loc["line"] <= 0:
            continue
        primary = f"{canon(loc['file'])}:{loc['line']}"
        sass_index[n] = intern(primary)
        targets = [primary]
        for anc in loc.get("inlined_chain", ()):
            if anc["file"] and anc["file"] != "-" and anc["line"] > 0:
                akey = f"{canon(anc['file'])}:{anc['line']}"
                if akey not in targets:
                    targets.append(akey)
        text = sass_lines[n - 1].strip() if 0 < n <= len(sass_lines) else ""
        for tkey in targets:
            b = bucket(tkey)
            b["sass_total"] += 1
            if len(b["sass"]) < cap:
                b["sass"].append([n, text])

    result: dict[str, Any] = {
        "cap": cap,
        "panes": panes,
        "map": out,
        "keys": keys,
        "sass_index": sass_index,
    }
    if ptx_text:
        result["ptx_index"] = mid_index
        result["ptx_to_sass"] = ptx_to_sass
        result["sass_to_ptx"] = sass_to_ptx
    elif mlir_text:
        result[f"{mid_ext}_index"] = mid_index
    else:
        result["ptx_to_sass"] = ptx_to_sass
        result["sass_to_ptx"] = sass_to_ptx
    return result


def build_correlation(
    ir_text: str = "",
    asm_text: str = "",
    base_dir: Path | str | None = None,
    cap: int = MAX_CORRELATED_LINES,
    ptx_text: str = "",
    sass_text: str = "",
    mlir_text: str = "",
    mlir_ext: str = "tileir",
    mlir_label: str = "TileIR",
) -> dict[str, Any]:
    """Map each source line to the IR and assembly lines generated from it.

    This is the Nsight Compute source/SASS correlation: pick a line of the
    kernel, see exactly what the compiler made of it at each level.

    The result carries the *text* of the matched lines, not just their numbers,
    because the artifacts it comes from are far too large to ship to a browser
    (28 MB of IR and 36 MB of assembly for one templated conv kernel).  Keeping
    at most `cap` lines per source line per level bounds the index while
    preserving the shape of what was generated; `ll_total`/`s_total` record how
    many there really were.
    """
    if sass_text or ptx_text:
        return _build_nvidia_correlation(
            ptx_text=ptx_text,
            sass_text=sass_text,
            mlir_text=mlir_text,
            mlir_ext=mlir_ext,
            mlir_label=mlir_label,
            base_dir=base_dir,
            cap=cap,
        )

    def canon(p: str) -> str:
        return canonical_path(p, base_dir)

    out: dict[str, dict[str, Any]] = {}

    def bucket(key: str) -> dict[str, Any]:
        return out.setdefault(key, {"ll": [], "s": [], "ll_total": 0, "s_total": 0})

    # Reverse indices for multi-directional navigation: given a generated line,
    # which source line it came from.  Source keys are interned into `keys` so
    # the maps carry a small integer per line rather than a repeated ~60-char
    # path.  From these three tables the viewer derives all six directions
    # (src<->ll, src<->s, ll<->s): everything is anchored on the source line.
    keys: list[str] = []
    key_id: dict[str, int] = {}

    def intern(key: str) -> int:
        i = key_id.get(key)
        if i is None:
            i = key_id[key] = len(keys)
            keys.append(key)
        return i

    ll_index: dict[int, int] = {}  # ir line number -> keys[] index
    s_index: dict[int, int] = {}   # asm line number -> keys[] index

    # Bridge for the assembly side: with -gline-tables-only a `.loc` on inlined
    # code names only the *callee* (innermost) line, so the call site would map
    # to no machine code.  The IR still carries the full `inlinedAt` chain, so
    # here we learn, per callee "file:line", which caller "file:line"s it was
    # inlined into, and later fan each instruction out to those call sites too.
    inline_parents: dict[str, set[str]] = {}

    if ir_text:
        locs = parse_ir_locations(ir_text)
        for loc in locs.values():
            if loc["inlined_at"] is None or not loc["file"]:
                continue
            child = f"{canon(loc['file'])}:{loc['line']}"
            lid = loc["inlined_at"]
            seen: set[int] = set()
            while lid is not None and lid not in seen and lid in locs:
                seen.add(lid)
                anc = locs[lid]
                if anc["file"]:
                    inline_parents.setdefault(child, set()).add(
                        f"{canon(anc['file'])}:{anc['line']}"
                    )
                lid = anc.get("inlined_at")
        for n, line in enumerate(ir_text.split("\n"), start=1):
            m = _DBG_REF_RE.search(line)
            if not m:
                continue
            # Attribute the instruction to its own source line *and* to every
            # call site it was inlined through (the `inlinedAt` chain).  Without
            # this a call site shows nothing: at -O3 the callee is inlined and
            # all of its code is stamped with the callee's innermost line, so
            # clicking the `foo(...)` line in the caller would find no IR.
            lid: int | None = int(m.group("id"))
            seen: set[int] = set()
            innermost = True
            while lid is not None and lid not in seen and lid in locs:
                seen.add(lid)
                loc = locs[lid]
                if loc["file"]:
                    key = f"{canon(loc['file'])}:{loc['line']}"
                    b = bucket(key)
                    b["ll_total"] += 1
                    if len(b["ll"]) < cap:
                        b["ll"].append([n, line.strip()])
                    # reverse: this IR line's own (innermost) source location
                    if innermost:
                        ll_index[n] = intern(key)
                        innermost = False
                lid = loc.get("inlined_at")

    if asm_text:
        for n, (line, key) in enumerate(
            zip(asm_text.split("\n"), annotate_asm_lines(asm_text)), start=1
        ):
            if not key:
                continue
            path, _, ln = key.rpartition(":")
            callee = f"{canon(path)}:{ln}"
            # reverse: this instruction's own (innermost) source location
            s_index[n] = intern(callee)
            # the instruction's own (innermost) line, plus every call site it
            # was inlined into so a `foo(...)` line shows the code foo became
            for tkey in (callee, *inline_parents.get(callee, ())):
                b = bucket(tkey)
                b["s_total"] += 1
                if len(b["s"]) < cap:
                    b["s"].append([n, line.strip()])

    return {
        "cap": cap,
        "map": out,
        "keys": keys,
        "ll_index": ll_index,
        "s_index": s_index,
    }


def canonical_path(path: str, base: Path | str | None = None) -> str:
    """Normalise `path` so the same file is never indexed twice.

    A single compile emits both ``.file 0 "/tmp/d" "/tmp/d/k.hip.cpp"`` and
    ``.file 2 "k.hip.cpp"`` for the same translation unit.  Left alone, the
    relative spelling becomes a second, textless entry that soaks up all the
    instruction counts - splitting the correlation in half.
    """
    p = Path(path)
    if not p.is_absolute() and base is not None:
        p = Path(base) / p
    return str(Path(os.path.normpath(str(p))))


def build_source_index(
    ir_text: str = "",
    asm_text: str = "",
    out_dir: Path | str | None = None,
    search_roots: list[Path] | None = None,
    base_dir: Path | str | None = None,
    ptx_text: str = "",
    sass_text: str = "",
    mlir_text: str = "",
) -> SourceIndex:
    """Index the source files behind IR / assembly / PTX / SASS / MLIR, copying them out.

    Copying matters: a run directory is meant to stay meaningful after the
    working tree moves on, and the viewer must not depend on reading arbitrary
    paths off the host it is served from.  `base_dir` is the compile directory,
    used to resolve the relative paths the compiler emits (`canonical_path`).
    """
    index = SourceIndex()

    def canon(p: str) -> str:
        return canonical_path(p, base_dir)

    sass_locs = parse_nvdisasm_locations(sass_text) if sass_text else {}

    counts: dict[str, int] = {}
    if asm_text:
        for key, n in count_asm_lines(asm_text).items():
            path, _, line = key.rpartition(":")
            merged = f"{canon(path)}:{line}"
            counts[merged] = counts.get(merged, 0) + n
    elif sass_locs:
        for loc in sass_locs.values():
            if loc["file"] and loc["file"] != "-" and loc["line"] > 0:
                merged = f"{canon(loc['file'])}:{loc['line']}"
                counts[merged] = counts.get(merged, 0) + 1
    index.asm_counts = counts

    paths: set[str] = {loc["file"] for loc in parse_ir_locations(ir_text).values() if loc["file"]}
    paths |= set(parse_asm_file_table(asm_text).values())
    if ptx_text:
        paths |= set(parse_ptx_file_table(ptx_text).values())
    if sass_locs:
        for loc in sass_locs.values():
            if loc["file"]:
                paths.add(loc["file"])
            for anc in loc.get("inlined_chain", ()):
                if anc["file"]:
                    paths.add(anc["file"])
    if mlir_text:
        for loc in parse_mlir_locations(mlir_text):
            if not loc:
                continue
            if loc["file"]:
                paths.add(loc["file"])
            for anc in loc.get("inlined_chain", ()):
                if anc["file"]:
                    paths.add(anc["file"])
    paths = {canon(p) for p in paths if p and p != "-"}
    paths |= {k.rsplit(":", 1)[0] for k in index.asm_counts}
    paths.discard("")
    paths.discard("-")

    sources_dir = Path(out_dir) / "sources" if out_dir else None
    for path in sorted(paths):
        entry = SourceFile(path=path, name=Path(path).name)
        resolved = _resolve(path, search_roots or [])
        if resolved is None:
            entry.missing = "not found on this host"
        elif resolved.stat().st_size > MAX_SOURCE_BYTES:
            entry.missing = f"larger than {MAX_SOURCE_BYTES // 1024} KB"
        else:
            text = resolved.read_text(errors="replace")
            entry.lines = text.count("\n") + 1
            file_regions = parse_source_regions(text, path=path)
            if file_regions:
                entry.regions = file_regions
                index.regions.extend(file_regions)
            if sources_dir is not None:
                sources_dir.mkdir(parents=True, exist_ok=True)
                entry.artifact = _artifact_name(path)
                (sources_dir / entry.artifact).write_text(text)
        index.files.append(entry)
    return index


def _resolve(path: str, roots: list[Path]) -> Path | None:
    """Find `path` on disk, trying `roots` when the recorded path is stale."""
    p = Path(path)
    if p.is_file():
        return p
    for root in roots:
        for cand in (Path(root) / path.lstrip("/"), Path(root) / p.name):
            if cand.is_file():
                return cand
    return None


__all__ = [
    "MAX_SOURCE_BYTES",
    "SourceFile",
    "SourceIndex",
    "annotate_asm_lines",
    "annotate_ir_lines",
    "annotate_mir_lines",
    "annotate_ptx_lines",
    "build_correlation",
    "build_source_index",
    "canonical_path",
    "count_asm_lines",
    "parse_asm_file_table",
    "parse_ir_locations",
    "parse_mir_location",
    "parse_mlir_locations",
    "parse_nvdisasm_locations",
    "parse_ptx_file_table",
    "parse_source_regions",
]
