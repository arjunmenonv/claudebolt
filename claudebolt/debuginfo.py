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

    def to_dict(self) -> dict[str, Any]:
        d = {"path": self.path, "name": self.name, "lines": self.lines}
        if self.artifact:
            d["artifact"] = self.artifact
        if self.missing:
            d["missing"] = self.missing
        return d


@dataclass
class SourceIndex:
    """Everything the viewer's Source tab needs."""

    files: list[SourceFile] = field(default_factory=list)
    #: "<path>:<line>" -> machine instructions attributed to it
    asm_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": [f.to_dict() for f in self.files],
            "asm_counts": self.asm_counts,
        }


def _artifact_name(path: str) -> str:
    """A flat, collision-free filename for a copy of `path`."""
    digest = hashlib.sha1(path.encode()).hexdigest()[:8]
    return f"{digest}_{Path(path).name}"


#: per source line, how many IR / asm lines to keep in the correlation index
MAX_CORRELATED_LINES = 200


def build_correlation(
    ir_text: str = "",
    asm_text: str = "",
    base_dir: Path | str | None = None,
    cap: int = MAX_CORRELATED_LINES,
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
) -> SourceIndex:
    """Index the source files behind `ir_text` / `asm_text`, copying them out.

    Copying matters: a run directory is meant to stay meaningful after the
    working tree moves on, and the viewer must not depend on reading arbitrary
    paths off the host it is served from.  `base_dir` is the compile directory,
    used to resolve the relative paths the compiler emits (`canonical_path`).
    """
    index = SourceIndex()

    def canon(p: str) -> str:
        return canonical_path(p, base_dir)

    counts: dict[str, int] = {}
    for key, n in (count_asm_lines(asm_text) if asm_text else {}).items():
        path, _, line = key.rpartition(":")
        merged = f"{canon(path)}:{line}"
        counts[merged] = counts.get(merged, 0) + n
    index.asm_counts = counts

    paths: set[str] = {loc["file"] for loc in parse_ir_locations(ir_text).values() if loc["file"]}
    paths |= set(parse_asm_file_table(asm_text).values())
    paths = {canon(p) for p in paths if p}
    paths |= {k.rsplit(":", 1)[0] for k in index.asm_counts}
    paths.discard("")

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
    "build_source_index",
    "canonical_path",
    "count_asm_lines",
    "parse_asm_file_table",
    "parse_ir_locations",
    "parse_mir_location",
]
