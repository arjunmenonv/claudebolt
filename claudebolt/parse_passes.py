"""Split a raw per-pass compiler dump into one file per pass.

Supports two marker dialects:

``llvm``  (``-mllvm -print-after-all``), three concrete spellings seen in a
          real ``hipcc`` device compile::

              ; *** IR Dump After AnnotationsPass on [module] ***
              *** IR Dump After Expand fp (expand-fp) *** (function: tiny_add)
              # *** IR Dump After SI Memory Legalizer (si-memory-legalizer) ***:

          The ``#`` spelling is a machine-function pass, i.e. MIR rather than
          LLVM IR — that distinction becomes the ``mir`` IR level.

``mlir``  (Triton / MLIR ``--mlir-print-ir-before-all``)::

              // -----// IR Dump Before Inliner (inline) //----- //

The output contract (consumed by ``viewer.py``) is a directory of
``NNN_<level>_<Pass>.<ext>`` files, each carrying a ``// Pass:`` header, plus
an ordered ``COMPILER_PASSES.txt`` table.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path

from . import pipeline as pipeline_mod
from .backends.base import ClaudeboltError

# --------------------------------------------------------------------------
# Marker regexes
# --------------------------------------------------------------------------

# One regex covers all three LLVM spellings; the optional leading comment
# character is what distinguishes a machine-function (MIR) dump from an
# LLVM-IR dump.  Anything after the closing ``***`` is either a
# ``(function: X)`` scope note or the first line of the IR itself (LLVM does
# occasionally run them together on one line).
_LLVM_MARKER_RE = re.compile(
    r"^\s*(?P<cmt>[#;])?\s*\*\*\*\s*IR Dump\s+(?P<phase>Before|After)\s+"
    r"(?P<body>.+?)\s*\*\*\*(?P<rest>.*)$"
)

_SCOPE_NOTE_RE = re.compile(r"^\s*\((?:function|loop|module|scc):\s*(?P<scope>[^)]*)\)\s*:?")

# MLIR:
#   // -----// IR Dump Before Inliner (inline) //----- //
_MLIR_RE = re.compile(
    r"^//\s*-+//\s*IR Dump\s+(?P<phase>Before|After)\s+(?P<name>.+?)\s*//-+\s*//$"
)

# Newer MLIR appends the operation the pass ran on, which Triton always emits:
#   ... Canonicalizer (canonicalize) ('tt.func' operation: @add_kernel) ...
# Left in the name it would leak into every filename and defeat pass-name
# matching, so it is peeled off into `scope`.
_MLIR_SCOPE_RE = re.compile(r"\s*\('(?P<op>[^']+)'\s+operation(?::\s*(?P<sym>[^)]+))?\)$")

#: name -> the tail "(pass-arg)" that legacy LLVM appends
_ARG_SUFFIX_RE = re.compile(r"^(?P<name>.*?)\s*\((?P<arg>[\w.\-]+)\)$")


@dataclass
class PassEntry:
    """One ``IR Dump`` block."""

    phase: str  # "Before" | "After"
    name: str  # human-readable pass name
    scope: str = ""  # "[module]" / function name / ""
    level: str = "llvm"  # IR level, e.g. "llvm" / "mir" / "ttgir"
    #: which marker dialect this came from, "llvm" or "mlir".  Unlike `level`,
    #: a backend's `level_classifier` never rewrites it, so Before/After pairing
    #: can still tell the two halves of a mixed dump apart.
    dialect: str = "llvm"
    content: str = ""
    arg: str = ""  # the "(pass-arg)" spelling, when present
    order: int = 0  # 1-based position in the emitted list
    changed: bool = True  # did this pass modify the IR?
    filename: str = ""
    pipeline: str = ""  # see pipeline.py: frontend/middle/target-ir/isel/codegen


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def sanitize_filename(name: str) -> str:
    """Turn a pass name into a safe, short filename component."""
    name = re.sub(r"[{}()\[\]]", "", name)
    name = re.sub(r"[^A-Za-z0-9_\-]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:80] or "pass"


def _split_arg(name: str) -> tuple[str, str]:
    m = _ARG_SUFFIX_RE.match(name)
    if m:
        return m.group("name").strip(), m.group("arg")
    return name.strip(), ""


def _match_mlir(line: str) -> tuple[PassEntry, str] | None:
    """Parse an MLIR marker line into a fresh `PassEntry`.

    Returns ``(entry, "")`` or ``None`` if `line` is not a marker.  MLIR keeps
    the marker on its own line, so there is never trailing IR to hand back.
    """
    m = _MLIR_RE.match(line)
    if m is None:
        return None

    body = m.group("name").strip()
    scope = ""
    note = _MLIR_SCOPE_RE.search(body)
    if note:
        body = body[: note.start()].strip()
        scope = (note.group("sym") or note.group("op") or "").strip()
    name, arg = _split_arg(body)
    entry = PassEntry(
        phase=m.group("phase"), name=name, arg=arg, scope=scope, level="mlir", dialect="mlir"
    )
    return entry, ""


def _match_llvm(line: str) -> tuple[PassEntry, str] | None:
    """Parse an LLVM marker line into a fresh `PassEntry` plus any trailing IR.

    Returns ``(entry, leftover_ir_text)`` or ``None`` if `line` is not a marker.
    """
    if "IR Dump" not in line or "***" not in line:
        return None
    m = _LLVM_MARKER_RE.match(line)
    if m is None:
        return None

    body = m.group("body").strip()
    scope = ""
    if " on " in body:
        body, scope = body.rsplit(" on ", 1)
        scope = scope.strip()
    name, arg = _split_arg(body)

    rest = m.group("rest")
    note = _SCOPE_NOTE_RE.match(rest)
    if note:
        scope = scope or note.group("scope").strip()
        rest = rest[note.end() :]
    rest = rest.lstrip(":")

    entry = PassEntry(
        phase=m.group("phase"),
        name=name,
        arg=arg,
        scope=scope,
        level="mir" if m.group("cmt") == "#" else "llvm",
        dialect="llvm",
    )
    return entry, rest if rest.strip() else ""


def detect_format(text: str) -> str:
    """Guess the marker dialect of a raw dump.

    Returns ``"mixed"`` when both dialects appear, which is what a Triton run
    produces: an MLIR pipeline down to the LLVM dialect, then LLVM's own
    pipeline on the way to machine code.
    """
    seen_mlir = seen_llvm = False
    for line in text.split("\n"):
        if not seen_mlir and _MLIR_RE.match(line):
            seen_mlir = True
        elif not seen_llvm and _match_llvm(line) is not None:
            seen_llvm = True
        if seen_mlir and seen_llvm:
            return "mixed"
    if seen_mlir:
        return "mlir"
    if seen_llvm:
        return "llvm"
    raise ClaudeboltError(
        "no IR dump markers found; expected '*** IR Dump After ... ***' (LLVM) "
        "or '// -----// IR Dump Before ... //----- //' (MLIR)"
    )


def classify_level(marker_level: str, content: str, fmt: str) -> str:
    """Refine the IR level using the dump body."""
    if fmt not in ("llvm", "mixed") or marker_level == "mlir":
        return marker_level
    head = content[:4000]
    if re.search(r"^\s*(body:|bb\.\d|---\s*\|)", head, re.M) or "MachineFunctionProperties" in head:
        return "mir"
    if re.search(r"^\s*(define|declare|target datalayout|; ModuleID)", head, re.M):
        return "llvm"
    return marker_level


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def parse_dump(text: str, fmt: str = "auto") -> list[PassEntry]:
    """Split `text` into `PassEntry` blocks, in source order.

    Raises `ClaudeboltError` on an empty or marker-less dump.
    """
    if not text or not text.strip():
        raise ClaudeboltError("IR dump is empty; did the compile actually run?")

    if fmt == "auto":
        fmt = detect_format(text)
    if fmt not in ("llvm", "mlir", "mixed"):
        raise ClaudeboltError(
            f"unknown pass-dump format {fmt!r} (expected 'llvm', 'mlir' or 'mixed')"
        )

    entries: list[PassEntry] = []
    cur: PassEntry | None = None
    buf: list[str] = []

    for line in text.split("\n"):
        if fmt == "llvm":
            hit = _match_llvm(line)
        elif fmt == "mlir":
            hit = _match_mlir(line)
        else:
            # The two dialects are unambiguous - one marker starts with `//`,
            # the other with `***` - so a single stream can carry both.  Triton
            # emits exactly that: an MLIR pipeline followed by LLVM's.
            hit = _match_mlir(line) or _match_llvm(line)

        if hit is None:
            if cur is not None:
                buf.append(line)
            continue

        entry, leftover = hit
        if cur is not None:
            cur.content = "\n".join(buf).strip("\n")
            entries.append(cur)
        cur = entry
        buf = [leftover] if leftover else []

    if cur is not None:
        cur.content = "\n".join(buf).strip("\n")
        entries.append(cur)

    if not entries:
        raise ClaudeboltError(
            "IR dump contained no recognisable pass markers "
            f"(format={fmt!r}); the dump may be truncated"
        )

    for e in entries:
        e.level = classify_level(e.level, e.content, fmt)
    return entries


#: an LLVM metadata definition line, e.g. ``!42 = !DILocation(line: 7, ...)``
_MD_DEF_RE = re.compile(r"^(?P<id>![0-9]+) = (?P<body>.*)$")

#: a metadata reference anywhere in a line
_MD_REF_RE = re.compile(r"![0-9]+")


def collect_metadata_closure(lines: list[str], kept: list[str]) -> list[str]:
    """Metadata definitions from `lines` reachable from the text in `kept`.

    A module-scope dump filtered down to one function loses the ``!N = !DI...``
    table at the bottom, which would leave every ``!dbg !N`` in the body
    dangling and the source view with nothing to resolve.  Walking the
    references keeps each pass file self-contained without carrying the whole
    module's metadata (144 kernel instantiations' worth, for the conv kernel).
    """
    defs: dict[str, str] = {}
    for ln in lines:
        m = _MD_DEF_RE.match(ln)
        if m:
            defs.setdefault(m.group("id"), ln)

    seen: set[str] = set()
    queue = [ref for ln in kept for ref in _MD_REF_RE.findall(ln)]
    while queue:
        ref = queue.pop()
        if ref in seen or ref not in defs:
            continue
        seen.add(ref)
        queue += _MD_REF_RE.findall(defs[ref])

    return [defs[r] for r in sorted(seen, key=lambda s: int(s[1:]))]


def filter_module_to_function(text: str, func: str) -> str:
    """Retain only `func`'s definition from a module-scope LLVM IR dump.

    Module header lines (``; ModuleID``, ``source_filename``, ``target ...``)
    are kept so the result still reads as IR, as is the metadata the body
    references (see `collect_metadata_closure`).  If `func` is not defined in
    `text`, the input is returned unchanged.
    """
    lines = text.split("\n")
    header = [
        ln
        for ln in lines[:12]
        if ln.startswith(("; ModuleID", "source_filename", "target datalayout", "target triple"))
    ]

    out: list[str] = []
    depth = 0
    capturing = False
    define_re = re.compile(r"^define\b.*[@\"]" + re.escape(func) + r"[\"(]")
    for ln in lines:
        if not capturing:
            if define_re.match(ln):
                capturing = True
                depth = ln.count("{") - ln.count("}")
                out.append(ln)
                if depth <= 0:
                    capturing = False
            continue
        out.append(ln)
        depth += ln.count("{") - ln.count("}")
        if depth <= 0:
            capturing = False
            out.append("")

    if not out:
        return text
    md = collect_metadata_closure(lines, out)
    return "\n".join(
        header + ([""] if header else []) + out + ([""] + md if md else [])
    ).strip("\n")


def build_pass_list(entries: list[PassEntry], filter_func: str | None = None) -> list[PassEntry]:
    """Turn raw markers into the ordered, change-annotated list to emit.

    * If the dump contains ``After`` markers, those are the emitted passes and
      each is compared against the matching ``Before`` block when present,
      otherwise against the previously emitted block.
    * If the dump is ``Before``-only (MLIR's default), entry *i*'s IR *after*
      pass *i* is entry *i+1*'s ``Before`` block — the Triton prototype's rule.
    """
    if filter_func:
        for e in entries:
            if e.level == "llvm":
                e.content = filter_module_to_function(e.content, filter_func)

    # A Triton dump carries both dialects, and they disagree about markers:
    # MLIR prints Before-only, LLVM prints After.  Deciding that globally would
    # make the LLVM half's `After` markers suppress the whole MLIR half, so each
    # contiguous run of one dialect is paired on its own terms.
    emitted: list[PassEntry] = []
    for run in _dialect_runs(entries):
        emitted.extend(_pair_blocks(run))

    for i, e in enumerate(emitted, start=1):
        e.order = i
        e.pipeline = pipeline_mod.classify(e.name, e.level, e.arg)
    return emitted


def _dialect_runs(entries: list[PassEntry]) -> list[list[PassEntry]]:
    """Split `entries` into maximal runs of the same marker dialect."""
    runs: list[list[PassEntry]] = []
    for e in entries:
        if not runs or runs[-1][0].dialect != e.dialect:
            runs.append([])
        runs[-1].append(e)
    return runs


def _pair_blocks(entries: list[PassEntry]) -> list[PassEntry]:
    """Pair Before/After markers within one dialect; see `build_pass_list`."""
    has_after = any(e.phase == "After" for e in entries)
    emitted: list[PassEntry] = []

    if has_after:
        pending_before: PassEntry | None = None
        prev_content: str | None = None
        for e in entries:
            if e.phase == "Before":
                pending_before = e
                continue
            baseline = prev_content
            if pending_before is not None and pending_before.name == e.name:
                baseline = pending_before.content
            e.changed = baseline is None or baseline != e.content
            prev_content = e.content
            pending_before = None
            emitted.append(e)
    else:
        befores = [e for e in entries if e.phase == "Before"]
        for i, e in enumerate(befores):
            after = befores[i + 1].content if i + 1 < len(befores) else e.content
            e.changed = e.content != after
            e.content = after
            e.phase = "After"
            emitted.append(e)

    return emitted


# --------------------------------------------------------------------------
# Writing the artifact layout
# --------------------------------------------------------------------------

DEFAULT_LEVEL_EXT = {
    "llvm": "ll",
    "mir": "mir",
    "mlir": "mlir",
    "ttir": "mlir",
    "cutile": "cutile",
    "cute": "mlir",
    "cute_nvgpu": "mlir",
    "ttgir": "mlir",
    "tileir": "mlir",
    "nv_tileaa": "mlir",
    "nv_tileas": "mlir",
    "nvvm": "mlir",
    "llir": "mlir",
}

_HEADER_SEP = "// " + "=" * 70


def pass_filename(entry: PassEntry, level_ext: dict[str, str] | None = None) -> str:
    ext = (level_ext or {}).get(entry.level) or DEFAULT_LEVEL_EXT.get(entry.level, "txt")
    return f"{entry.order:03d}_{entry.level}_{sanitize_filename(entry.name)}.{ext}"


def write_pass_files(
    entries: list[PassEntry],
    out_dir: Path | str,
    level_ext: dict[str, str] | None = None,
    body_phases: Collection[str] | None = None,
) -> list[PassEntry]:
    """Write one ``NNN_<level>_<Pass>.<ext>`` file per entry.

    `body_phases` limits which pipeline phases get their IR written out.  The
    frontend and middle-end account for most of the ~1,800 passes and hundreds
    of megabytes in a real compile, while saying nothing about the generated
    machine code; skipping their bodies keeps the run directory usable.  Every
    pass still appears in ``COMPILER_PASSES.txt`` either way, so the record of
    what ran stays complete.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        if body_phases is not None and e.pipeline not in body_phases:
            e.filename = ""
            e.content = ""
            continue
        e.filename = pass_filename(e, level_ext)
        header = [
            f"// Pass: {e.name}",
            f"// Phase: {e.phase}",
            f"// Stage: {e.level}",
            f"// Pipeline: {e.pipeline}",
            f"// Order: {e.order}",
            f"// Changed: {'yes' if e.changed else 'no'}",
        ]
        if e.scope:
            header.append(f"// Scope: {e.scope}")
        if e.arg:
            header.append(f"// Arg: {e.arg}")
        header.append(_HEADER_SEP)
        (out_dir / e.filename).write_text("\n".join(header) + "\n\n" + e.content + "\n")
    return entries


def write_passes_table(
    entries: list[PassEntry], out_dir: Path | str, kernel_name: str = "kernel"
) -> Path:
    """Write the ordered ``COMPILER_PASSES.txt`` table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "COMPILER_PASSES.txt"
    changed = sum(1 for e in entries if e.changed)
    lines = [
        f"Compiler Passes for: {kernel_name}",
        "=" * 70,
        "",
        f"Total passes: {len(entries)}",
        f"Changed:      {changed}",
        f"Unchanged:    {len(entries) - changed}",
        "",
        "By pipeline phase:",
        *(
            f"  {ph:<10} {sum(1 for e in entries if e.pipeline == ph)}"
            for ph in pipeline_mod.PHASES
            if any(e.pipeline == ph for e in entries)
        ),
        "",
        f"{'#':>4}  {'Level':<8}  {'Phase':<10}  {'Chg':<4}  {'Pass Name':<58}  File",
        f"{'-' * 4}  {'-' * 8}  {'-' * 10}  {'-' * 4}  {'-' * 58}  {'-' * 40}",
    ]
    for e in entries:
        lines.append(
            f"{e.order:>4}  {e.level:<8}  {e.pipeline:<10}  {'yes' if e.changed else 'no':<4}  "
            f"{e.name[:58]:<58}  {e.filename or '(body not saved)'}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def split_dump(
    text: str,
    out_dir: Path | str,
    fmt: str = "auto",
    kernel_name: str = "kernel",
    level_ext: dict[str, str] | None = None,
    filter_func: str | None = None,
    classify_levels: Callable[[list[PassEntry]], None] | None = None,
    body_phases: Collection[str] | None = None,
) -> list[PassEntry]:
    """End-to-end: raw dump text -> per-pass files + ``COMPILER_PASSES.txt``.

    `classify_levels` lets a backend refine `PassEntry.level` in place (the
    MLIR dialects need a stage-boundary walk to tell ttir from ttgir from llir);
    the LLVM dialect gets its levels straight from the marker syntax.
    `body_phases` is forwarded to `write_pass_files`.
    """
    parsed = parse_dump(text, fmt=fmt)
    if classify_levels is not None:
        classify_levels(parsed)
    entries = build_pass_list(parsed, filter_func=filter_func)
    write_pass_files(entries, out_dir, level_ext, body_phases=body_phases)
    write_passes_table(entries, out_dir, kernel_name)
    return entries


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Split a raw compiler IR dump into per-pass files")
    ap.add_argument("dump_file")
    ap.add_argument("output_dir")
    ap.add_argument("--format", default="auto", choices=["auto", "llvm", "mlir", "mixed"])
    ap.add_argument("--kernel-name", default="kernel")
    ap.add_argument("--filter-func", default=None, help="retain only this function's IR")
    args = ap.parse_args(argv)

    path = Path(args.dump_file)
    try:
        if not path.is_file():
            raise ClaudeboltError(f"dump file not found: {path}")
        entries = split_dump(
            path.read_text(errors="replace"),
            args.output_dir,
            fmt=args.format,
            kernel_name=args.kernel_name,
            filter_func=args.filter_func,
        )
    except ClaudeboltError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(entries)} pass files to {args.output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
