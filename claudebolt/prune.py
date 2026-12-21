"""Slice a run's artifacts down to a subset of kernel instantiations.

A templated HIP kernel instantiates hundreds of times (the conv kernel: 320),
so the viewer has to ship a 36 MB assembly file and drive 320-entry dropdowns
even when you only care about a couple of template configs.  ``-filter-print-funcs``
does not help: it wants the *exact mangled* name and only trims the pass dump.

This module keeps just the instantiations you ask for.  You give a
human-readable fragment (e.g. ``Tile_CW32_KW32_KB64``); it is matched as a
substring against the *demangled* name, resolved to the mangled symbols, and
the IR / assembly / disassembly / resources / correlation are all cut down to
them.  Two entry points share the same core:

* :func:`prune_run` rewrites an existing artifact directory in place - no
  recompile, so it de-bloats a run you already have.
* :func:`slice_dumps` runs at collection time behind ``--keep``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

#: `define ... @<mangled>(` or the quoted `@"<name>"(` spelling
_LL_DEFINE_RE = re.compile(r'^\s*define\b.*?@(?:"(?P<q>[^"]+)"|(?P<n>[\w$.]+))\s*\(')

#: a top-level assembly symbol label, `<mangled>:` at column 0 (not `.LBB`/`.Lfunc`)
#: hipcc emits a trailing `; @symbol` comment, so allow `;` after the colon
_ASM_LABEL_RE = re.compile(r"^(?P<name>[A-Za-z_$][\w$.]*):\s*(?:;.*)?$")

#: `.Lfunc_end3:` - closes an assembly function body
_ASM_FUNC_END_RE = re.compile(r"^\.Lfunc_end\d+:\s*$")

#: `<addr> <mangled>:` - an llvm-objdump section header
_DISASM_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(?P<name>.+)>:\s*$")


# --------------------------------------------------------------------------
# Slicing the three text artifacts
# --------------------------------------------------------------------------


def slice_ll(text: str, keep: set[str]) -> str:
    """Drop every ``define`` whose symbol is not in `keep`.

    Everything else - the module header, ``declare``s, globals and the whole
    ``!`` metadata table - is preserved, because the debug metadata is what the
    correlation index is rebuilt from.
    """
    out: list[str] = []
    in_def = False
    depth = 0
    keep_block = False
    for ln in text.split("\n"):
        if not in_def:
            m = _LL_DEFINE_RE.match(ln)
            if m:
                name = m.group("q") or m.group("n")
                in_def = True
                keep_block = name in keep
                depth = ln.count("{") - ln.count("}")
                if keep_block:
                    out.append(ln)
                if depth <= 0:
                    in_def = False
                continue
            out.append(ln)
        else:
            if keep_block:
                out.append(ln)
            depth += ln.count("{") - ln.count("}")
            if depth <= 0:
                in_def = False
    return "\n".join(out)


def slice_asm(text: str, keep: set[str]) -> str:
    """Keep the module header, the kept kernels' bodies and the metadata note.

    A kernel body runs from its ``<sym>:`` label to the matching
    ``.Lfunc_endN:``; the assembler directives that introduce it (``.globl`` /
    ``.type`` / ``.p2align`` ...) sit immediately above the label and are kept
    with it so the slice still reads as valid assembly.
    """
    lines = text.split("\n")
    # the metadata note is YAML whose `amdhsa.kernels:` key would look like a
    # label, so only scan for kernel labels in the code above it
    meta_start = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith(".amdgpu_metadata")), len(lines)
    )
    # spans of *all* kernels, so we can tell header/inter-kernel text apart
    labels = [
        (i, m.group("name"))
        for i, ln in enumerate(lines[:meta_start])
        if (m := _ASM_LABEL_RE.match(ln))
    ]
    if not labels:
        return text
    first_label = labels[0][0]

    # global directives (.file table, .text, .amdgcn_target, ...) sit above the
    # first kernel but _directive_start walks up over them, attaching them to
    # that kernel's block.  When the first kernel isn't kept, the .file table
    # goes with it and correlation breaks.  Extract them independently.
    out: list[str] = list(_global_header(lines, first_label))

    ends = [i for i, ln in enumerate(lines) if _ASM_FUNC_END_RE.match(ln)]
    for idx, name in labels:
        if name not in keep:
            continue
        end = next((e for e in ends if e >= idx), len(lines) - 1)
        start = _directive_start(lines, idx)
        out.extend(lines[start : end + 1])
        out.append("")

    meta = _amdgpu_metadata_block(lines, keep)
    if meta:
        out.extend(meta)
    return "\n".join(out)


#: global directives that should be preserved regardless of which kernels are kept
_GLOBAL_DIRECTIVE_RE = re.compile(
    r"^\s*\.(file|text|amdgcn_target|amdhsa_code_object_version|section\s+\.debug)\b"
)


def _global_header(lines: list[str], first_label: int) -> list[str]:
    """Module-level directives needed by all kernels.

    The ``.file`` table is the critical one: without it ``.loc`` directives
    cannot be resolved to source paths, breaking correlation entirely.
    hipcc places the ``.file`` table *inside* the first kernel body (after
    ``.Lfunc_begin``), not before the first label, so we must scan the whole
    file — not just lines before the first label.
    """
    out: list[str] = []
    # directives before the first kernel (`.text`, `.amdgcn_target`, ...)
    for ln in lines[:first_label]:
        if _GLOBAL_DIRECTIVE_RE.match(ln):
            out.append(ln)
    # `.file` directives can appear anywhere (typically inside the first
    # kernel body); collect them all so `.loc` can resolve paths
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith(".file") and not stripped.startswith(".file_"):
            out.append(ln)
    return out


def _directive_start(lines: list[str], label_idx: int) -> int:
    """Walk up from a label over the run of directives that introduce it."""
    j = label_idx
    while j > 0:
        prev = lines[j - 1].strip()
        if prev == "" or prev.startswith(".") and not _ASM_FUNC_END_RE.match(lines[j - 1]):
            j -= 1
        else:
            break
    return j


def _amdgpu_metadata_block(lines: list[str], keep: set[str]) -> list[str]:
    """The ``.amdgpu_metadata`` note, with its kernel list pruned to `keep`.

    The note lists every instantiation's arguments, so on a 320-kernel module it
    is tens of MB on its own.  Each kernel is a ``  - .args:`` list item (two
    leading spaces; argument sub-items are indented six); keep an item only if
    one of the kept mangled names appears in it (its ``.name`` / ``.symbol``).
    """
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(".amdgpu_metadata"))
        end = next(
            i for i, ln in enumerate(lines) if i >= start and ln.strip().startswith(".end_amdgpu_metadata")
        )
    except StopIteration:
        return []
    block = lines[start:end]  # the closing directive is re-appended last
    out: list[str] = []
    entry: list[str] | None = None

    def flush() -> None:
        nonlocal entry
        if entry and any(k in "\n".join(entry) for k in keep):
            out.extend(entry)
        entry = None

    for ln in block:
        if ln.startswith("  - "):  # a new kernel list item (2-space indent)
            flush()
            entry = [ln]
        elif entry is not None:
            # a column-0 key (amdhsa.target/version) ends the kernel list
            if ln[:1] not in (" ", "\t") and ln.strip():
                flush()
                out.append(ln)
            else:
                entry.append(ln)
        else:
            out.append(ln)
    flush()
    out.append(lines[end])  # .end_amdgpu_metadata
    return out


def slice_disasm(text: str, keep: set[str]) -> str:
    """Keep the file header and only the ``<sym>:`` sections in `keep`."""
    out: list[str] = []
    keeping = False
    before_first = True
    for ln in text.split("\n"):
        m = _DISASM_HDR_RE.match(ln)
        if m:
            before_first = False
            keeping = m.group("name") in keep
            if keeping:
                out.append(ln)
            continue
        if before_first or keeping:
            out.append(ln)
    return "\n".join(out)


# --------------------------------------------------------------------------
# Resolving fragments -> symbols, and pruning resources.json
# --------------------------------------------------------------------------


def _fragments(raw: Iterable[str]) -> list[str]:
    """Split comma-separated, repeated ``--keep`` values into clean fragments.

    Commas and repetition are OR.  A ``+`` *within* a fragment is AND: the
    fragment ``Layer_3x3s1_128+Spl_LdsPipe`` matches only a kernel whose name
    contains *both* terms — the way to select exactly one template config by
    passing its demangled struct names.
    """
    out: list[str] = []
    for item in raw:
        out.extend(f.strip() for f in item.split(",") if f.strip())
    return out


def _fragment_matches(fragment: str, haystack: str) -> bool:
    """True if every ``+``-joined term of `fragment` is a substring of `haystack`."""
    return all(term in haystack for term in fragment.split("+") if term)


def resolve_kernels(
    kernels: list[dict[str, Any]], fragments: Iterable[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Kernels whose name / demangled / short spelling matches any fragment.

    A fragment matches when *all* its ``+``-joined terms are substrings (AND);
    a kernel is kept if *any* fragment matches (OR).  Returns
    ``(matched_kernels, unmatched_fragments)`` so the caller can warn about a
    fragment that selected nothing (a likely typo).
    """
    frags = _fragments(fragments)
    matched: list[dict[str, Any]] = []
    hit: set[str] = set()
    for k in kernels:
        hay = " ".join(str(k.get(key, "")) for key in ("name", "demangled", "short"))
        fs = [f for f in frags if _fragment_matches(f, hay)]
        if fs:
            matched.append(k)
            hit.update(fs)
    return matched, [f for f in frags if f not in hit]


def prune_resources(resources: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    """A copy of `resources` carrying only the kept kernels (and their warnings)."""
    kept = [k for k in resources.get("kernels", []) if k.get("name") in keep]
    kept_shorts = {k.get("short") for k in kept}
    out = dict(resources)
    out["kernels"] = kept
    out["warnings"] = [
        w for w in resources.get("warnings", []) if not w.get("kernel") or w["kernel"] in kept_shorts
    ]
    if kept:
        out["primary"] = kept[0]["name"]
    return out


# --------------------------------------------------------------------------
# Collection-time hook (`--keep`)
# --------------------------------------------------------------------------


def resolve_symbols_from_asm(asm_text: str, fragments: Iterable[str]) -> list[str]:
    """The mangled symbols selected by `fragments`, straight from the assembly.

    Used at collection time to hand ``-filter-print-funcs`` the *exact* names it
    needs, before ``resources.json`` exists.
    """
    from . import resources as res_mod

    names = [k.name for k in res_mod.parse_amdgpu_metadata(asm_text)]
    plain = res_mod.demangle(names)
    frags = _fragments(fragments)
    return [
        n for n in names
        if any(_fragment_matches(f, f"{n} {plain.get(n, '')}") for f in frags)
    ]


def slice_dumps(dumps: Any, keep: set[str]) -> None:
    """Cut a :class:`RawDumps` (stages + resources) down to `keep`, in place."""
    slicers: dict[str, Callable[[str, set[str]], str]] = {
        "ll": slice_ll,
        "s": slice_asm,
        "disasm": slice_disasm,
    }
    for ext, fn in slicers.items():
        if dumps.stages.get(ext):
            dumps.stages[ext] = fn(dumps.stages[ext], keep)
    if getattr(dumps, "resources", None):
        dumps.resources = prune_resources(dumps.resources, keep)


# --------------------------------------------------------------------------
# Post-hoc pruning of an existing run directory
# --------------------------------------------------------------------------

_TEXT_STAGES = (("ll", slice_ll), ("s", slice_asm), ("disasm", slice_disasm))


def prune_run(
    run_dir: Path | str, fragments: Iterable[str], regen_viewer: bool = True
) -> dict[str, Any]:
    """Rewrite `run_dir` so it only contains the kernels matching `fragments`.

    Slices ``stage_final.{ll,s,disasm}``, prunes ``resources.json``, rebuilds
    ``correlation.json`` from the sliced IR/assembly and regenerates the viewer.
    Returns a summary of what was kept and the bytes saved.
    """
    from . import debuginfo, viewer  # lazy: keeps the collect path cycle-free

    run_dir = Path(run_dir)
    res_path = run_dir / "resources.json"
    if not res_path.is_file():
        raise FileNotFoundError(f"{res_path} not found; is this a claudebolt run directory?")
    resources = json.loads(res_path.read_text())
    if resources.get("vendor") == "nvidia":
        raise ValueError(
            "prune_run currently supports AMD (HIP/Triton GCN) runs only; "
            "NVIDIA PTX/TileIR/SASS slicing is not yet implemented"
        )
    kernels = resources.get("kernels", [])

    matched, unmatched = resolve_kernels(kernels, fragments)
    if not matched:
        shorts = ", ".join(sorted({k.get("short", k.get("name", "")) for k in kernels})[:8])
        raise ValueError(
            f"no kernel matched {list(_fragments(fragments))}; "
            f"available include: {shorts}{' ...' if len(kernels) > 8 else ''}"
        )
    keep = {k["name"] for k in matched}

    saved: dict[str, list[int]] = {}
    for ext, fn in _TEXT_STAGES:
        p = run_dir / f"stage_final.{ext}"
        if not p.is_file():
            continue
        before = p.stat().st_size
        p.write_text(fn(p.read_text(errors="replace"), keep))
        saved[ext] = [before, p.stat().st_size]

    resources = prune_resources(resources, keep)
    res_path.write_text(json.dumps(resources, indent=2) + "\n")

    corr_path = run_dir / "correlation.json"
    if corr_path.is_file():
        before = corr_path.stat().st_size
        run = _load_run(run_dir)
        base_dir = (run.get("meta") or {}).get("base_dir")
        ir = _read(run_dir / "stage_final.ll")
        asm = _read(run_dir / "stage_final.s")
        corr = debuginfo.build_correlation(ir_text=ir, asm_text=asm, base_dir=base_dir)
        corr_path.write_text(json.dumps(corr) + "\n")
        saved["correlation"] = [before, corr_path.stat().st_size]

    run_path = run_dir / "run.json"
    if run_path.is_file():
        run = json.loads(run_path.read_text())
        run.setdefault("meta", {})["kept_fragments"] = _fragments(fragments)
        run["meta"]["kept_kernels"] = sorted(keep)
        run_path.write_text(json.dumps(run, indent=2) + "\n")

    if regen_viewer:
        viewer.generate(run_dir)

    return {
        "kept": [k.get("short", k["name"]) for k in matched],
        "kept_count": len(matched),
        "total_kernels": len(kernels),
        "unmatched_fragments": unmatched,
        "bytes": saved,
    }


def _read(p: Path) -> str:
    return p.read_text(errors="replace") if p.is_file() else ""


def _load_run(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "run.json"
    return json.loads(p.read_text()) if p.is_file() else {}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="claudebolt-prune",
        description="Slice an existing claudebolt run down to a subset of kernel instantiations",
    )
    ap.add_argument("run_dir", help="artifact directory to prune in place")
    ap.add_argument(
        "--keep",
        action="append",
        default=[],
        metavar="FRAGMENT",
        help="substring matched against the demangled kernel name, e.g. "
        "Tile_CW32_KW32_KB64 (repeatable/comma-separated = OR; use '+' to AND "
        "terms within one fragment, e.g. Layer_3x3s1_128+Spl_LdsPipe)",
    )
    ap.add_argument("--no-viewer", action="store_true", help="skip viewer.html regeneration")
    args = ap.parse_args(argv if argv is not None else sys.argv[1:])
    if not args.keep:
        ap.error("at least one --keep FRAGMENT is required")

    try:
        summary = prune_run(args.run_dir, args.keep, regen_viewer=not args.no_viewer)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"kept {summary['kept_count']}/{summary['total_kernels']} kernels:")
    for s in summary["kept"]:
        print(f"  - {s}")
    for name, (before, after) in summary["bytes"].items():
        pct = 100 * (1 - after / before) if before else 0
        print(f"  {name}: {before/1e6:.1f} MB -> {after/1e6:.1f} MB ({pct:.0f}% smaller)")
    if summary["unmatched_fragments"]:
        print(f"warning: no kernel matched: {summary['unmatched_fragments']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
