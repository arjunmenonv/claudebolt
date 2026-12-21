"""Command-line entry point: ``python3 -m claudebolt``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import collect as collect_mod
from . import pipeline
from . import serve as serve_mod
from .backends import backend_names, get_backend
from .backends.base import ClaudeboltError, Opts


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="claudebolt",
        description="Godbolt-style IR / assembly explorer for HIP and MLIR compilers",
    )
    ap.add_argument("--source", required=True, help="kernel source file to analyse")
    ap.add_argument(
        "--backend",
        default="hip",
        choices=backend_names(),
        help="collection backend (default: hip)",
    )
    ap.add_argument("--arch", default=None, help="GPU arch, e.g. gfx1201 (overrides the project)")
    ap.add_argument("--std", default=None, help="C++ standard, e.g. c++17")
    ap.add_argument("--opt", dest="opt_level", default=None, help="optimisation level, e.g. -O3")
    ap.add_argument("-I", "--include", dest="include_dirs", action="append", default=[])
    ap.add_argument("-D", "--define", dest="defines", action="append", default=[])
    ap.add_argument("--flag", dest="extra_flags", action="append", default=[],
                    help="extra compiler flag (repeatable)")
    ap.add_argument("--compile-commands", default=None, help="path to compile_commands.json")
    ap.add_argument("--config", dest="project_config", default=None, help="path to claudebolt.toml")
    ap.add_argument("--kernel", dest="kernel_name", default=None, help="kernel symbol of interest")
    ap.add_argument("--filter-funcs", default=None,
                    help="limit -print-after-all output to these functions")
    ap.add_argument("--keep", action="append", default=[], metavar="FRAGMENT",
                    help="keep only kernel instantiations whose demangled name contains "
                         "FRAGMENT (e.g. Tile_CW32_KW32_KB64); prunes every tab, not just "
                         "the pass dump. Repeatable/comma-separated (OR); use '+' to AND "
                         "terms within one fragment (e.g. Layer_3x3s1_128+Spl_LdsPipe).")
    ap.add_argument("--artifacts", default=None, help="artifacts root (default: ./artifacts)")
    ap.add_argument("--run-name", default=None, help="artifact subdirectory name")
    ap.add_argument("--no-viewer", action="store_true", help="skip viewer.html generation")
    ap.add_argument("--no-mca", action="store_true", help="skip llvm-mca")
    ap.add_argument("--no-disasm", action="store_true", help="skip llvm-objdump disassembly")
    ap.add_argument("--no-passes", action="store_true", help="skip the -print-after-all dump")
    ap.add_argument("--debug-machine-scheduler", action="store_true",
                    help="after collecting, run the LLVM machine scheduler over "
                         "stage_final.ll and add the Scheduler tab (SU-DAG, final "
                         "schedule, decisions). Needs an assertions-enabled llc — set "
                         "$CLAUDEBOLT_SCHED_LLC or --sched-llc; the release ROCm llc "
                         "has no -debug-only and is skipped with a note.")
    ap.add_argument("--sched-llc", default=None,
                    help="path to the assertions-enabled llc for --debug-machine-scheduler")
    ap.add_argument("--require-matching-llc", action="store_true",
                    help="skip the Scheduler tab (with an error) unless the debug llc has the "
                         "same LLVM major version as the compiler that built the binary")
    ap.add_argument("--sched-llc-arg", action="append", default=[], metavar="FLAG",
                    help="extra backend flag for the debug llc (repeatable), e.g. "
                         "-amdgpu-sched-strategy=max-ilp; keep in sync with --flag -mllvm ...")
    ap.add_argument("--module-scope", action="store_true",
                    help="print the whole module after each pass instead of just the "
                         "pass's own scope (much larger dumps)")
    ap.add_argument("--max-dump-mb", type=int, default=None,
                    help="cap the streamed per-pass dump (default: 512 MB)")
    ap.add_argument("--all-phases", action="store_true",
                    help="also save the IR of frontend and middle-end passes; by default "
                         "they are listed in COMPILER_PASSES.txt but their bodies are "
                         "dropped, since they say nothing about the generated machine code")
    ap.add_argument("--debug-tileiras", default=None,
                    help="path to older tileiras supporting --print-before-all for internal "
                         "pass dumps; defaults to $CLAUDEBOLT_DEBUG_TILEIRAS or "
                         "/usr/local/bin/tileiras-debug")
    ap.add_argument("--min-tileiras-match", type=float, default=0.0,
                    help="warn/skip debug tileiras pass dump if SASS similarity vs prod "
                         "falls below threshold")
    ap.add_argument("--block-threads", type=int, default=None,
                    help="threads per block used for the occupancy estimate")
    ap.add_argument("--timeout", type=int, default=900, help="per-compile timeout in seconds")
    ap.add_argument("--serve", nargs="?", type=int, const=8089, default=None,
                    metavar="PORT", help="serve the artifacts directory after collecting")
    return ap


def opts_from_args(args: argparse.Namespace) -> Opts:
    return Opts(
        source=Path(args.source),
        arch=args.arch,
        std=args.std,
        opt_level=args.opt_level,
        include_dirs=list(args.include_dirs),
        defines=list(args.defines),
        extra_flags=list(args.extra_flags),
        compile_commands=Path(args.compile_commands) if args.compile_commands else None,
        project_config=Path(args.project_config) if args.project_config else None,
        filter_funcs=args.filter_funcs,
        keep=list(args.keep),
        kernel_name=args.kernel_name,
        run_mca=not args.no_mca,
        run_disasm=not args.no_disasm,
        run_passes=not args.no_passes,
        timeout=args.timeout,
        backend_options={
            "module_scope": args.module_scope,
            "block_threads": args.block_threads,
            "max_dump_bytes": args.max_dump_mb * 1024 * 1024 if args.max_dump_mb else None,
            "debug_tileiras": args.debug_tileiras,
            "min_tileiras_match": args.min_tileiras_match,
        },
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    try:
        backend = get_backend(args.backend)
        result = collect_mod.run(
            backend,
            opts_from_args(args),
            artifacts_root=collect_mod.resolve_artifacts_root(args.artifacts),
            run_name=args.run_name,
            make_viewer=not args.no_viewer,
            body_phases=None if args.all_phases else pipeline.HARDWARE_PHASES,
        )
    except ClaudeboltError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(result.summary())

    if args.debug_machine_scheduler:
        from . import scheduler as scheduler_mod

        data = scheduler_mod.collect(
            result.run_dir,
            llc=args.sched_llc,
            arch=args.arch,
            kernels=list(args.keep) or None,
            make_viewer=not args.no_viewer,
            llc_args=args.sched_llc_arg,
            require_match=args.require_matching_llc,
        )
        if data.get("available"):
            v = data.get("verification", {})
            ratio = f"{round(v['ratio'] * 100)}%" if v.get("available") else "n/a"
            print(f"scheduler: {data['n_regions']} regions, {data['n_sus']} SUs, "
                  f"asm match {ratio}")
            print(scheduler_mod.toolchain_summary(data.get("toolchain", {})), file=sys.stderr)
        else:
            print(f"scheduler: skipped — {data.get('reason')}", file=sys.stderr)

    if result.viewer:
        print(f"viewer: {result.viewer}")
    if args.serve is not None:
        return serve_mod.main([str(args.serve), "--artifacts", str(result.run_dir.parent)])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
