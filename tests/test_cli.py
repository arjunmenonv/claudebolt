"""CLI parsing and backend-registry tests (DESIGN.md §10.3, M3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from claudebolt import cli
from claudebolt.backends import backend_names, get_backend
from claudebolt.backends.base import ClaudeboltError

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse(argv):
    return cli.build_parser().parse_args(argv)


# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------


def test_cli_arg_parsing_defaults():
    args = parse(["--source", "k.cpp"])
    assert args.source == "k.cpp"
    assert args.backend == "hip"
    assert args.no_viewer is False
    assert args.serve is None

    opts = cli.opts_from_args(args)
    assert opts.source == Path("k.cpp")
    assert opts.run_mca is True and opts.run_passes is True
    # module-scope printing is opt-in: it multiplies the dump size
    assert opts.backend_options["module_scope"] is False
    assert opts.backend_options["max_dump_bytes"] is None
    assert opts.backend_options["debug_tileiras"] is None
    assert opts.backend_options["min_tileiras_match"] == 0.0


def test_cli_arg_parsing_full():
    args = parse(
        [
            "--source", "k.cpp",
            "--backend", "triton",
            "--arch", "gfx1100",
            "--std", "c++20",
            "--opt=-O2",
            "-I", "inc1", "-I", "inc2",
            "-D", "A=1",
            "--flag=-ffast-math",
            "--kernel", "my_kernel",
            "--filter-funcs", "my_kernel",
            "--no-viewer", "--no-mca", "--no-disasm", "--no-passes",
            "--module-scope",
            "--max-dump-mb", "64",
            "--block-threads", "256",
            "--debug-tileiras", "/opt/bin/tileiras-debug",
            "--min-tileiras-match", "0.85",
        ]
    )
    assert args.backend == "triton"
    opts = cli.opts_from_args(args)
    assert opts.arch == "gfx1100"
    assert opts.std == "c++20"
    assert opts.opt_level == "-O2"
    assert opts.include_dirs == ["inc1", "inc2"]
    assert opts.defines == ["A=1"]
    assert opts.extra_flags == ["-ffast-math"]
    assert opts.kernel_name == "my_kernel"
    assert opts.filter_funcs == "my_kernel"
    assert (opts.run_mca, opts.run_disasm, opts.run_passes) == (False, False, False)
    assert opts.backend_options == {
        "module_scope": True,
        "block_threads": 256,
        "max_dump_bytes": 64 * 1024 * 1024,
        "debug_tileiras": "/opt/bin/tileiras-debug",
        "min_tileiras_match": 0.85,
    }


def test_cli_serve_flag():
    assert parse(["--source", "k.cpp", "--serve"]).serve == 8089
    assert parse(["--source", "k.cpp", "--serve", "9001"]).serve == 9001


def test_cli_source_is_required():
    with pytest.raises(SystemExit):
        parse([])


def test_unknown_backend_is_rejected_by_argparse():
    with pytest.raises(SystemExit):
        parse(["--source", "k.cpp", "--backend", "nosuch"])


def test_unknown_backend_gives_a_clear_error_from_the_registry():
    with pytest.raises(ClaudeboltError) as exc:
        get_backend("nosuch")
    assert "unknown backend" in str(exc.value)
    assert "hip" in str(exc.value)


def test_backend_registry_lists_all_backends():
    assert backend_names() == ["cute", "cutile", "hip", "triton", "triton-tileir"]
    assert get_backend("hip").name == "hip"


# --------------------------------------------------------------------------
# End-to-end behaviour of `main` (with the compile stubbed out)
# --------------------------------------------------------------------------


def test_main_reports_backend_errors_cleanly(tmp_path, capsys):
    src = tmp_path / "loose.cpp"
    src.write_text("__global__ void loose() {}\n")
    rc = cli.main(["--source", str(src), "--artifacts", str(tmp_path / "a")])
    err = capsys.readouterr().err
    assert rc == 1
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_main_writes_artifacts_with_a_fake_backend(tmp_path, monkeypatch, capsys):
    from .test_collect import FakeBackend

    monkeypatch.setattr(cli, "get_backend", lambda name: FakeBackend())
    src = tmp_path / "k.cpp"
    src.write_text("__global__ void k() {}\n")
    root = tmp_path / "artifacts"

    rc = cli.main(["--source", str(src), "--artifacts", str(root), "--run-name", "r"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2 passes" in out
    assert "viewer:" in out
    assert (root / "r" / "viewer.html").is_file()

    rc = cli.main(
        ["--source", str(src), "--artifacts", str(root), "--run-name", "r2", "--no-viewer"]
    )
    assert rc == 0
    assert not (root / "r2" / "viewer.html").exists()
    assert "viewer:" not in capsys.readouterr().out


def test_module_entry_point_help():
    proc = subprocess.run(
        [sys.executable, "-m", "claudebolt", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0
    assert "--source" in proc.stdout
    assert "--backend" in proc.stdout


def test_run_sh_is_executable_and_forwards_help():
    script = REPO_ROOT / "run.sh"
    assert script.is_file()
    assert script.stat().st_mode & 0o111, "run.sh must be executable"
    proc = subprocess.run(
        ["bash", str(script), "--help"], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert proc.returncode == 0
    assert "--source" in proc.stdout
