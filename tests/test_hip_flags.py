"""Flag-resolution unit tests for the HIP backend (DESIGN.md §10.3, M1).

Pure unit tests — the compile itself is never invoked.
"""

from __future__ import annotations

import pytest

from claudebolt.backends import hip_llvm as hb
from claudebolt.backends.base import ClaudeboltError, Opts

CONV_SRC = "/work/project/kernels/conv_kernel.cpp"


@pytest.fixture
def fake_source(tmp_path):
    src = tmp_path / "conv_kernel.cpp"
    src.write_text("__global__ void conv_kernel(float* o) { o[0] = 1.f; }\n")
    return src


def _db_for(tmp_path, compile_commands_path, source):
    """Copy the fixture DB, re-pointing its first entry at `source`."""
    import json

    entries = json.loads(compile_commands_path.read_text())
    entries[0]["command"] = entries[0]["command"].replace(CONV_SRC, str(source))
    entries[0]["file"] = str(source)
    db = tmp_path / "compile_commands.json"
    db.write_text(json.dumps(entries))
    return db


# --------------------------------------------------------------------------
# compile_commands.json
# --------------------------------------------------------------------------


def test_flags_from_compile_commands(compile_commands_path):
    entry = hb.lookup_compile_command(compile_commands_path, CONV_SRC)
    assert entry is not None

    flags = hb.parse_compile_entry(entry, CONV_SRC)
    assert flags.origin == "compile_commands"
    assert flags.compiler == "/opt/rocm/bin/hipcc"
    assert flags.arch == "gfx1201"
    assert flags.std == "c++17"  # the *last* -std= on the line wins
    assert flags.opt_level == "-O3"
    assert "-I/work/project/include" in flags.includes
    # -isystem keeps its two-token form
    i = flags.includes.index("-isystem")
    assert flags.includes[i + 1] == "/usr/local/lib/python3.12/dist-packages/torch/include"
    assert "-D__HIP_PLATFORM_AMD__=1" in flags.defines
    assert "-DUSE_ROCM" in flags.defines


def test_compile_commands_strips_build_only_flags(compile_commands_path):
    entry = hb.lookup_compile_command(compile_commands_path, CONV_SRC)
    argv = hb.parse_compile_entry(entry, CONV_SRC).base_argv()
    joined = " ".join(argv)
    for dropped in ("-c ", "-o ", "-MD", "-MT", "-MF", ".o"):
        assert dropped not in joined, dropped
    assert CONV_SRC not in joined


def test_compile_commands_arguments_form(compile_commands_path):
    """Entries may use `arguments` (a list) instead of `command` (a string)."""
    src = "/work/project/custom_op/conv_custom_op.cpp"
    entry = hb.lookup_compile_command(compile_commands_path, src)
    assert entry is not None and "arguments" in entry
    flags = hb.parse_compile_entry(entry, src)
    assert flags.arch == "gfx1100"
    assert flags.includes == ["-I/work/project/include"]


def test_arch_default_gfx1201_but_not_hard_coded(tmp_path, fake_source, compile_commands_path):
    db = _db_for(tmp_path, compile_commands_path, fake_source)

    from_db = hb.resolve_flags(Opts(source=fake_source, compile_commands=db))
    assert from_db.arch == "gfx1201"  # honoured from the project, not invented

    override = hb.resolve_flags(Opts(source=fake_source, compile_commands=db, arch="gfx1100"))
    assert override.arch == "gfx1100"
    assert "--offload-arch=gfx1100" in override.base_argv()

    # ...and the fallback default is gfx1201
    assert hb.DEFAULT_ARCH == "gfx1201"
    assert hb.ResolvedFlags().arch == "gfx1201"


def test_compile_commands_auto_discovery(tmp_path, compile_commands_path):
    proj = tmp_path / "proj"
    (proj / "build").mkdir(parents=True)
    (proj / "kernels").mkdir()
    src = proj / "kernels" / "conv_kernel.cpp"
    src.write_text("__global__ void k() {}\n")

    import json

    entries = json.loads(compile_commands_path.read_text())
    entries[0]["file"] = str(src)
    entries[0]["command"] = entries[0]["command"].replace(CONV_SRC, str(src))
    (proj / "build" / "compile_commands.json").write_text(json.dumps(entries))

    assert hb.find_compile_commands(src) == proj / "build" / "compile_commands.json"
    assert hb.resolve_flags(Opts(source=src)).origin == "compile_commands"


# --------------------------------------------------------------------------
# claudebolt.toml fallback
# --------------------------------------------------------------------------


def test_missing_entry_falls_back_to_toml(tmp_path, compile_commands_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "include").mkdir()
    src = proj / "other_kernel.cpp"
    src.write_text("__global__ void other_kernel() {}\n")
    (proj / "claudebolt.toml").write_text(
        "[claudebolt]\n"
        'arch = "gfx1100"\n'
        'std = "c++20"\n'
        'opt_level = "-O2"\n'
        'include_dirs = ["include"]\n'
        'defines = ["FOO=1"]\n'
        'extra_flags = ["-ffast-math"]\n'
    )

    flags = hb.resolve_flags(Opts(source=src, compile_commands=compile_commands_path))
    assert flags.origin == "claudebolt.toml"
    assert flags.arch == "gfx1100"
    assert flags.std == "c++20"
    assert flags.opt_level == "-O2"
    assert flags.includes == [f"-I{proj / 'include'}"]  # relative paths resolved
    assert flags.defines == ["-DFOO=1"]
    assert "-ffast-math" in flags.extra_flags


def test_toml_per_source_override(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    src = proj / "special.cpp"
    src.write_text("__global__ void special() {}\n")
    (proj / "claudebolt.toml").write_text(
        '[claudebolt]\narch = "gfx1201"\n\n[claudebolt.sources."special.cpp"]\narch = "gfx1100"\n'
    )
    assert hb.resolve_flags(Opts(source=src)).arch == "gfx1100"


def test_no_flags_anywhere_gives_actionable_error(tmp_path):
    src = tmp_path / "loose.cpp"
    src.write_text("__global__ void loose() {}\n")
    with pytest.raises(ClaudeboltError) as exc:
        hb.resolve_flags(Opts(source=src))
    msg = str(exc.value)
    assert "compile_commands.json" in msg
    assert "claudebolt.toml" in msg
    assert "CMAKE_EXPORT_COMPILE_COMMANDS" in msg


def test_missing_source_error(tmp_path):
    with pytest.raises(ClaudeboltError, match="source file not found"):
        hb.resolve_flags(Opts(source=tmp_path / "nope.cpp"))


def test_cli_flags_win_over_the_project(tmp_path, fake_source, compile_commands_path):
    db = _db_for(tmp_path, compile_commands_path, fake_source)
    flags = hb.resolve_flags(
        Opts(
            source=fake_source,
            compile_commands=db,
            arch="gfx1100",
            std="c++20",
            opt_level="-O0",
            include_dirs=["/extra/inc"],
            defines=["EXTRA=2"],
            extra_flags=["-g"],
        )
    )
    assert (flags.arch, flags.std, flags.opt_level) == ("gfx1100", "c++20", "-O0")
    assert "-I/extra/inc" in flags.includes
    assert "-DEXTRA=2" in flags.defines
    assert "-g" in flags.extra_flags


# --------------------------------------------------------------------------
# Dump-flag injection
# --------------------------------------------------------------------------


def test_injects_dump_flags(compile_commands_path):
    entry = hb.lookup_compile_command(compile_commands_path, CONV_SRC)
    flags = hb.parse_compile_entry(entry, CONV_SRC)

    ll = hb.dump_argv(flags, "ll", "/tmp/o.ll")
    assert "--cuda-device-only" in ll
    assert "-emit-llvm" in ll and "-S" in ll
    assert ll[-2:] == ["-o", "/tmp/o.ll"]
    assert "--offload-arch=gfx1201" in ll

    asm = hb.dump_argv(flags, "asm", "/tmp/o.s")
    assert "-S" in asm and "-emit-llvm" not in asm

    obj = hb.dump_argv(flags, "obj", "/tmp/o.o")
    assert "-c" in obj and "-S" not in obj

    passes = hb.dump_argv(flags, "passes", "/dev/null", filter_funcs="conv_kernel")
    assert passes.count("-mllvm") == 3
    assert "-print-after-all" in passes
    assert "-print-module-scope" in passes
    assert "-filter-print-funcs=conv_kernel" in passes

    no_scope = hb.dump_argv(flags, "passes", "/dev/null", module_scope=False)
    assert "-print-module-scope" not in no_scope

    # host-only build flags never reappear
    for argv in (ll, asm, obj, passes):
        assert "-MD" not in argv and "-MF" not in argv


def test_unknown_action_errors(compile_commands_path):
    entry = hb.lookup_compile_command(compile_commands_path, CONV_SRC)
    flags = hb.parse_compile_entry(entry, CONV_SRC)
    with pytest.raises(ClaudeboltError, match="unknown collection action"):
        hb.dump_argv(flags, "bogus", "/tmp/x")


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------


def test_guess_kernel_name(tmp_path):
    src = tmp_path / "k.cpp"
    src.write_text(
        "#include <hip/hip_runtime.h>\n"
        "template <int N>\n"
        "__global__ void __launch_bounds__(256) my_kernel(const float* a, float* b) {}\n"
    )
    assert hb.guess_kernel_name(src) == "my_kernel"


def test_backend_advertises_its_contract():
    b = hb.HipLlvmBackend()
    assert b.name == "hip"
    assert b.ir_levels == ["llvm", "mir"]
    assert b.pass_dump_format == "llvm"
    assert b.level_ext["llvm"] == "ll"
