# claudebolt

A Godbolt-style IR and assembly explorer for HIP kernels on AMD GPUs. Point it
at a kernel source file; it compiles the kernel, captures every LLVM pass, the
final GCN assembly, register/occupancy figures and `llvm-mca` timings, and
writes a self-contained `viewer.html` you can open in a browser.

The design rationale lives in [`DESIGN.md`](DESIGN.md). This file is about
running it.

---

## Contents

- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Telling claudebolt how to compile your kernel](#telling-claudebolt-how-to-compile-your-kernel)
- [Opening the viewer](#opening-the-viewer)
- [What lands in the artifacts directory](#what-lands-in-the-artifacts-directory)
- [Common options](#common-options)
- [Reading the viewer](#reading-the-viewer)
- [Troubleshooting](#troubleshooting)
- [Development](#development)

---

## Requirements

| Need | Why | Without it |
|---|---|---|
| `hipcc` (ROCm) | compiles the kernel | nothing works |
| Python 3.11+ | `tomllib` for `claudebolt.toml` | won't start |
| `llvm-mca` | static cycle estimates | MCA tab says unavailable |
| `llvm-objdump` | disassembly stage | Disassembly stage missing |
| `llvm-cxxfilt` or `c++filt` | demangles kernel names | mangled names shown |

There are no Python dependencies beyond the standard library.

Everything except Python comes from the ROCm container, which `dev.sh` manages
for you. **`hipcc` is not on the host**, so collection runs inside the
container.

---

## Quick start

```bash
# 1. collect (inside the ROCm container) and serve on port 8089
./dev.sh ./run.sh --source /path/to/kernel.cpp \
                  --config examples/conv_hip.toml \
                  --serve 8089

# 2. open http://localhost:8089/latest/viewer.html
```

The `--serve` flag blocks. To collect and serve separately:

```bash
./dev.sh ./run.sh --source /path/to/kernel.cpp --config examples/conv_hip.toml
python3 -m claudebolt.serve 8089          # host side, no container needed
```

`artifacts/latest` is a relative symlink updated after every run, so the URL
stays the same and you just hit reload.

### Working over SSH

The server binds all interfaces. Forward the port from your laptop:

```bash
ssh -N -L 8089:localhost:8089 user@gpu-box
```

Then browse to `http://localhost:8089/latest/viewer.html` locally.

---

## Telling claudebolt how to compile your kernel

A kernel usually needs include paths and defines. claudebolt resolves the
compile line from the first of these that works:

**1. `compile_commands.json`** — preferred, because it is exactly what your
build really does.

```bash
cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
./dev.sh ./run.sh --source src/kernel.cpp        # discovered automatically
```

Discovery walks up from the source directory looking for
`compile_commands.json` or `build/compile_commands.json`, stopping at the
first `.git`. Override with `--compile-commands path/to/compile_commands.json`.

Link flags, `-o`, `-c`, dependency flags and the source file itself are
stripped out; includes, defines, `-std=`, `--offload-arch=` and `-O` are kept.

**2. `claudebolt.toml`** — for projects without a compile database. Discovery
walks up from the source, stopping at `.git`; or pass `--config`.

```toml
[claudebolt]
compiler = "hipcc"
arch = "gfx1201"
std = "c++17"
opt_level = "-O3"
# relative paths resolve against THIS FILE's directory, not the cwd
include_dirs = ["../include"]
defines = ["__HIP_PLATFORM_AMD__=1"]
extra_flags = []

# optional per-file overrides
[claudebolt.sources."special_kernel.cpp"]
opt_level = "-O2"
```

See [`examples/conv_hip.toml`](examples/conv_hip.toml) for a worked example.

**3. Command-line flags** — enough on their own for a self-contained file:

```bash
./dev.sh ./run.sh --source kernel.cpp --arch gfx1201 -I include -D FOO=1
```

**Precedence.** A matching `compile_commands.json` entry wins over
`claudebolt.toml`. Either way, `--arch`, `--std` and `--opt` given on the
command line override what was found, and `-I`, `-D` and `--flag` are always
*appended*. If none of the three yield anything, you get an error listing
which of the three to fix.

---

## Opening the viewer

There are two ways, and the choice is forced by size.

**Directly, over `file://`.** Small runs inline everything into
`viewer.html`, so you can just open the file:

```bash
xdg-open artifacts/latest/viewer.html
```

**Over HTTP.** Past ~8 MB of pass text the viewer stops inlining bodies and
fetches them from the run directory on demand. Those fetches are same-origin
requests that `file://` will not allow, so a big run **must** be served:

```bash
python3 -m claudebolt.serve 8089
#  -> http://localhost:8089/latest/viewer.html
```

The server is rooted at the *artifacts directory*, not at a single run, which
is what makes `latest/` resolve. It sends no-cache headers so a reload always
shows the newest run.

To point it at an artifacts directory elsewhere:

```bash
python3 -m claudebolt.serve 8089 --artifacts /path/to/artifacts
```

The artifacts root itself is `--artifacts`, else `$CLAUDEBOLT_ARTIFACTS`, else
`./artifacts` next to the package.

---

## What lands in the artifacts directory

```
artifacts/
├── latest -> conv_kernel_20260806_121500     relative symlink, updated each run
└── conv_kernel_20260806_121500/
    ├── viewer.html            open this
    ├── COMPILER_PASSES.txt    every pass that ran, in order
    ├── 004_llvm_<Pass>.ll     per-pass IR, hardware phases only (see below)
    ├── 1201_mir_<Pass>.mir
    ├── stage_final.ll         final LLVM IR
    ├── stage_final.s          final GCN assembly
    ├── stage_final.disasm     llvm-objdump of the code object
    ├── stage_final.mca        llvm-mca report
    ├── sources/               copies of the sources the debug info names
    ├── sources.json           source index + per-line instruction counts
    ├── correlation.json       source -> LLVM IR -> GCN line mapping
    ├── resources.json         VGPR/SGPR/LDS/spills + occupancy per kernel
    ├── mca.json               parsed MCA summary
    ├── run.json               backend, flags, timestamp, IR levels
    ├── raw_pass_dump.txt      verbatim -print-after-all stderr
    └── compile_log.txt        the compile commands and their output
```

### Only hardware-relevant pass bodies are saved

A real templated kernel runs **~1,800 passes**. The frontend and middle-end
ones are target-independent clean-up that says nothing about the machine code
you end up running, so by default their IR is **not** written to disk — on the
conv kernel that skips 1,357 of 1,759 bodies.

They are still listed in `COMPILER_PASSES.txt`, marked `(body not saved)`, so
the record of what ran stays complete. Pass `--all-phases` to keep everything.

Because of this the diff view's "Before" pane is the previous *saved* pass; it
tells you when passes were skipped in between.

### `raw_pass_dump.txt` is large

It is the unprocessed `-print-after-all` stderr — 161 MB for the conv kernel,
the biggest thing in the directory. Nothing reads it after collection, so
deleting it will not break the viewer. Keep it if you want to re-derive the
run without recompiling, or if you care about the functions that
`--filter-funcs` filtered out of the saved bodies. It gzips ~9x.

---

## Common options

```
--source PATH            kernel source to analyse                (required)
--config PATH            claudebolt.toml
--compile-commands PATH  compile_commands.json
--arch gfx1201           override the GPU arch
--opt -O3                override the optimisation level
-I DIR / -D NAME=VAL     extra includes / defines (repeatable)
--flag '-ffast-math'     extra compiler flag (repeatable)

--kernel NAME            kernel symbol of interest
--filter-funcs NAME      limit the pass dump to these functions
--block-threads 256      threads per block for the occupancy estimate

--artifacts DIR          artifacts root         (default ./artifacts)
--run-name NAME          subdirectory name      (default <kernel>_<timestamp>)
--serve [PORT]           serve after collecting (default port 8089)

--all-phases             also save frontend/middle-end pass IR
--module-scope           print the whole module after each pass
--no-mca --no-disasm --no-passes --no-viewer
--max-dump-mb 512        cap the streamed pass dump
--timeout 900            per-compile timeout
```

`--module-scope` is worth knowing about: without it LLVM prints each pass at
function scope, which omits the `!DILocation` table, so IR-level source
correlation inside the pass diff is unavailable. It makes dumps much larger.
The Source and Correlate tabs work either way.

---

## Reading the viewer

| Tab | Shows |
|---|---|
| **Passes** | Every saved pass; click one to diff it against the previous. Filter by IR level, pipeline phase, or name. |
| **Stages** | Final `.ll`, `.s`, disassembly and MCA report. |
| **Source** | Your source with a per-line count of the GCN instructions attributed to it. |
| **Correlate** | Source, LLVM IR and GCN side by side. Click a source line to see exactly what it became at each level. |
| **MCA** | Static throughput, port pressure, per-instruction cycles. |
| **Resources** | VGPR/AGPR/SGPR, LDS, scratch, spills and occupancy per kernel. |
| **Pass table** | `COMPILER_PASSES.txt`, including passes whose bodies were skipped. |
| **Compile log** | The exact commands claudebolt ran. |

Keyboard shortcuts in the Passes tab:

| Key | Action |
|---|---|
| `j` / `k`, arrows | next / previous pass |
| `H` | hide passes that changed nothing |
| `s` or `d` | toggle split vs unified diff |
| `c` | toggle source correlation in the diff |
| `/` | focus the search box |

The banner shows arch, register counts and occupancy, plus grouped warnings
for register spilling or exceeding the VGPR encoding cap.

---

## Troubleshooting

**`cannot determine compile flags for <file>`**
None of the three resolution routes worked. The error lists each one and what
was missing. Fastest fix is usually `--config examples/conv_hip.toml` adapted
to your include paths.

**Viewer tabs are empty, browser console shows failed fetches**
A large run being opened over `file://`. Serve it over HTTP instead.

**`no .amdgpu_metadata` in Resources**
The compile produced no code object — check the Compile log tab; the build
probably failed.

**Source or Correlate tab says there is no debug info**
The kernel was built without `-g`. claudebolt adds line-table flags itself,
but a `compile_commands.json` entry that strips them can defeat it.

**MCA tab unavailable**
`llvm-mca` is not on `PATH`. `run.sh` adds `/opt/rocm/lib/llvm/bin` and
`/usr/lib/llvm-18/bin`; if yours lives elsewhere, add it.

**Kernel names are unreadable mangled symbols**
No `llvm-cxxfilt` or `c++filt` on the host. Demangling is best-effort and
falls back to the raw symbol.

---

## Development

```bash
./dev.sh pytest -q               # full suite, in the container
pytest -q                        # unit tests, on the host
pytest -q -m "not integration"   # skip anything needing hipcc
```

`dev.sh` creates or starts a container named `claudebolt-dev` from the ROCm
image, mounts the host tree at `/workspace`, and hands file ownership back
to you on exit. Override with `CLAUDEBOLT_CONTAINER`, `CLAUDEBOLT_IMAGE` or
`CLAUDEBOLT_HOST_ROOT`.

Adding a backend means implementing the `Backend` ABC in
`claudebolt/backends/base.py` and registering it in `backends/__init__.py`.
Nothing in `collect.py` or `viewer.py` knows about hipcc — they consume only
the `RawDumps` contract.
