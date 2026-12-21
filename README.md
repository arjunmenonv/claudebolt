# claudebolt

A Godbolt-style IR and assembly explorer **for GPU programming languages and
DSLs** — **HIP/C++**, **Triton**, **cuTile (`cuda.tile`)**, **CuTe-DSL
(`cutlass.cute`)**, and **Triton-TileIR** — targeting AMD (RDNA) and NVIDIA
(Ampere/Hopper/Blackwell, offline with no GPU required). Point it at a kernel
source file; it compiles the kernel, captures compiler passes, final IR/PTX/SASS
assembly, register/occupancy figures, optimization remarks, and analysis views,
and writes a self-contained `viewer.html` you can open locally or host on
GitHub Pages.

Five backends: **`hip`**, **`triton`**, **`cutile`**, **`cute`**, and
**`triton-tileir`**.

## Feature support matrix

Legend: **Yes** = supported and tested, **Partial** = works with caveats (see
notes), **N/A** = vendor-specific tab hidden for the other vendor.

| Tab / feature | HIP/C++ (AMD) | Triton (AMD) | Triton (NVIDIA) | cuTile (NVIDIA) | CuTe-DSL (NVIDIA) | Triton-TileIR (NVIDIA) |
|---|---|---|---|---|---|---|
| IR pass viewer (**Passes**, diff) | Yes (LLVM IR + MIR) | Yes (ttir, ttgir, llir, llvm, mir) | Yes | Yes (11 cuTile + TileIR) | Yes (CuTe / NVGPU / NVVM MLIR) | Yes (TTIR + TileIR) |
| Final IR / asm / binary (**Stages**) | Yes (`.ll`, `.s`, `llvm-objdump`) | Yes (GCN) | Yes (PTX, SASS) | Yes (cuTile, TileIR, SASS) | Yes (CuTe, PTX, SASS) | Yes (TTIR, TileIR, SASS) |
| **Source** (per-line instruction counts) | Yes | Yes | Yes | Yes | Yes | Yes |
| **Correlate** (3-pane bidirectional) | Yes (`Src ↔ LLVM ↔ GCN`) | Yes (`Src ↔ LLVM ↔ GCN`) | Yes (`Src ↔ PTX ↔ SASS`) | Yes (`Src ↔ TileIR ↔ SASS`) | Yes (`Src ↔ PTX ↔ SASS`) | Yes (`Src ↔ TileIR ↔ SASS`) |
| **SASS Control** (`parseCtrl` + BB CFG) | N/A | N/A | Yes | Yes | Yes | Yes |
| **Resources** (regs, spills, occupancy) | Yes (WGP) | Yes (WGP) | Yes (SM + Liveness SVG) | Yes (SM + Liveness SVG + Remarks) | Yes (SM + Liveness SVG) | Yes (SM + Liveness SVG + Remarks) |
| **MCA** (`llvm-mca`, region markers) | Yes | Yes | N/A | N/A | N/A | N/A |
| **Scheduler** (assertions `llc` DAG) | Yes | Untested (1) | N/A | N/A | N/A | N/A |
| **Pass table**, **Compile log** | Yes | Yes | Yes | Yes | Yes | Yes |
| Offline GPU-less compilation | Yes | No | No | Yes | Yes | Yes |
| Static web viewer / `.zip` upload | Yes | Yes | Yes | Yes | Yes | Yes |

1. Only exercised on HIP kernels. The AMD Scheduler tab marks its region with `# LLVM-MCA-BEGIN/-END`; it needs an assertions-enabled `llc` and is opt-in via `--debug-machine-scheduler`.
2. NVIDIA SASS Control bits decode **only** Triton's MIT `disasm.py` `parseCtrl` fields (`stall`, `yld`, `wrtdb`, `readb`, `watdb`) paired with vendor tools (`nvdisasm -c -gi -gp -hex`, `nvdisasm -c -plr -lrm=narrow`, `nvdisasm -c -bbcfg -poff`, `nvdisasm --emit-json --annotate`, `cuobjdump -res-usage`, `ptxas -v2`, `tileiras --remarks=all --remark-format=yaml`).

---

## NVIDIA backends (offline, no GPU required)

Using `./cuda.sh` (wraps the `torch-ngc2611` container with CUDA 13.5, `cuda-tile`, `nvidia-cutlass-dsl`, and isolated `/usr/local/bin/python-triton-tileir`), you can compile cubins and inspect every artifact with zero NVIDIA GPU attached:

```bash
# cuTile (TileIR + TMA/TensorCore remarks + SASS)
claudebolt --backend cutile --arch sm_100a --source examples/cutile_gemm.py

# CuTe-DSL (CuTe/NVGPU/NVVM MLIR passes + PTX <-> SASS correlation)
claudebolt --backend cute --arch sm_100a --source examples/cute_blackwell_gemm.py

# Triton-TileIR (ENABLE_TILE=1 via CLAUDEBOLT_TRITON_PYTHON)
CLAUDEBOLT_TRITON_PYTHON=/usr/local/bin/python-triton-tileir \
  claudebolt --backend triton-tileir --arch sm_100a --source examples/triton_tileir_matmul.py
```

### Region markers (`# CLAUDEBOLT-BEGIN` / `# CLAUDEBOLT-END`)

All three Python DSLs support comment markers (plus `# LLVM-MCA-BEGIN` / `# LLVM-MCA-END` aliases) with zero AST rejections and zero scheduling perturbation:

```python
# CLAUDEBOLT-BEGIN mainloop
for k in range(num_k):
    ...
# CLAUDEBOLT-END mainloop
```

Lines propagate via compiler debug info (`#loc` → `.loc` → `nvdisasm -gi` inline stacks) into `sass.json`. In the **SASS Control** tab, picking a region offers both **Enclosing BB(s)** (every `nvdisasm -bbcfg` basic block containing an attributed PC, with exact `attr / total (line-0, other)` coverage) and **Attributed only**.

### Caveat on `--debug-tileiras`

Production CUDA 13.5 `tileiras` removed `--print-before-all` and added `--remarks=all --remark-format=yaml` (captured automatically into `remarks.json`). Passing `--debug-tileiras /usr/local/bin/tileiras-debug` is strictly opt-in and non-fatal: empirically, older `tileiras` (`13.1`/`13.2`) `--print-before-all` dumps only the **host-side callback LLVM module** (`@__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE`), **not** the GPU device lowering pipeline.

### Cross-tool consistency auditor (`scripts/audit_run.py`)

Verify any collected run against raw vendor tool outputs (`cuobjdump -res-usage`, `nvdisasm --emit-json`, BB coverage sums, correlation bounds, and zero external URLs in `viewer.html`):

```bash
python3 scripts/audit_run.py --strict artifacts/cutile_gemm
```

### GitHub Pages hosting & blog-post embedding (`arjunmenonv.github.io/claudebolt`)

`claudebolt.web` builds a zero-CDN static site (`docs/`) reusing the exact same viewer engine as `viewer.html`. Users can pick curated runs, drag-and-drop any `.zip` archive (decoded 100% client-side via browser-native `DecompressionStream('deflate-raw')`), or embed runs directly inside blog posts:

```bash
# Export a portable pruned .zip bundle (excludes raw_pass_dump.txt and *.cubin)
python3 -m claudebolt.web export artifacts/cutile_gemm --zip cutile_gemm.zip

# Rebuild docs/ with curated runs for GitHub Pages
python3 -m claudebolt.web build --out docs \
  --run artifacts/cutile_gemm=cutile-gemm \
  --run artifacts/cute_blackwell_gemm=cute-blackwell-gemm \
  --run artifacts/triton_tileir_matmul=triton-tileir-matmul
```

Enable **Settings → Pages → Source: GitHub Actions** once on GitHub; `.github/workflows/pages.yml` deploys `docs/` automatically. To embed any run and tab in a blog post:

```html
<iframe src="https://arjunmenonv.github.io/claudebolt/?run=cute-blackwell-gemm&tab=sass&embed=1"
        width="100%" height="760" style="border:1px solid #45475a;border-radius:8px"
        loading="lazy"></iframe>
```

The design rationale lives in [`DESIGN.md`](DESIGN.md). This file is about
running it.

---

## Contents

- [Feature support matrix](#feature-support-matrix)
- [NVIDIA backends (offline, no GPU required)](#nvidia-backends-offline-no-gpu-required)
  - [Region markers (`# CLAUDEBOLT-BEGIN` / `# CLAUDEBOLT-END`)](#region-markers-claudebolt-begin--claudebolt-end)
  - [Caveat on `--debug-tileiras`](#caveat-on---debug-tileiras)
  - [Cross-tool consistency auditor (`scripts/audit_run.py`)](#cross-tool-consistency-auditor-scriptsaudit_runpy)
  - [GitHub Pages hosting & blog-post embedding (`arjunmenonv.github.io/claudebolt`)](#github-pages-hosting--blog-post-embedding-arjunmenvgithubioclaudebolt)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Telling claudebolt how to compile your kernel](#telling-claudebolt-how-to-compile-your-kernel)
- [Triton kernels](#triton-kernels)
- [Opening the viewer](#opening-the-viewer)
  - [Viewing an already-collected artifact directory](#viewing-an-already-collected-artifact-directory)
  - [Pruning a run to fewer kernel instantiations](#pruning-a-run-to-fewer-kernel-instantiations)
- [What lands in the artifacts directory](#what-lands-in-the-artifacts-directory)
- [Common options](#common-options)
- [Reading the viewer](#reading-the-viewer)
- [Static assembly statistics](#static-assembly-statistics)
- [Code structure](#code-structure)
- [Contributing & adding a backend](#contributing--adding-a-backend)
- [Troubleshooting](#troubleshooting)
- [Development](#development)

---

## Requirements

| Need | Why | Without it |
|---|---|---|
| `hipcc` (ROCm) | compiles HIP kernels | the `hip` backend won't work |
| `triton` | compiles Triton kernels (AMD or NVIDIA) | the `triton` backend won't work |
| CUDA toolkit (`nvdisasm`, `cuobjdump`, `ptxas`, `tileiras`) | NVIDIA cubin/SASS, liveness, BB CFG, resources, remarks | NVIDIA analysis/backends unavailable |
| `cuda-tile` (`cuda.tile`) | compiles cuTile kernels offline | the `cutile` backend won't work |
| `nvidia-cutlass-dsl` (`cutlass.cute`) | compiles CuTe-DSL kernels offline | the `cute` backend won't work |
| `triton-tileir` (`ENABLE_TILE=1`) | compiles Triton-TileIR kernels offline | the `triton-tileir` backend won't work |
| Python 3.11+ | `tomllib` for `claudebolt.toml` | won't start |
| `llvm-mca` | AMD static cycle estimates | MCA tab says unavailable |
| `llvm-objdump` | AMD disassembly stage | Disassembly stage missing |
| `llvm-cxxfilt` or `c++filt` | demangles kernel names | mangled names shown |
| an **assertions-enabled** `llc` | AMD machine-scheduler trace (`--debug-machine-scheduler`) | Scheduler tab skipped with a note |

There are no Python dependencies beyond the standard library.

Only *collection* needs a toolchain. Analysis, the local viewer, and the static
GitHub Pages web app need neither ROCm, CUDA, nor Triton, so artifacts collected
on a GPU box or container open anywhere.

The toolchains can come from containers, which the wrapper scripts manage
(see [Development](#development)):

| Script | Container | Use for |
|---|---|---|
| `./dev.sh` | ROCm (`hipcc`) | the `hip` backend |
| `./triton.sh` | `rocm/pytorch` (torch + Triton) | the `triton` backend (AMD) |
| `./cuda.sh` | `torch-ngc2611` (CUDA 13.5 + `cuda-tile` + `cutlass-dsl` + `triton-tileir`) | `cutile`, `cute`, `triton-tileir`, NVIDIA `triton` |

---

## Installation

claudebolt needs Python 3.11 or newer and has no third-party dependencies.

```bash
pip install -e .
claudebolt --source kernel.cpp      # same as: python3 -m claudebolt --source kernel.cpp
```

You can also run it straight from a checkout with `python3 -m claudebolt`.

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

## Triton kernels

A Triton kernel is compiled from inside Python, not by a compiler binary, so
the `triton` backend takes a Python **script** rather than a translation unit
and runs it:

```bash
./triton.sh python3 -m claudebolt --backend triton --source examples/triton_add.py
```

The script must actually launch the kernel — compilation happens on first
launch. Anything after that is optional; a correctness check is a good idea
since you are looking at the code it generated.

### What you get

A Triton compile runs *two* pipelines back to back, and both are captured:

| Level | What it is |
|---|---|
| `ttir` | Triton IR, before the GPU knows about it |
| `ttgir` | Triton GPU IR — layouts, coalescing, pipelining, MFMA selection |
| `llir` | after conversion to the LLVM dialect |
| `llvm` / `mir` | LLVM's own pipeline, down to GCN |

For the vector add in `examples/` on gfx1201 that is 343 passes. The Python
source is correlated against both LLVM IR and the final assembly, so the
Source and Correlate tabs work the same as they do for HIP.

Register and occupancy figures come from the generated assembly, and Triton's
own launch-config facts (`num_warps`, `num_stages`, shared bytes) are merged in
alongside — they appear nowhere in the assembly.

### How it works, and why it matters

claudebolt never imports Triton. It runs your script as a subprocess with
Triton's dump switches enabled and a private `TRITON_CACHE_DIR`, then reads the
IR back out of that cache. Two consequences:

- **Artifacts outlive the environment.** Nothing downstream of collection needs
  Triton or a GPU, so a run collected on a GPU box opens anywhere.
- **Runs are reproducible.** `TRITON_ALWAYS_COMPILE=1` is set for you.
  Otherwise a warm cache gives you a script that ran fine and an empty pass
  timeline.

### Options

| Flag | Effect |
|---|---|
| `--kernel NAME` | pick a kernel when the script compiles several (default: the largest) |
| `--flag ARG` | passed through to the script's `argv` |
| `--timeout N` | raise if the script is slow to compile (default 900s) |

Selecting a kernel that was not compiled lists the ones that were.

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

### Viewing an already-collected artifact directory

If you have an existing run directory (collected on another machine, or from an
earlier session), just point the server at its parent:

```bash
# serve a single run by pointing --artifacts at its parent
python3 -m claudebolt.serve 8089 --artifacts /path/to/artifacts
#  -> http://localhost:8089/<run_name>/viewer.html

# example: you have artifacts/conv_kernel_20260809_074528/
python3 -m claudebolt.serve 8089 --artifacts artifacts
#  -> http://localhost:8089/conv_kernel_20260809_074528/viewer.html
#  -> http://localhost:8089/latest/viewer.html   (if the latest symlink exists)
```

No toolchain, GPU or container is needed — the server and viewer are pure
Python + browser JS.

### Pruning a run to fewer kernel instantiations

A templated kernel can produce hundreds of instantiations (the conv kernel
has 320), bloating every tab.  To slice an existing run down to the configs you
care about:

```bash
python3 -m claudebolt.prune artifacts/conv_kernel_20260809_074528 \
        --keep Tile_CW32_KW32_KB64
```

This matches the fragment against the *demangled* kernel name, then rewrites
`stage_final.{ll,s,disasm}`, `resources.json`, `correlation.json` and
`viewer.html` in place — no recompile.  Repeatable and comma-separated:

```bash
python3 -m claudebolt.prune artifacts/latest --keep KB64,KB32
```

At collection time, `--keep` does the same thing and also limits the pass dump:

```bash
./dev.sh ./run.sh --source kernel.cpp --config conv_hip.toml --keep Tile_CW32_KW32_KB64
```

---

## What lands in the artifacts directory

```
artifacts/
├── latest -> <run_name>       relative symlink, updated each run
└── <run_name>/
    ├── viewer.html            open this (self-contained local viewer)
    ├── COMPILER_PASSES.txt    every pass that ran, in order
    ├── 004_llvm_<Pass>.ll     per-pass IR (or .mlir / .cutile), hardware phases only
    ├── 1201_mir_<Pass>.mir
    ├── stage_final.ll         AMD: final LLVM IR
    ├── stage_final.s          AMD: final GCN assembly
    ├── stage_final.disasm     AMD: llvm-objdump of the code object
    ├── stage_final.mca        AMD: llvm-mca report
    ├── stage_final.cutile     NVIDIA cuTile: final cuTile IR
    ├── stage_final.cute       NVIDIA CuTe-DSL: final CuTe MLIR
    ├── stage_final.tileir     NVIDIA TileIR: final TileIR MLIR
    ├── stage_final.ptx        NVIDIA: final PTX
    ├── stage_final.sass       NVIDIA: nvdisasm -c -gi -gp -hex disassembly
    ├── sources/               copies of the sources the debug info names
    ├── sources.json           source index + per-line instruction counts + regions
    ├── correlation.json       3-pane bidirectional line maps (+ ptx_to_sass / sass_to_ptx)
    ├── resources.json         AMD WGP or NVIDIA SM resources & occupancy per kernel
    ├── sass.json              NVIDIA: parseCtrl bits, -plr liveness, -bbcfg, regions
    ├── remarks.json           NVIDIA TileIR: parsed tileiras --remarks=all YAML
    ├── mca.json               AMD: parsed MCA summary
    ├── scheduler.json         AMD: machine-scheduler SU-DAG (--debug-machine-scheduler)
    ├── run.json               backend, flags, timestamp, IR levels, tool_versions
    ├── raw_pass_dump.txt      verbatim compiler dump (excluded from web zips by default)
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
--backend NAME           hip (default), triton, cutile, cute, or triton-tileir
--arch ARCH              override the GPU arch (e.g. gfx1201, sm_100a)
--std c++17              override the C++ standard
--opt -O3                override the optimisation level
-I DIR / -D NAME=VAL     extra includes / defines (repeatable)
--flag '-ffast-math'     extra compiler flag (repeatable)

--kernel NAME            kernel symbol of interest
--keep FRAGMENT          keep only instantiations matching FRAGMENT (repeatable)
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
--debug-tileiras PATH    opt-in older tileiras for --print-before-all (host callback LLVM only)
--min-tileiras-match F   opcode-match threshold for --debug-tileiras verification
--debug-machine-scheduler  add the AMD Scheduler tab (needs an assertions llc)
--sched-llc PATH         the assertions llc to use for the above
--require-matching-llc   skip the Scheduler tab unless the debug llc has the
                         same LLVM major version as the compiler
--sched-llc-arg FLAG     extra backend flag for the debug llc (repeatable)
```

`--module-scope` is worth knowing about: without it LLVM prints each pass at
function scope, which omits the `!DILocation` table, so IR-level source
correlation inside the pass diff is unavailable. It makes dumps much larger.
The Source and Correlate tabs work either way.

### Annotating regions for MCA analysis

By default, claudebolt auto-detects the mainloop by finding the largest
back-edge loop in the assembly.  This is a heuristic and may not match the
actual hot region.  For precise control, mark the region in your HIP source
with the standard `llvm-mca` markers:

```cpp
asm volatile("# LLVM-MCA-BEGIN mainloop");
for (int row = start_row; row < end_row; ++row) {
    load_row(row);
    __syncthreads();
    compute_row(row);
    scatter_results();
    __syncthreads();
}
asm volatile("# LLVM-MCA-END mainloop");
```

These compile to assembly comments that survive all optimisation passes.
When claudebolt finds `# LLVM-MCA-BEGIN` / `# LLVM-MCA-END` in the assembly,
it uses exactly that region for `llvm-mca` analysis — no heuristic, no
warning.  Without markers, the MCA tab shows a yellow banner noting the region
was auto-selected.

Multiple named regions are supported: each is analysed independently and the
MCA tab shows a **region selector** to switch between them (the first is shown
by default).  Nested markers work (they use a stack).  The markers have zero
runtime cost — they emit only an assembly comment.

### Machine-scheduler view (`--debug-machine-scheduler`)

The MCA tab tells you *how many* cycles the mainloop costs; the **Scheduler**
tab tells you *why* the instructions ended up in that order.  With
`--debug-machine-scheduler`, claudebolt re-runs LLVM's machine scheduler over
the collected `stage_final.ll` and captures its `-debug-only=machine-scheduler`
trace: for every basic block inside the `# LLVM-MCA-BEGIN/-END` span it records
the SU (schedule-unit) dependency DAG, each node's model **latency**, **depth**
and **height** (height is the critical-path distance to the region bottom — the
nodes to watch), the register-pressure delta, and the scheduler's pick-by-pick
decisions (which nodes were ready, the candidates it compared, and why it chose
one). The same `# LLVM-MCA-BEGIN` markers scope this tab, so it lines up with
MCA. Clicking a node with debug info jumps to the Correlate tab at that source
line.

This needs an **assertions-enabled** `llc`: the release ROCm `llc` is built
without assertions and has no `-debug-only`, so it produces no trace and the tab
is skipped with a note. Point claudebolt at a debug/assertions build one of two
ways:

```bash
export CLAUDEBOLT_SCHED_LLC=/path/to/assertions/bin/llc   # or:
claudebolt --source k.hip --debug-machine-scheduler --sched-llc /path/to/llc
```

Because that assertions `llc` is a *different build* from the release compiler
that produced the shipped `stage_final.s`, the tab shows a **verification
badge**: it re-emits the mainloop with the debug `llc` and reports how closely
its final assembly matches the shipped one (opcode-sequence similarity). A high
percentage means the debug scheduler is representative of what really shipped;
a low one warns you to treat the ordering as approximate. On the reference
kernel this is ~93%.

You can also add the tab to an **already-collected** run without recompiling:

```bash
python3 -m claudebolt.scheduler artifacts/<run> --llc /path/to/assertions/llc
```

---

## Reading the viewer

| Tab | Shows |
|---|---|
| **Passes** | Every saved pass across LLVM, MIR, cuTile, CuTe MLIR, NVGPU, NVVM, TTIR, and TileIR; click one to diff against the previous. Resolves both LLVM `!DILocation` and MLIR `#loc` / `#cuda_tile.di_loc` for source interleaving (`c`). |
| **Stages** | Final stage artifacts (AMD: `.ll`, `.s`, `.disasm`, `.mca`; NVIDIA: `.cutile`/`.cute`/`.ttir`, `.tileir`, `.ptx`, `.sass`) with per-kernel variant filtering. |
| **Source** | Your source with a per-line count of the machine instructions attributed to it. |
| **Correlate** | Dynamic 3-pane bidirectional view (`Source ↔ LLVM IR ↔ GCN`, `Source ↔ PTX ↔ SASS` with direct `nvdisasm -gp` PTX↔SASS pivot, or `Source ↔ TileIR ↔ SASS`) plus marked-region quick-jump dropdown. Drag dividers to resize or toggle panes. |
| **SASS Control** | *(NVIDIA)* Decoded Triton MIT `parseCtrl` control bits (`stall`, `yld`, `wrtdb`, `readb`, `watdb`), same-BB barrier click highlighting (`Wr`/`Rd`/`Wait`), `# CLAUDEBOLT-BEGIN/-END` region filter (**Enclosing BB(s)** vs **Attributed only** + exact coverage badge), class/BB/barrier/stall filters, click-to-Correlate links, and inline SVG **`nvdisasm` BB CFG** with `copy .dot` / `save SVG`. |
| **MCA** | *(AMD)* Static throughput, port pressure, per-instruction cycles, and region selector. |
| **Scheduler** | *(AMD, opt-in)* LLVM machine scheduler SU-DAG, latency/depth/height, register-pressure deltas, decision log, inline SVG graph, and `copy .dot`. |
| **Resources** | AMD WGP (`VGPR`/`AGPR`/`SGPR`/`LDS`) or NVIDIA SM (`regs`, `peak_live_gpr`/`ugpr`, `shared`, `spills`, occupancy) tables, plus NVIDIA inline SVG **Live Register Pressure Profile** (`nvdisasm -plr -lrm=narrow`) and filterable **TileIR Optimization Remarks** (`tileiras --remarks=all`). |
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

Any scrollable pane — a Stages view, either Correlate pane, or the MCA tables —
takes **Ctrl+F** (⌘F) for an in-pane find with match highlighting and prev/next
navigation; Escape closes it.

The banner shows arch, register counts and occupancy, plus grouped warnings
for register spilling or exceeding the VGPR encoding cap.

---

## Static assembly statistics

`scripts/amdgpu_asm_stats.py` turns claims like "the drain block got split and
interleaved" into reproducible numbers. It is pure stdlib and needs no toolchain.
Inputs are one or more of: a claudebolt run directory (uses its
`stage_final.s`), a raw `stage_final.s`, or an `mca.json`. It reports:

- **Basic-block inventory** — block count, size histogram, largest blocks, and a
  role tag per block (`mma`, `mma+mem`, `lds`, `global`, `control`, `valu`,
  `salu`) derived from its instruction mix.
- **Branch and EXEC-mask inventory** — `s_cbranch_*`, `s_branch` and the
  `s_*saveexec` / exec-restore pairs that implement `if (cond)` masking.
- **Region instruction-class mix** — MMA / DOT / LDS / GLOBAL / VALU / SALU /
  EXEC / BRANCH / WAIT / BARRIER counts for the chosen region.
- **MMA <-> memory interleaving** — per-MMA distance to the nearest LDS and
  GLOBAL op, the longest run of MMA ops with no memory op between them, and the
  number of LDS / GLOBAL / VALU ops after the last MMA (the drain tail).

Regions are selected with the same logic as the MCA tab (`# LLVM-MCA-BEGIN`
markers, then the auto-detected mainloop, then the whole kernel).

```bash
python3 scripts/amdgpu_asm_stats.py artifacts/latest                  # table
python3 scripts/amdgpu_asm_stats.py artifacts/latest --list-kernels   # kernel labels
python3 scripts/amdgpu_asm_stats.py artifacts/latest --kernel <mangled> --region mainloop --json
python3 scripts/amdgpu_asm_stats.py --compare artifacts/base artifacts/new
```

| Flag | Effect |
|---|---|
| `--kernel LABEL` | mangled kernel label to scope to (default: first) |
| `--region R` | `auto` (default), `mainloop`, `kernel`, or `marker:NAME` |
| `--window N` | adjacency window in instructions (default 4) |
| `--compare` | diff exactly two inputs on the headline metrics |
| `--list-kernels` | list kernel labels and exit |
| `--json` | emit JSON instead of a table |

---

## Code structure

claudebolt is one Python package with no third-party dependencies. The design
splits cleanly into a **collection** half (needs the toolchain) and an
**analysis + viewer** half (needs neither), joined by the `RawDumps` contract
and the on-disk artifact layout. Adding a compiler means writing one `Backend`;
nothing downstream changes.

```text
claudebolt/
├── cli.py              argument parsing; the `python3 -m claudebolt` entry point
├── collect.py          drives a Backend, writes the artifact directory + symlink
├── backends/
│   ├── base.py         the Backend ABC + Opts / RawDumps dataclasses
│   ├── __init__.py     lazy registry of all 5 backends
│   ├── hip_llvm.py     hipcc: flag resolution, -print-after-all, objdump, mca
│   ├── triton.py       Triton subprocess runner (AMD, NVIDIA, Triton-TileIR)
│   ├── cutile.py       cuTile (cuda.tile) subprocess shim + TileIR + tileiras
│   ├── cute_dsl.py     CuTe-DSL (cutlass.cute) clone-based stepped MLIR PassManager
│   └── nvidia_tools.py shared nvdisasm / cuobjdump / tileiras runner
├── parse_passes.py     split a raw pass dump into NNN_<level>_<pass>.<ext> files
├── pipeline.py         classify a pass as frontend/middle/target-ir/isel/codegen
├── resources.py        AMD .amdgpu_metadata (WGP) + NVIDIA cuobjdump/ptxas (SM) models
├── sass.py             Triton MIT parseCtrl, nvdisasm (-gi/-plr/-bbcfg/json), remarks, regions
├── mca.py              run + parse llvm-mca (AMD, graceful unavailable path)
├── scheduler.py        parse llc -debug-only=machine-scheduler trace (AMD)
├── prune.py            slice a run's artifacts down to a subset of kernel instantiations
├── debuginfo.py        source ↔ IR/PTX/TileIR ↔ GCN/SASS correlation + region markers
├── viewer.py           single-source-of-truth HTML/CSS/JS renderer (ArtifactStore)
├── web.py              portable .zip exporter + static GitHub Pages builder (docs/)
└── serve.py            no-cache static server rooted at artifacts/
scripts/
├── audit_run.py        pure-stdlib cross-tool consistency auditor (--strict)
└── amdgpu_asm_stats.py static basic-block / branch / MMA-interleaving stats for AMDGPU asm
guides/                 contributor & architecture guides (kept outside GitHub Pages docs/)
docs/                   generated static GitHub Pages site (`docs/index.html` + `docs/runs/`)
examples/               sample kernels and configs (see examples/README.md)
```

**The contract between the halves** lives in `backends/base.py`:

- **`Opts`** — everything a backend needs to run: source, arch, flags, timeouts,
  and a free-form `backend_options` dict for backend-specific knobs.
- **`RawDumps`** — everything a backend produces: the raw per-pass dump text and
  its marker dialect (`pass_dump_format`), the final-stage artifacts keyed by
  extension (`stages`), resource stats, MCA, per-level file extensions, and an
  optional `level_classifier` callback that refines each pass's IR level.

**Data flow for one run:**

```
cli → collect.run(backend, opts)
        backend.collect(opts) ................ RawDumps        (toolchain half)
        parse_passes.split_dump(raw_dump) .... NNN_*.<ext> + COMPILER_PASSES.txt
        debuginfo.build_source_index/…       . sources.json + correlation.json
        (resources.json / mca.json written straight from RawDumps)
        viewer.generate(run_dir) ............. viewer.html     (analysis half)
```

The split is enforced, not just conventional: `viewer.py`, `collect.py` and
`parse_passes.py` import no backend and no toolchain, so a run collected on a
GPU box regenerates its viewer on a laptop. A test
(`test_analysis_does_not_import_triton`) guards this.

**Pass-dump dialects** `parse_passes` understands: `llvm` (`*** IR Dump After
… ***`), `mlir` (`// -----// IR Dump Before … //----- //`), and `mixed` — a
single stream carrying an MLIR pipeline followed by LLVM's, which is exactly
what a Triton compile emits.

---

## Contributing & adding a backend

Contributions are welcome! See:

- [`CONTRIBUTING.md`](CONTRIBUTING.md) — dev loop, architecture rules, fixture & test discipline
- [`guides/Architecture.md`](guides/Architecture.md) — data flow, module map, `ArtifactStore`, artifact layout
- [`guides/AddingABackend.md`](guides/AddingABackend.md) — step-by-step checklist for adding a new compiler or DSL backend
- [`guides/NvidiaBackends.md`](guides/NvidiaBackends.md) — cuTile, CuTe-DSL, Triton-TileIR, markers, and vendor-tool quirks
- [`examples/README.md`](examples/README.md) — index of all sample kernels and commands
- [`DESIGN.md`](DESIGN.md) — v1 design record and v2 NVIDIA/web architecture summary

---

## Troubleshooting

**`cannot determine compile flags for <file>`**
None of the three resolution routes worked. The error lists each one and what
was missing. Fastest fix is usually `--config examples/conv_hip.toml` adapted
to your include paths.

**Viewer tabs are empty, browser console shows failed fetches**
A large run being opened over `file://`. Serve it over HTTP with `make serve`
(`python3 -m claudebolt.serve 8089`), or export a `.zip` and drop it into
`docs/index.html` (`make serve-web`).

**`triton-tileir` cannot find `triton_tileir` / `ENABLE_TILE`**
Set `CLAUDEBOLT_TRITON_PYTHON=/usr/local/bin/python-triton-tileir` (inside
`./cuda.sh`).

**`--debug-tileiras` prints only host LLVM IR (`@__CUDA_TILEIR_FUNC_ON_ARGUMENTS_CHANGE`)**
Expected on older `tileiras` (`13.1`/`13.2`) wheels. CUDA 13.5 `tileiras`
removed `--print-before-all` and exposes `--remarks=all --remark-format=yaml`
instead (captured automatically in `remarks.json`).

**`no .amdgpu_metadata` in Resources**
The compile produced no code object — check the Compile log tab; the build
probably failed.

**Source or Correlate tab says there is no debug info**
The kernel was built without `-g` / `--lineinfo`. claudebolt adds line-table
flags itself, but a `compile_commands.json` entry that strips them can defeat
it.

**MCA tab unavailable**
`llvm-mca` is not on `PATH`. `run.sh` adds `/opt/rocm/lib/llvm/bin` and
`/usr/lib/llvm-18/bin`; if yours lives elsewhere, add it.

**Kernel names are unreadable mangled symbols**
No `llvm-cxxfilt` or `c++filt` on the host. Demangling is best-effort and
falls back to the raw symbol.

---

## Development

```bash
make help                        # list all targets
make install                     # editable install with pytest
make test                        # unit tests on host (no GPU/toolchain)
make check                       # unit tests + docs/index.html zero-CDN & JS syntax checks
make serve-web                   # preview docs/ at http://localhost:8090
./dev.sh pytest -q               # full suite, in the ROCm container
./triton.sh pytest -q            # full suite, in the Triton container
./cuda.sh pytest -q              # full suite, in the CUDA 13.5 container (offline)
```

The unit tests need no GPU or compiler and cover the parsers, classifiers,
flag resolution, resource/occupancy maths, SASS control-bit decoding, viewer
generation, web `.zip` exporter, and backend cache/dump handling. Only
`integration`-marked tests shell out to real compilers (`hipcc`, Triton,
`cuda.tile`, `cutlass.cute`, `nvdisasm`).

`dev.sh`, `triton.sh`, and `cuda.sh` manage Docker containers, mount the host
tree at `/workspace`, run your command, and hand file ownership back on exit.
Override defaults via environment variables:

| Variable | Meaning |
|---|---|
| `CLAUDEBOLT_CONTAINER` | name of the container to create or reuse |
| `CLAUDEBOLT_IMAGE` | Docker image the container is created from |
| `CLAUDEBOLT_HOST_ROOT` | host directory mounted into the container |
| `CLAUDEBOLT_PATH` | `PATH` inside the container |
| `CLAUDEBOLT_TRITON_PYTHON` | Python executable for `triton-tileir` |

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`guides/AddingABackend.md`](guides/AddingABackend.md) for contributor guidelines and backend extension instructions.
for a contributor guide.
