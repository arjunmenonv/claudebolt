"""Classify a pass by where it sits in the compiler pipeline.

A device compile of one templated HIP kernel runs ~1,800 passes, and most of
them are language- or target-agnostic clean-up that says nothing about the
generated machine code.  LLVM's own pipeline gives a natural split:

``frontend``   IR-gen bookkeeping that clang emits before optimisation proper
               (``Annotation2Metadata``, ``ForceFunctionAttrs``, ``CoroEarly``).
``middle``     the target-independent optimiser: SROA, InstCombine, GVN, LICM,
               inlining, loop passes.  Legal for any target.
``target-ir``  IR passes that already know the GPU: everything AMDGPU/SI/GCN,
               plus the shared lowering passes that run off ``TargetMachine``
               (``StructurizeCFG``, ``InferAddressSpaces``, ``CodeGenPrepare``).
``isel``       instruction selection, IR -> MachineIR.
``codegen``    MachineFunction passes: scheduling, register allocation, spill
               insertion, ``SIInsertWaitcnts``, hazard recognition, peepholes.
               This phase decides the assembly you actually run.

`HARDWARE_PHASES` is what the viewer shows by default; the rest stay one chip
click away.
"""

from __future__ import annotations

import re

FRONTEND = "frontend"
MIDDLE = "middle"
TARGET_IR = "target-ir"
ISEL = "isel"
CODEGEN = "codegen"

#: pipeline order, for stable sorting and chip layout
PHASES = [FRONTEND, MIDDLE, TARGET_IR, ISEL, CODEGEN]

#: shown by default - the phases whose decisions are hardware-specific
HARDWARE_PHASES = [TARGET_IR, ISEL, CODEGEN]

PHASE_LABELS = {
    FRONTEND: "frontend",
    MIDDLE: "middle-end",
    TARGET_IR: "target IR",
    ISEL: "ISel",
    CODEGEN: "codegen",
}

#: clang/IR-gen bookkeeping, run before the optimiser has anything to say
_FRONTEND_NAMES = {
    "annotation2metadatapass",
    "annotationremarks",
    "assignmenttrackingpass",
    "coroconditionalwrapper",
    "coroearlypass",
    "entryexitinstrumenterpass",
    "forcefunctionattrspass",
    "inferfunctionattrspass",
    "lowerexpectintrinsicpass",
    "memprofremoveinfo",
    "memprofuseinfo",
    "rewritesymbolspass",
    "verifierpass",
}

#: GlobalISel pass names, matched exactly - `SI Memory Legalizer` is a codegen
#: pass, not the GlobalISel `Legalizer`, so substring matching will not do
_ISEL_NAMES = {
    "irtranslator",
    "legalizer",
    "localizer",
    "regbankselect",
    "instructionselect",
    "instruction select",
}

#: unambiguous SelectionDAG spellings
_ISEL_SUBSTRINGS = ("instruction selection", "dag->dag", "isel")

#: target-aware IR passes that are not spelled AMDGPU*/SI*/GCN*
_TARGET_IR_NAMES = {
    "atomicexpandpass",
    "callbrprepare",
    "codegenprepare",
    "dwarfehprepare",
    "expandlargedivrem",
    "expandlargefpconvert",
    "expandmemcmppass",
    "expandreductions",
    "expandvariadics",
    "expand fp",
    "fixirreducible",
    "flattencfgpass",
    "gcloweringpass",
    "indirectbrexpandpass",
    "inferaddressspaces",
    "interleavedaccess",
    "loadstorevectorizerpass",
    "lowerinvokepass",
    "lowerswitchpass",
    "preisel intrinsic lowering",
    "safestack",
    "scalarizemaskedmemintrin",
    "shadowstackgcloweringpass",
    "sjljehprepare",
    "stackprotector",
    "structurizecfgpass",
    "structurize control flow",
    "unify divergent exit nodes",
    "unifydivergentexitnodes",
    "pre isel intrinsic lowering",
    "lower ctors and dtors",
    "unifyloopexitspass",
    "winehprepare",
}

#: AMDGPU markers, matched on the *original* spelling.  ``SI`` needs care: it is
#: a prefix of ordinary passes like ``SimplifyCFGPass``, so it only counts when
#: followed by a capital or a word break (``SIFoldOperands``, ``SI Memory ...``).
_TARGET_PREFIX_RE = re.compile(
    r"^(?:AMDGPU|GCN|R600|SI(?=[A-Z0-9 _-])|NVPTX|NVVM|CuTe|Cute|CudaTile|TileIR)"
)

#: the same markers in ``(pass-arg)`` spelling, which is always lower-kebab
_TARGET_ARG_PREFIX_RE = re.compile(
    r"^(?:amdgpu|gcn|r600|si|nvptx|nvvm|cute|convert-cute|cuda-tile|tileir)-"
)

#: MLIR dialects map straight onto the same phases
_LEVEL_PHASE = {
    "ttir": MIDDLE,
    "cutile": TARGET_IR,
    "cute": TARGET_IR,
    "cute_nvgpu": TARGET_IR,
    "ttgir": TARGET_IR,
    "tileir": TARGET_IR,
    "nv_tileaa": TARGET_IR,
    "nv_tileas": TARGET_IR,
    "nvvm": CODEGEN,
    "llir": CODEGEN,
}


def _norm(name: str) -> str:
    return re.sub(r"[\s_-]+", " ", name).strip().lower()


def classify(name: str, level: str = "llvm", arg: str = "") -> str:
    """Return the pipeline phase of the pass called `name`.

    `level` is the IR level from the dump marker (``llvm`` / ``mir`` / an MLIR
    dialect) and `arg` the ``(pass-arg)`` spelling when LLVM printed one.
    """
    text = _norm(name)
    argt = _norm(arg)
    compact = text.replace(" ", "")

    is_ir = level != "mir"
    named_target = compact in _TARGET_IR_NAMES or text in _TARGET_IR_NAMES or argt in _TARGET_IR_NAMES
    if is_ir and named_target:
        # checked before ISel so `Pre-ISel Intrinsic Lowering`, which runs
        # *before* selection, is not swept up by the "isel" substring
        return TARGET_IR

    if text in _ISEL_NAMES or argt.replace("-", "") in _ISEL_NAMES:
        return ISEL
    if any(p in text or p in argt for p in _ISEL_SUBSTRINGS):
        return ISEL

    # MachineFunction passes are, by construction, codegen
    if level == "mir":
        return CODEGEN

    if _TARGET_PREFIX_RE.match(name.strip()) or _TARGET_ARG_PREFIX_RE.match(arg.strip().lower()):
        return TARGET_IR

    if compact in _FRONTEND_NAMES or text in _FRONTEND_NAMES:
        return FRONTEND

    if level in _LEVEL_PHASE:
        return _LEVEL_PHASE[level]

    return MIDDLE


__all__ = [
    "CODEGEN",
    "FRONTEND",
    "HARDWARE_PHASES",
    "ISEL",
    "MIDDLE",
    "PHASES",
    "PHASE_LABELS",
    "TARGET_IR",
    "classify",
]
