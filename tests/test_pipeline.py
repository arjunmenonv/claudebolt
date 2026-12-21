"""Pipeline-phase classification tests.

The names below are taken from a real ``hipcc -print-after-all`` device compile
of the large WMMA convolution kernel (1,759 passes), so this doubles as documentation of
what actually shows up.
"""

from __future__ import annotations

import pytest

from claudebolt import pipeline as P


@pytest.mark.parametrize(
    "name",
    [
        "Annotation2MetadataPass",
        "ForceFunctionAttrsPass",
        "InferFunctionAttrsPass",
        "CoroEarlyPass",
        "LowerExpectIntrinsicPass",
        "MemProfRemoveInfo",
        "AssignmentTrackingPass",
        "EntryExitInstrumenterPass",
    ],
)
def test_frontend_passes(name):
    assert P.classify(name) == P.FRONTEND


@pytest.mark.parametrize(
    "name",
    [
        "SROAPass",
        "InstCombinePass",
        "GVNPass",
        "LICMPass",
        "SimplifyCFGPass",
        "InlinerPass",
        "LoopRotatePass",
        "IndVarSimplifyPass",
        "SLPVectorizerPass",
        "LoopVectorizePass",
    ],
)
def test_middle_end_passes(name):
    assert P.classify(name) == P.MIDDLE


@pytest.mark.parametrize(
    "name",
    [
        "AMDGPUPromoteAllocaPass",
        "AMDGPUAtomicOptimizerPass",
        "AMDGPULowerKernelArgumentsPass",
        "AMDGPUCodeGenPreparePass",
        "AMDGPUUnifyDivergentExitNodesPass",
        "SIAnnotateControlFlow",
        "StructurizeCFGPass",
        "InferAddressSpaces",
        "LoadStoreVectorizerPass",
        "AtomicExpandPass",
        "CodeGenPrepare",
        "Expand fp",
    ],
)
def test_target_ir_passes(name):
    assert P.classify(name) == P.TARGET_IR


@pytest.mark.parametrize(
    "name",
    [
        "AMDGPU DAG->DAG Pattern Instruction Selection",
        "Finalize ISel and expand pseudo-instructions",
        "IRTranslator",
        "Legalizer",
        "RegBankSelect",
        "InstructionSelect",
    ],
)
def test_isel_passes(name):
    assert P.classify(name, level="mir") == P.ISEL


@pytest.mark.parametrize(
    "name",
    [
        "SI Fold Operands",
        "SI Load Store Optimizer",
        "SI Memory Legalizer",
        "SI insert wait instructions",
        "Machine Instruction Scheduler",
        "Greedy Register Allocator",
        "Virtual Register Rewriter",
        "Post RA hazard recognizer",
        "Machine Copy Propagation Pass",
        "Branch Probability Basic Block Placement",
    ],
)
def test_codegen_passes(name):
    """Every MachineFunction pass is codegen, whatever it is called."""
    assert P.classify(name, level="mir") == P.CODEGEN


def test_si_prefixed_ir_pass_is_target_ir_not_codegen():
    """An SI* pass still running on LLVM IR belongs to the target-IR phase."""
    assert P.classify("SIAnnotateControlFlow", level="llvm") == P.TARGET_IR


def test_pass_arg_spelling_is_honoured():
    assert P.classify("Some Wrapper", level="llvm", arg="amdgpu-promote-alloca") == P.TARGET_IR
    assert P.classify("Some Wrapper", level="llvm", arg="si-memory-legalizer") == P.TARGET_IR


def test_mlir_levels_map_onto_the_same_phases():
    assert P.classify("Inliner", level="ttir") == P.MIDDLE
    assert P.classify("TritonGPUCoalesce", level="ttgir") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="tileir") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="cutile") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="cute") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="cute_nvgpu") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="nv_tileaa") == P.TARGET_IR
    assert P.classify("Canonicalizer", level="nv_tileas") == P.TARGET_IR
    assert P.classify("ConvertToLLVM", level="nvvm") == P.CODEGEN
    assert P.classify("ConvertToLLVM", level="llir") == P.CODEGEN


@pytest.mark.parametrize(
    ("name", "arg"),
    [
        ("NVPTXLowerArgs", ""),
        ("NVVMOptimizeForTarget", ""),
        ("CuTeToNVGPU", ""),
        ("CuteLayoutFold", ""),
        ("CudaTileLower", ""),
        ("TileIRFuse", ""),
        ("SomePass", "nvptx-lower-args"),
        ("SomePass", "nvvm-optimize"),
        ("SomePass", "cute-layout"),
        ("SomePass", "convert-cute-to-nvgpu"),
        ("SomePass", "cuda-tile-lower"),
        ("SomePass", "tileir-fuse"),
    ],
)
def test_nvidia_target_ir_passes(name, arg):
    assert P.classify(name, level="llvm", arg=arg) == P.TARGET_IR


def test_unknown_pass_falls_back_to_middle_end():
    assert P.classify("SomeBrandNewPass") == P.MIDDLE


def test_default_phases_are_the_hardware_ones():
    assert P.HARDWARE_PHASES == [P.TARGET_IR, P.ISEL, P.CODEGEN]
    assert P.FRONTEND not in P.HARDWARE_PHASES
    assert P.MIDDLE not in P.HARDWARE_PHASES
    # and every phase has a label for the chips
    assert set(P.PHASE_LABELS) == set(P.PHASES)
