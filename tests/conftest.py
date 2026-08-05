"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(errors="replace")


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def print_after_all_small() -> str:
    return fixture_text("print_after_all_small.txt")


@pytest.fixture
def print_after_all_mixed_pm() -> str:
    return fixture_text("print_after_all_mixed_pm.txt")


@pytest.fixture
def module_scope_dump() -> str:
    return fixture_text("print_after_all_module_scope.txt")


@pytest.fixture
def kernel_asm() -> str:
    return fixture_text("kernel.s")


@pytest.fixture
def kernel_ll() -> str:
    return fixture_text("kernel.ll")


@pytest.fixture
def mca_out() -> str:
    return fixture_text("llvm_mca_out.txt")


@pytest.fixture
def mca_no_model() -> str:
    return fixture_text("llvm_mca_no_model.txt")


@pytest.fixture
def compile_commands_path() -> Path:
    return FIXTURES / "compile_commands.json"


def pytest_collection_modifyitems(config, items):
    """Auto-skip `integration` tests when the toolchain is missing."""
    if shutil.which("hipcc"):
        return
    skip = pytest.mark.skip(reason="hipcc not found; integration tests need the ROCm container")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
