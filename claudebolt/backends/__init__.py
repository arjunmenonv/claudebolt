"""Backend registry."""

from __future__ import annotations

from .base import Backend, ClaudeboltError, Opts, RawDumps

__all__ = ["Backend", "Opts", "RawDumps", "ClaudeboltError", "get_backend", "backend_names"]

# Lazily imported so that a broken/optional backend never blocks the others.
_REGISTRY: dict[str, tuple[str, str]] = {
    "hip": ("claudebolt.backends.hip_llvm", "HipLlvmBackend"),
    "triton": ("claudebolt.backends.triton", "TritonBackend"),
    "triton-tileir": ("claudebolt.backends.triton", "TritonTileIrBackend"),
    "cutile": ("claudebolt.backends.cutile", "CuTileBackend"),
    "cute": ("claudebolt.backends.cute_dsl", "CuteDslBackend"),
}


def backend_names() -> list[str]:
    return sorted(_REGISTRY)


def get_backend(name: str) -> Backend:
    """Instantiate a backend by name, or raise a clear error."""
    import importlib

    try:
        module_name, cls_name = _REGISTRY[name]
    except KeyError:
        raise ClaudeboltError(
            f"unknown backend {name!r}; available backends: {', '.join(backend_names())}"
        ) from None
    module = importlib.import_module(module_name)
    return getattr(module, cls_name)()
