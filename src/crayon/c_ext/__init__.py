"""Native C/C++ AVX2 extension loaders for CRAYON."""

from __future__ import annotations

from typing import Optional, Tuple

_turbo_module: Optional[object] = None
_turbo_checked = False
_turbo_error: Optional[str] = None

_compiler_module: Optional[object] = None
_compiler_checked = False
_compiler_error: Optional[str] = None


def get_turbo_backend() -> Optional[object]:
    global _turbo_checked, _turbo_module, _turbo_error
    if _turbo_checked:
        return _turbo_module
    _turbo_checked = True
    try:
        import crayon.c_ext.crayon_turbo as mod
        if hasattr(mod, "tokenize") and hasattr(mod, "load_dat"):
            _turbo_module = mod
        else:
            _turbo_error = "crayon_turbo missing required entry points"
    except ImportError as exc:
        _turbo_error = str(exc)
    return _turbo_module


def is_turbo_available() -> bool:
    return get_turbo_backend() is not None


def get_turbo_error() -> Optional[str]:
    get_turbo_backend()
    return _turbo_error


def get_compiler_backend() -> Optional[object]:
    global _compiler_checked, _compiler_module, _compiler_error
    if _compiler_checked:
        return _compiler_module
    _compiler_checked = True
    try:
        import crayon.c_ext.crayon_compiler as mod
        if hasattr(mod, "compile_dat") and hasattr(mod, "compile_dat_bytes"):
            _compiler_module = mod
        else:
            _compiler_error = "crayon_compiler missing required entry points"
    except ImportError as exc:
        _compiler_error = str(exc)
    return _compiler_module


def is_compiler_available() -> bool:
    return get_compiler_backend() is not None


def get_compiler_error() -> Optional[str]:
    get_compiler_backend()
    return _compiler_error


def get_available_backends() -> Tuple[str, ...]:
    return ("cpu",) if is_turbo_available() else ()


def get_backend_info() -> dict:
    turbo = get_turbo_backend()
    return {
        "cpu": {
            "available": turbo is not None,
            "hardware": turbo.get_hardware_info() if turbo is not None else None,
            "error": _turbo_error,
        },
        "compiler": {
            "available": is_compiler_available(),
            "error": _compiler_error,
        },
    }


class _ModuleProxy:
    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name: str):
        mod = self._loader()
        if mod is None:
            raise ImportError(f"Native extension unavailable")
        return getattr(mod, name)


crayon_turbo = _ModuleProxy(get_turbo_backend)
crayon_compiler = _ModuleProxy(get_compiler_backend)

__all__ = [
    "crayon_turbo",
    "crayon_compiler",
    "get_turbo_backend",
    "is_turbo_available",
    "get_turbo_error",
    "get_compiler_backend",
    "is_compiler_available",
    "get_compiler_error",
    "get_available_backends",
    "get_backend_info",
]
