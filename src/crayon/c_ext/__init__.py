"""Native C/C++/CUDA/ROCm extension loaders for CRAYON."""

from __future__ import annotations

from typing import Optional, Tuple

_turbo_module: Optional[object] = None
_turbo_checked = False
_turbo_error: Optional[str] = None

_compiler_module: Optional[object] = None
_compiler_checked = False
_compiler_error: Optional[str] = None

_cuda_module: Optional[object] = None
_cuda_checked = False
_cuda_error: Optional[str] = None

_rocm_module: Optional[object] = None
_rocm_checked = False
_rocm_error: Optional[str] = None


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


def is_cuda_available() -> bool:
    global _cuda_checked, _cuda_module, _cuda_error
    if _cuda_checked:
        return _cuda_module is not None
    _cuda_checked = True
    try:
        from . import crayon_cuda as mod
        _ = mod.get_hardware_info()
        _cuda_module = mod
        return True
    except Exception as exc:
        _cuda_error = str(exc)
        return False


def is_rocm_available() -> bool:
    global _rocm_checked, _rocm_module, _rocm_error
    if _rocm_checked:
        return _rocm_module is not None
    _rocm_checked = True
    try:
        from . import crayon_rocm as mod
        info = mod.get_hardware_info()
        if isinstance(info, str) and "Device Not Found" in info:
            _rocm_error = info
            return False
        _rocm_module = mod
        return True
    except Exception as exc:
        _rocm_error = str(exc)
        return False


def get_available_backends() -> Tuple[str, ...]:
    backends = []
    if is_turbo_available():
        backends.append("cpu")
    if is_cuda_available():
        backends.append("cuda")
    if is_rocm_available():
        backends.append("rocm")
    return tuple(backends)


def get_backend_info() -> dict:
    turbo = get_turbo_backend()
    info = {
        "cpu": {
            "available": turbo is not None,
            "hardware": turbo.get_hardware_info() if turbo is not None else None,
            "error": _turbo_error,
        },
        "compiler": {
            "available": is_compiler_available(),
            "error": _compiler_error,
        },
        "cuda": {
            "available": is_cuda_available(),
            "hardware": _cuda_module.get_hardware_info() if _cuda_module else None,
            "error": _cuda_error,
        },
        "rocm": {
            "available": is_rocm_available(),
            "hardware": _rocm_module.get_hardware_info() if _rocm_module else None,
            "error": _rocm_error,
        },
    }
    return info


class _ModuleProxy:
    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name: str):
        mod = self._loader()
        if mod is None:
            raise ImportError(f"Native extension unavailable")
        return getattr(mod, name)


crayon_turbo = _ModuleProxy(get_turbo_backend)
crayon_cpu = crayon_turbo
crayon_compiler = _ModuleProxy(get_compiler_backend)

__all__ = [
    "crayon_turbo",
    "crayon_cpu",
    "crayon_compiler",
    "get_turbo_backend",
    "is_turbo_available",
    "get_turbo_error",
    "get_compiler_backend",
    "is_compiler_available",
    "get_compiler_error",
    "is_cuda_available",
    "is_rocm_available",
    "get_available_backends",
    "get_backend_info",
]
