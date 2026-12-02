"""XERV CRAYON: High-Throughput BYOV Tokenizer Engine."""

from __future__ import annotations

from .c_ext import (
    get_backend_info,
    is_compiler_available,
    is_cuda_available,
    is_rocm_available,
    is_turbo_available,
)
from .hf_compat import BatchEncoding
from .tokenizer import CrayonTokenizer, CrayonVocab

__version__ = "6.0.0"
__author__ = "Xerv Research Engineering Division"


def check_backends() -> dict:
    return {
        "cpu": is_turbo_available(),
        "compiler": is_compiler_available(),
        "cuda": is_cuda_available(),
        "rocm": is_rocm_available(),
    }


__all__ = [
    "__version__",
    "__author__",
    "CrayonTokenizer",
    "CrayonVocab",
    "BatchEncoding",
    "check_backends",
    "get_backend_info",
]
