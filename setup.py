"""Build configuration for CRAYON native extensions."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from setuptools import Extension, find_packages, setup

VERSION = "6.0.0"


def get_extensions():
    extensions = []
    c_ext_dir = os.path.join("src", "crayon", "c_ext")
    is_win = platform.system() == "Windows"
    is_x86 = platform.machine() in ("x86_64", "AMD64")

    if is_win:
        cpp_args = ["/O2", "/std:c++17", "/W3"]
        c_args = ["/O2", "/std:c11", "/experimental:c11atomics", "/W3"]
        if is_x86:
            c_args.append("/arch:AVX2")
        c_link = []
    else:
        cpp_args = ["-O3", "-std=c++17", "-fPIC", "-Wall", "-Wextra"]
        c_args = ["-O3", "-std=c11", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-parameter", "-funroll-loops"]
        c_link = ["-lpthread"]
        if is_x86:
            c_args.extend(["-mavx2", "-mfma", "-msse4.2", "-mbmi", "-mbmi2"])

    try:
        import numpy as np
        turbo_inc = [c_ext_dir, np.get_include()]
    except ImportError as exc:
        raise RuntimeError("numpy is required to build crayon_turbo") from exc

    extensions.append(
        Extension(
            "crayon.c_ext.crayon_turbo",
            sources=[os.path.join(c_ext_dir, "crayon_turbo.c")],
            include_dirs=turbo_inc,
            extra_compile_args=c_args,
            extra_link_args=c_link,
            language="c",
        )
    )
    extensions.append(
        Extension(
            "crayon.c_ext.crayon_compiler",
            sources=[os.path.join(c_ext_dir, "compiler.cpp")],
            include_dirs=[c_ext_dir],
            extra_compile_args=cpp_args,
            language="c++",
        )
    )

    return extensions


build_extensions = "--no-extensions" not in sys.argv
if not build_extensions:
    sys.argv.remove("--no-extensions")
    extensions = []
else:
    extensions = get_extensions()

setup(
    name="xerv-crayon",
    version=VERSION,
    author="Xerv Research Engineering Division",
    description="High-Throughput BYOV Tokenizer Engine - Pure AVX2, vLLM/SGLang Compatible",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages("src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    ext_modules=extensions,
    package_data={
        "crayon": [
            "c_ext/*.c",
            "c_ext/*.cpp",
        ]
    },
    include_package_data=True,
)
