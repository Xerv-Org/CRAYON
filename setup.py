"""Build configuration for CRAYON native extensions."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

VERSION = "6.0.0"


def _has_avx512_host() -> bool:
    if os.environ.get("CRAYON_AVX512") == "1":
        return True
    if os.environ.get("CRAYON_AVX512") == "0":
        return False
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            flags = fh.read()
        return "avx512f" in flags and "avx512bw" in flags
    except OSError:
        return False


class CustomBuildExt(build_ext):
    def build_extension(self, ext):
        if ext.name.endswith("_cuda"):
            try:
                self._build_cuda_extension(ext)
            except Exception as exc:
                print(f"Warning: CUDA extension skipped ({exc})")
            return
        super().build_extension(ext)

    def _build_cuda_extension(self, ext):
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        nvcc = shutil.which("nvcc") or (os.path.join(cuda_home, "bin", "nvcc") if cuda_home else None)
        if not nvcc or not os.path.exists(nvcc):
            raise RuntimeError("NVCC not found")

        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)
        obj_file = os.path.join(build_temp, "cuda_engine.o")
        dest_file = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(dest_file), exist_ok=True)

        include_dirs = [
            sysconfig.get_paths()["include"],
            os.path.join(os.path.dirname(nvcc), "..", "include"),
        ]
        include_flags = [f"-I{d}" for d in include_dirs if os.path.exists(d)]
        arch_flags = [
            "-gencode=arch=compute_70,code=sm_70",
            "-gencode=arch=compute_80,code=sm_80",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_90,code=sm_90",
        ]
        subprocess.check_call(
            [nvcc, "-c", ext.sources[0], "-o", obj_file, *include_flags, "-O3",
             "--compiler-options", "-fPIC", "-std=c++17", *arch_flags]
        )
        lib64 = os.path.join(os.path.dirname(nvcc), "..", "lib64")
        subprocess.check_call([nvcc, "-shared", obj_file, "-o", dest_file, f"-L{lib64}", "-lcudart"])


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
            c_args.extend(["-mavx2", "-mfma"])
            if _has_avx512_host():
                c_args.extend(["-mavx512f", "-mavx512bw"])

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

    if not is_win and not os.environ.get("CRAYON_SKIP_CUDA"):
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        nvcc = shutil.which("nvcc") or (os.path.join(cuda_home, "bin", "nvcc") if cuda_home else None)
        cuda_src = os.path.join(c_ext_dir, "gpu_engine_cuda.cu")
        if nvcc and os.path.exists(nvcc) and os.path.exists(cuda_src):
            extensions.append(
                Extension(
                    "crayon.c_ext.crayon_cuda",
                    sources=[cuda_src],
                    include_dirs=[c_ext_dir],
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
    description="High-Throughput BYOV Tokenizer Engine - AVX2/AVX-512, CUDA, ROCm, vLLM/SGLang Compatible",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages("src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    ext_modules=extensions,
    cmdclass={"build_ext": CustomBuildExt},
    package_data={
        "crayon": [
            "c_ext/*.c",
            "c_ext/*.cpp",
            "c_ext/*.cu",
            "c_ext/*.hip",
        ]
    },
    include_package_data=True,
)
