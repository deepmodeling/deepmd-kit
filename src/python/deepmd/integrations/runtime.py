# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prepare native library paths for LAMMPS and i-PI."""

import os
import platform
from functools import (
    cache,
)
from importlib import (
    import_module,
)
from pathlib import (
    Path,
)

from packaging.version import (
    Version,
)

from deepmd.build_info import (
    GLOBAL_CONFIG,
    SHARED_LIB_DIR,
    load_mpi_library,
)


def _library_paths(module: str, filename: str) -> list[str]:
    """Find a library once across all roots of a namespace package."""
    try:
        package = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module or module.startswith(f"{exc.name}."):
            return []
        raise
    paths = (
        str(path)
        for base in package.__path__
        for path in sorted(Path(base).glob(filename))
    )
    return list(dict.fromkeys(paths))


def _torch_runtime() -> tuple[str | None, str | None]:
    """Locate LibTorch and identify any CUDA dependency of its build."""
    # Set process defaults only when the host needs PyTorch.
    import deepmd.execution  # noqa: F401

    try:
        torch = import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return None, None
        raise
    return os.path.join(torch.__path__[0], "lib"), torch.version.cuda


if platform.system() == "Linux":
    lib_env = "LD_LIBRARY_PATH"
    preload_env = "LD_PRELOAD"
    library_suffix = ".so"
elif platform.system() == "Darwin":
    lib_env = "DYLD_FALLBACK_LIBRARY_PATH"
    preload_env = "DYLD_INSERT_LIBRARIES"
    library_suffix = ".dylib"


_CUDA12_PRELOAD_SPECS: tuple[tuple[str, str], ...] = (
    ("nvidia.cuda_runtime.lib", "libcudart.so*"),
    ("nvidia.cublas.lib", "libcublasLt.so*"),
    ("nvidia.cublas.lib", "libcublas.so*"),
    ("nvidia.cufft.lib", "libcufft.so*"),
    ("nvidia.curand.lib", "libcurand.so*"),
    ("nvidia.nvjitlink.lib", "libnvJitLink.so*"),
    ("nvidia.cusparse.lib", "libcusparse.so*"),
    ("nvidia.cusolver.lib", "libcusolver.so*"),
)

# CUDA 13 distributes the same libraries under a common namespace.
_CUDA13_PRELOAD_SPECS = tuple(
    ("nvidia.cu13.lib", pattern) for _, pattern in _CUDA12_PRELOAD_SPECS
)

_CUDNN_PRELOAD_SPEC: tuple[str, str] = ("nvidia.cudnn.lib", "libcudnn.so*")


def _cuda_libraries(version: str | None) -> list[str]:
    """Select one toolkit before appending the shared cuDNN library."""
    if platform.system() != "Linux" or version is None:
        return []
    if version:
        major = Version(version).major
        if major not in (12, 13):
            return []
        groups = (_CUDA13_PRELOAD_SPECS if major == 13 else _CUDA12_PRELOAD_SPECS,)
    else:
        # A CUDA build without a recorded version can use either toolkit,
        # but mixing libraries from both distributions would break the ABI.
        groups = (_CUDA13_PRELOAD_SPECS, _CUDA12_PRELOAD_SPECS)

    for specs in groups:
        paths = [
            path
            for module, pattern in specs
            for path in _library_paths(module, pattern)
        ]
        if paths:
            break
    return [*paths, *_library_paths(*_CUDNN_PRELOAD_SPEC)]


@cache
def get_op_dir() -> str:
    """Prepare native library lookup once for LAMMPS and i-PI processes."""
    system = platform.system()
    if system not in {"Linux", "Darwin"}:
        raise RuntimeError("The native runtime requires Linux or macOS.")

    # Operator-only wheels do not need to load PyTorch to discover plugins.
    runtime = SHARED_LIB_DIR / f"libdeepmd_runtime{library_suffix}"
    has_runtime = runtime.is_file()
    torch_lib, torch_cuda = _torch_runtime() if has_runtime else (None, None)
    mpi_dir = load_mpi_library(system) if has_runtime else None
    variant = GLOBAL_CONFIG.get("dp_variant", "cpu").strip().lower()
    # A native CUDA build can link CPU LibTorch. Conversely, a CPU SDK can
    # load a CUDA PyTorch wheel. Neither condition applies to ROCm libraries.
    if variant == "cuda":
        version = GLOBAL_CONFIG.get("cuda_version", "").strip()
    else:
        version = torch_cuda if variant == "cpu" else None
    preload = [os.environ.get(preload_env), *_cuda_libraries(version)]
    os.environ[preload_env] = os.pathsep.join(p for p in preload if p)
    # Installed libraries take precedence over matching SONAMEs in a system SDK.
    locations = [
        str(SHARED_LIB_DIR),
        torch_lib,
        str(mpi_dir) if mpi_dir else None,
        os.environ.get(lib_env),
    ]
    os.environ[lib_env] = os.pathsep.join(p for p in locations if p)
    return str(SHARED_LIB_DIR)
