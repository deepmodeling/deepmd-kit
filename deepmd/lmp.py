# SPDX-License-Identifier: LGPL-3.0-or-later
"""Register entry points for lammps-wheel."""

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

from deepmd.env import (
    GLOBAL_CONFIG,
    SHARED_LIB_DIR,
)


def get_env(paths: list[str | None]) -> str:
    """Get the environment variable from given paths."""
    return ":".join(p for p in paths if p is not None)


def get_library_path(module: str, filename: str) -> list[str]:
    """Get library path from a module.

    Parameters
    ----------
    module : str
        The module name.
    filename : str
        The library filename pattern.

    Returns
    -------
    list[str]
        The library path.
    """
    try:
        m = import_module(module)
    except ModuleNotFoundError:
        return []
    libs: list[str] = []
    seen: set[str] = set()
    for base in m.__path__:
        for lib in sorted(Path(base).glob(filename)):
            path_str = str(lib)
            if path_str not in seen:
                seen.add(path_str)
                libs.append(path_str)
    return libs


def _get_pytorch_library_paths() -> list[str]:
    """Get PyTorch library paths when PyTorch is installed."""
    try:
        torch = import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            return []
        raise
    return [os.path.join(torch.__path__[0], "lib")]


if platform.system() == "Linux":
    lib_env = "LD_LIBRARY_PATH"
    preload_env = "LD_PRELOAD"
    library_suffix = ".so"
elif platform.system() == "Darwin":
    lib_env = "DYLD_FALLBACK_LIBRARY_PATH"
    preload_env = "DYLD_INSERT_LIBRARIES"
    library_suffix = ".dylib"
else:
    raise RuntimeError("Unsupported platform")

op_dir = str(SHARED_LIB_DIR)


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

_CUDA13_PRELOAD_SPECS: tuple[tuple[str, str], ...] = (
    ("nvidia.cu13.lib", "libcudart.so*"),
    ("nvidia.cu13.lib", "libcublasLt.so*"),
    ("nvidia.cu13.lib", "libcublas.so*"),
    ("nvidia.cu13.lib", "libcufft.so*"),
    ("nvidia.cu13.lib", "libcurand.so*"),
    ("nvidia.cu13.lib", "libnvJitLink.so*"),
    ("nvidia.cu13.lib", "libcusparse.so*"),
    ("nvidia.cu13.lib", "libcusolver.so*"),
)

_CUDNN_PRELOAD_SPEC: tuple[str, str] = ("nvidia.cudnn.lib", "libcudnn.so*")


def _compiled_cuda_major() -> int | None:
    """Return the compiled CUDA major version for CUDA builds."""
    if GLOBAL_CONFIG.get("dp_variant", "").strip().lower() != "cuda":
        return None
    raw = GLOBAL_CONFIG.get("cuda_version", "").strip()
    if not raw:
        return None
    try:
        return Version(raw).major
    except ValueError:
        return None


def _get_cuda_library_paths() -> list[str]:
    """Collect CUDA runtime libraries matching the compiled CUDA major version."""
    if platform.system() != "Linux":
        return []
    major = _compiled_cuda_major()
    if major == 13:
        spec_groups = (_CUDA13_PRELOAD_SPECS,)
    elif major == 12:
        spec_groups = (_CUDA12_PRELOAD_SPECS,)
    else:
        # When CUDA_VERSION is unrecorded, select exclusively from toolkit-owned
        # libraries before appending the shared cuDNN library so CUDA 12 and
        # CUDA 13 runtime libraries are never mixed.
        spec_groups = (_CUDA13_PRELOAD_SPECS, _CUDA12_PRELOAD_SPECS)

    toolkit_paths: list[str] = []
    for specs in spec_groups:
        paths = [
            path
            for module, pattern in specs
            for path in get_library_path(module, pattern)
        ]
        if paths:
            toolkit_paths = paths
            break
    return [*toolkit_paths, *get_library_path(*_CUDNN_PRELOAD_SPEC)]


def _configure_lammps_environment() -> None:
    """Configure the native libraries used by LAMMPS and i-PI."""
    # An operator-only wheel can include PyTorch without the native SDK.
    runtime = Path(op_dir) / f"libdeepmd_runtime{library_suffix}"
    has_runtime = runtime.is_file()
    cuda_paths: list[str] = []
    if has_runtime or GLOBAL_CONFIG.get("dp_variant") == "cuda":
        cuda_paths = _get_cuda_library_paths()
    torch_paths = _get_pytorch_library_paths() if has_runtime else []
    os.environ[preload_env] = get_env([os.environ.get(preload_env), *cuda_paths])
    # A system SDK can have the same SONAMEs as the wheel's libraries.
    os.environ[lib_env] = get_env([op_dir, *torch_paths, os.environ.get(lib_env)])


@cache
def get_op_dir() -> str:
    """Set up the native runtime once and return its library directory."""
    _configure_lammps_environment()
    return op_dir
