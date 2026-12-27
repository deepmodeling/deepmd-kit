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


def _get_tensorflow_library_paths() -> tuple[list[str], list[str]]:
    """Get TensorFlow library and preload paths when TensorFlow is installed."""
    try:
        tf_env = import_module("deepmd.tf.env")
    except ModuleNotFoundError as exc:
        if exc.name == "tensorflow":
            return [], []
        raise

    tf_dir = tf_env.tf.sysconfig.get_lib()
    preload_paths = []
    if Version(tf_env.TF_VERSION) < Version("2.12"):
        find_libpython = import_module("find_libpython").find_libpython
        libpython = find_libpython()
        if libpython is not None:
            preload_paths.append(libpython)
    return [tf_dir, os.path.join(tf_dir, "python")], preload_paths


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
elif platform.system() == "Darwin":
    lib_env = "DYLD_FALLBACK_LIBRARY_PATH"
else:
    raise RuntimeError("Unsupported platform")

if platform.system() == "Linux":
    preload_env = "LD_PRELOAD"
elif platform.system() == "Darwin":
    preload_env = "DYLD_INSERT_LIBRARIES"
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
    """Configure library paths for the native backends used by LAMMPS and i-PI."""
    # A Python operator may be built even when its framework ABI prevents
    # building the corresponding C++ plugin.
    plugins = GLOBAL_CONFIG.get("backend_plugins", "").split(";")
    cuda_library_paths: list[str] = []
    if any(plugins) or GLOBAL_CONFIG.get("dp_variant") == "cuda":
        cuda_library_paths = _get_cuda_library_paths()
    tf_library_paths: list[str] = []
    tf_preload_paths: list[str] = []
    pt_library_paths: list[str] = []
    if "deepmd_backend_tf" in plugins:
        tf_library_paths, tf_preload_paths = _get_tensorflow_library_paths()
    if "deepmd_backend_pt" in plugins or "deepmd_backend_ptexpt" in plugins:
        pt_library_paths = _get_pytorch_library_paths()

    os.environ[preload_env] = get_env(
        [
            os.environ.get(preload_env),
            *cuda_library_paths,
            *tf_preload_paths,
        ]
    )

    os.environ[lib_env] = get_env(
        [
            os.environ.get(lib_env),
            *tf_library_paths,
            *pt_library_paths,
            op_dir,
        ]
    )


@cache
def get_op_dir() -> str:
    """Set up the native runtime once and return its library directory."""
    _configure_lammps_environment()
    return op_dir
