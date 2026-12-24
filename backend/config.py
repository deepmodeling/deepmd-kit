# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build configuration, environment parsing, and package discovery."""

from __future__ import (
    annotations,
)

import os
import site
import sys
import warnings
from dataclasses import (
    dataclass,
)
from functools import (
    lru_cache,
)
from importlib.machinery import (
    FileFinder,
)
from importlib.util import (
    find_spec,
)
from pathlib import (
    Path,
)
from sysconfig import (
    get_path,
)
from typing import (
    Any,
)

from dependency_groups import resolve as resolve_dependency_group
from packaging.specifiers import (
    SpecifierSet,
)
from packaging.version import (
    Version,
)

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

CMAKE_MIN_VERSION = "3.25.2"
SUPPORTED_CUDA_SPEC = SpecifierSet(">=12,<14")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def parse_bool_env(name: str, default: bool) -> bool:
    """Parse a boolean environment variable strictly.

    Parameters
    ----------
    name : str
        Environment variable name.
    default : bool
        Value used when the variable is unset or empty.

    Returns
    -------
    bool
        Parsed boolean flag.

    Raises
    ------
    ValueError
        If the variable holds a non-empty string outside the accepted boolean
        literals.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Invalid boolean value for {name}={raw!r}; expected one of 0/1/false/true."
    )


def validate_cuda_version(cuda_version: str) -> None:
    """Validate that a configured CUDA version falls within the supported range."""
    if cuda_version == "":
        return
    if Version(cuda_version) not in SUPPORTED_CUDA_SPEC:
        raise RuntimeError(
            f"Unsupported CUDA version {cuda_version!r}; expected {SUPPORTED_CUDA_SPEC}."
        )


@lru_cache
def read_pyproject() -> dict[str, Any]:
    """Load and cache ``pyproject.toml`` from the project root."""
    with Path("pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)


@lru_cache
def read_dependency_group(group: str) -> tuple[str, ...]:
    """Resolve a PEP 735 dependency group from ``pyproject.toml``."""
    groups = read_pyproject()["dependency-groups"]
    return resolve_dependency_group(groups, group)


def discover_package(module_name: str, root_env: str) -> str | None:
    """Locate an installed framework package directory.

    Searches in order:

    1. Explicit ``root_env`` directory (raises if set but invalid).
    2. Current Python environment via :func:`importlib.util.find_spec`.
    3. User site-packages when enabled.
    4. System purelib site-packages.

    Parameters
    ----------
    module_name : str
        Top-level Python package name (for example, ``"torch"`` or
        ``"tensorflow"``).
    root_env : str
        Environment variable pointing to the package root directory.

    Returns
    -------
    str or None
        Resolved package directory, or ``None`` if not installed.
    """
    spec = None
    explicit_root = os.environ.get(root_env)
    if explicit_root is not None and explicit_root != "":
        site_packages = Path(explicit_root).parent.absolute()
        spec = FileFinder(str(site_packages)).find_spec(module_name)
        if spec is None:
            raise RuntimeError(
                f"Cannot find {module_name} under {root_env}={explicit_root!r}."
            )
    if spec is None:
        spec = find_spec(module_name)
    if spec is None and site.ENABLE_USER_SITE:
        user_site = site.getusersitepackages()
        if user_site:
            spec = FileFinder(user_site).find_spec(module_name)
    if spec is None:
        purelib = get_path("purelib")
        if purelib:
            spec = FileFinder(purelib).find_spec(module_name)
    if spec is None or not spec.submodule_search_locations:
        return None
    return str(spec.submodule_search_locations[0])


@dataclass(frozen=True)
class BuildConfig:
    """Immutable build configuration resolved from environment variables."""

    dp_variant: str
    cmake_min_version: str
    cmake_args: tuple[str, ...]
    extra_scripts: tuple[tuple[str, str], ...]
    enable_tensorflow: bool
    enable_pytorch: bool
    tf_root: str | None
    tf_version: str
    pt_root: str | None
    pt_version: str
    cibuildwheel: bool
    cuda_version: str


@lru_cache
def resolve_build_config() -> BuildConfig:
    """Resolve CMake arguments, framework discovery, and build toggles."""
    from .frameworks import (
        read_pt_version,
        read_tf_version,
    )

    cmake_args: list[str] = []
    extra_scripts: list[tuple[str, str]] = []

    dp_variant = os.environ.get("DP_VARIANT", "cpu").strip().lower() or "cpu"
    if dp_variant == "cpu":
        pass
    elif dp_variant == "cuda":
        cmake_args.append("-DUSE_CUDA_TOOLKIT:BOOL=TRUE")
        cuda_root = os.environ.get("CUDAToolkit_ROOT")
        if cuda_root:
            cmake_args.append(f"-DCUDAToolkit_ROOT:STRING={cuda_root}")
    elif dp_variant == "rocm":
        cmake_args.append("-DUSE_ROCM_TOOLKIT:BOOL=TRUE")
        rocm_root = os.environ.get("ROCM_ROOT") or os.environ.get("ROCM_PATH")
        if rocm_root:
            cmake_args.append(f"-DCMAKE_HIP_COMPILER_ROCM_ROOT:STRING={rocm_root}")
    else:
        raise RuntimeError(f"Unsupported DP_VARIANT option: {dp_variant!r}")

    if parse_bool_env("DP_BUILD_TESTING", False):
        cmake_args.append("-DBUILD_TESTING:BOOL=TRUE")
    if parse_bool_env("DP_ENABLE_NATIVE_OPTIMIZATION", False):
        cmake_args.append("-DENABLE_NATIVE_OPTIMIZATION:BOOL=TRUE")

    dp_lammps_version = os.environ.get("DP_LAMMPS_VERSION", "")
    dp_lammps_kokkos = parse_bool_env("DP_ENABLE_LAMMPS_KOKKOS", False)
    dp_ipi = parse_bool_env("DP_ENABLE_IPI", False)
    enable_tensorflow = parse_bool_env("DP_ENABLE_TENSORFLOW", True)
    enable_pytorch = parse_bool_env("DP_ENABLE_PYTORCH", True)
    cibuildwheel = parse_bool_env("CIBUILDWHEEL", False)
    cuda_version = os.environ.get("CUDA_VERSION", "12.2" if cibuildwheel else "")
    if cibuildwheel:
        validate_cuda_version(cuda_version)

    if dp_lammps_version != "" or dp_ipi:
        cmake_args.append("-DBUILD_CPP_IF:BOOL=TRUE")
        use_tf_python_libs = "TRUE" if enable_tensorflow else "FALSE"
        cmake_args.append(f"-DUSE_TF_PYTHON_LIBS:BOOL={use_tf_python_libs}")
    else:
        cmake_args.append("-DBUILD_CPP_IF:BOOL=FALSE")

    if dp_lammps_version != "":
        cmake_args.append(f"-DLAMMPS_VERSION={dp_lammps_version}")
    if dp_lammps_kokkos:
        if dp_lammps_version == "":
            raise RuntimeError(
                "DP_ENABLE_LAMMPS_KOKKOS=1 requires DP_LAMMPS_VERSION to build "
                "the LAMMPS plugin"
            )
        cmake_args.append("-DDEEPMD_LAMMPS_KOKKOS:BOOL=TRUE")
    else:
        # Wheel builds reuse their CMake directory, so explicitly clear an
        # option enabled by a previous invocation in that same cache.
        cmake_args.append("-DDEEPMD_LAMMPS_KOKKOS:BOOL=FALSE")

    if dp_ipi:
        cmake_args.append("-DENABLE_IPI:BOOL=TRUE")
        extra_scripts.append(("dp_ipi", "deepmd.entrypoints.ipi:dp_ipi"))

    tf_root: str | None = None
    tf_version = ""
    if enable_tensorflow:
        tf_root = discover_package("tensorflow", "TENSORFLOW_ROOT")
        tf_version = read_tf_version(tf_root)
        cmake_args.append("-DENABLE_TENSORFLOW=ON")
        if tf_version:
            cmake_args.append(f"-DTENSORFLOW_VERSION={tf_version}")
        if tf_root is not None:
            cmake_args.append(f"-DTENSORFLOW_ROOT:PATH={tf_root}")
    else:
        cmake_args.append("-DENABLE_TENSORFLOW=OFF")

    pt_root: str | None = None
    pt_version = ""
    if enable_pytorch:
        if dp_variant == "cuda" and not os.environ.get("CUDA_HOME"):
            warnings.warn(
                "CUDA_HOME is unset. For jobs that compile CUDA code with PyTorch, "
                "set CUDA_HOME to the CUDA toolkit directory before starting Python.",
                UserWarning,
                stacklevel=2,
            )
        pt_root = discover_package("torch", "PYTORCH_ROOT")
        pt_version = read_pt_version(pt_root)
        cmake_args.append("-DENABLE_PYTORCH=ON")
        if pt_root is not None:
            cmake_args.append(f"-DCMAKE_PREFIX_PATH={pt_root}")
    else:
        cmake_args.append("-DENABLE_PYTORCH=OFF")

    final_cmake_args = (
        "-DBUILD_PY_IF:BOOL=TRUE",
        f"-DCIBUILDWHEEL={'1' if cibuildwheel else '0'}",
        *cmake_args,
    )
    return BuildConfig(
        dp_variant=dp_variant,
        cmake_min_version=CMAKE_MIN_VERSION,
        cmake_args=final_cmake_args,
        extra_scripts=tuple(extra_scripts),
        enable_tensorflow=enable_tensorflow,
        enable_pytorch=enable_pytorch,
        tf_root=tf_root,
        tf_version=tf_version,
        pt_root=pt_root,
        pt_version=pt_version,
        cibuildwheel=cibuildwheel,
        cuda_version=cuda_version,
    )


def configure_scikit_build_env() -> BuildConfig:
    """Populate scikit-build-core environment variables inside build hooks."""
    resolve_build_config.cache_clear()
    config = resolve_build_config()
    if config.dp_variant == "rocm":
        hipcc_flags = os.environ.get("HIP_HIPCC_FLAGS", "").strip()
        if hipcc_flags:
            existing = os.environ.get("HIPFLAGS", "").strip()
            if hipcc_flags not in existing:
                os.environ["HIPFLAGS"] = (
                    f"{existing} {hipcc_flags}" if existing else hipcc_flags
                )
    os.environ["SKBUILD_CMAKE_VERSION"] = f">={config.cmake_min_version}"
    os.environ["SKBUILD_CMAKE_ARGS"] = ";".join(config.cmake_args)
    return config
