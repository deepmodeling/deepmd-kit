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
    explicit_root = os.environ.get(root_env)
    if explicit_root:
        root = Path(explicit_root).absolute()
        if not root.is_dir():
            raise RuntimeError(
                f"Expected a {module_name} package directory at {root_env}={explicit_root!r}."
            )
        return str(root)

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
    cmake_defines: tuple[tuple[str, str], ...]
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

    dp_variant = os.environ.get("DP_VARIANT", "cpu").strip().lower() or "cpu"
    if dp_variant not in {"cpu", "cuda", "rocm"}:
        raise RuntimeError(f"Unsupported DP_VARIANT option: {dp_variant!r}")

    dp_lammps_version = os.environ.get("DP_LAMMPS_VERSION", "")
    dp_lammps_kokkos = parse_bool_env("DP_ENABLE_LAMMPS_KOKKOS", False)
    if dp_lammps_kokkos and not dp_lammps_version:
        raise RuntimeError(
            "DP_ENABLE_LAMMPS_KOKKOS=1 requires DP_LAMMPS_VERSION to build "
            "the LAMMPS plugin"
        )
    dp_ipi = parse_bool_env("DP_ENABLE_IPI", False)
    enable_tensorflow = parse_bool_env("DP_ENABLE_TENSORFLOW", True)
    enable_pytorch = parse_bool_env("DP_ENABLE_PYTORCH", True)
    cibuildwheel = parse_bool_env("CIBUILDWHEEL", False)
    cuda_version = os.environ.get("CUDA_VERSION", "12.2" if cibuildwheel else "")
    if cibuildwheel:
        validate_cuda_version(cuda_version)

    tf_root: str | None = None
    tf_version = ""
    if enable_tensorflow:
        tf_root = discover_package("tensorflow", "TENSORFLOW_ROOT")
        tf_version = read_tf_version(tf_root)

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

    rocm_root = ""
    if dp_variant == "rocm":
        rocm_root = os.environ.get("ROCM_ROOT") or os.environ.get("ROCM_PATH", "")

    # Wheels with the same tag share a CMake cache. Specify the complete
    # Python build selection, including empty hints for disabled frameworks.
    settings: dict[str, bool | str] = {
        "BUILD_PY_IF": True,
        "BUILD_CPP_IF": bool(dp_lammps_version) or dp_ipi,
        "DEEPMD_INSTALL_SDK": False,
        "CIBUILDWHEEL": cibuildwheel,
        "USE_CUDA_TOOLKIT": dp_variant == "cuda",
        "USE_ROCM_TOOLKIT": dp_variant == "rocm",
        "BUILD_TESTING": parse_bool_env("DP_BUILD_TESTING", False),
        "ENABLE_NATIVE_OPTIMIZATION": parse_bool_env(
            "DP_ENABLE_NATIVE_OPTIMIZATION", False
        ),
        "LAMMPS_VERSION": dp_lammps_version,
        "DEEPMD_LAMMPS_KOKKOS": dp_lammps_kokkos,
        "ENABLE_IPI": dp_ipi,
        "ENABLE_TENSORFLOW": enable_tensorflow,
        "TENSORFLOW_VERSION": tf_version,
        "TENSORFLOW_ROOT": tf_root or "",
        "ENABLE_PYTORCH": enable_pytorch,
        "PYTORCH_ROOT": pt_root or "",
        "CMAKE_HIP_COMPILER_ROCM_ROOT": rocm_root,
    }

    return BuildConfig(
        dp_variant=dp_variant,
        cmake_defines=tuple(
            (key, str(int(value)) if isinstance(value, bool) else value)
            for key, value in settings.items()
        ),
        extra_scripts=(("dp_ipi", "deepmd.entrypoints.ipi:dp_ipi"),) if dp_ipi else (),
        enable_tensorflow=enable_tensorflow,
        enable_pytorch=enable_pytorch,
        tf_root=tf_root,
        tf_version=tf_version,
        pt_root=pt_root,
        pt_version=pt_version,
        cibuildwheel=cibuildwheel,
        cuda_version=cuda_version,
    )


def scikit_build_settings(
    config_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge Python build defaults with the frontend's PEP 517 settings."""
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
    # scikit-build-core merges definitions by key and appends user CMake
    # arguments after them. Its cmake.args list is replaced as a whole.
    defaults = {f"cmake.define.{key}": value for key, value in config.cmake_defines}
    return defaults | (config_settings or {})
