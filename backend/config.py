# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build configuration, environment parsing, and package discovery."""

from __future__ import (
    annotations,
)

import os
import runpy
import site
import sys
import warnings
from argparse import (
    ArgumentParser,
)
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
    TYPE_CHECKING,
    Any,
    Literal,
)

from dependency_groups import resolve as resolve_dependency_group
from packaging.requirements import (
    Requirement,
)
from packaging.specifiers import (
    SpecifierSet,
)
from packaging.version import (
    Version,
)
from scikit_build_core.builder.builder import (
    get_cmake_args_from_settings,
    set_environment_from_settings,
)
from scikit_build_core.settings.skbuild_read_settings import (
    SettingsReader,
)

if TYPE_CHECKING:
    from scikit_build_core.settings.skbuild_model import (
        ScikitBuildSettings,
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


def find_torch() -> Path | None:
    """Locate the selected PyTorch package without importing the runtime."""
    explicit_root = os.environ.get("PYTORCH_ROOT")
    if explicit_root:
        root = Path(explicit_root).absolute()
        if not root.is_dir():
            raise RuntimeError(
                f"Expected a torch package directory at PYTORCH_ROOT={explicit_root!r}."
            )
        return root

    spec = find_spec("torch")
    if spec is None and site.ENABLE_USER_SITE:
        user_site = site.getusersitepackages()
        if user_site:
            spec = FileFinder(user_site).find_spec("torch")
    if spec is None:
        purelib = get_path("purelib")
        if purelib:
            spec = FileFinder(purelib).find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(spec.submodule_search_locations[0])


def resolve_torch(root: Path | None) -> tuple[str, Version | None]:
    """Return the extension ABI requirement and the selected PyTorch release."""
    shared = read_pyproject()["tool"]["deepmd_build_backend"]["shared"]
    (default,) = shared["torch-runtime"]
    if root is None:
        version = os.environ.get("PYTORCH_VERSION")
        if not version:
            return default, None
    else:
        # Package replacement can preserve the timestamp and size used to
        # validate bytecode. Read version.py from the selected installation.
        version = runpy.run_path(str(root / "version.py"), run_name="torch.version")[
            "__version__"
        ]
    release = Version(version)
    if not Requirement(default).specifier.contains(release, prereleases=True):
        raise RuntimeError(f"Expected {default}, found torch {version}.")
    # Prefix matching also accepts CPU and CUDA local versions.
    return f"torch=={release.base_version}.*", release


@dataclass(frozen=True)
class BuildConfig:
    """CMake settings and matching Python dependencies for one build."""

    dp_variant: str
    cmake_defines: tuple[tuple[str, str], ...]
    enable_ipi: bool
    build_requires: tuple[str, ...]
    torch_runtime: tuple[str, ...]
    torch_version: Version | None


@lru_cache
def resolve_build_config() -> BuildConfig:
    """Resolve native build options and dependencies without importing PyTorch."""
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
    enable_pytorch = parse_bool_env("DP_ENABLE_PYTORCH", True)
    cibuildwheel = parse_bool_env("CIBUILDWHEEL", False)
    if cibuildwheel:
        validate_cuda_version(os.environ.get("CUDA_VERSION", ""))

    pt_root = None
    torch_version = None
    build_requires: list[str] = []
    torch_runtime: list[str] = []
    if enable_pytorch:
        if dp_variant == "cuda" and not os.environ.get("CUDA_HOME"):
            warnings.warn(
                "CUDA_HOME is unset. For jobs that compile CUDA code with PyTorch, "
                "set CUDA_HOME to the CUDA toolkit directory before starting Python.",
                UserWarning,
                stacklevel=2,
            )
        pt_root = find_torch()
        requirement, torch_version = resolve_torch(pt_root)
        torch_runtime.append(requirement)
        if pt_root is None:
            if cibuildwheel and torch_version is None:
                build_requires.extend(read_dependency_group("pin_pytorch_cpu"))
            else:
                build_requires.extend(torch_runtime)
        # Repaired wheels load MPI from the host package on Linux and macOS.
        if cibuildwheel and sys.platform in {"linux", "darwin"}:
            build_requires.append("mpich")
            torch_runtime.append("mpich")

    rocm_root = ""
    if dp_variant == "rocm":
        rocm_root = os.environ.get("ROCM_ROOT") or os.environ.get("ROCM_PATH", "")

    # Wheels with the same tag share a CMake cache. Specify the complete
    # Python build selection, including empty hints for disabled features.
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
        "ENABLE_PYTORCH": enable_pytorch,
        "PYTORCH_ROOT": str(pt_root) if pt_root else "",
        "CMAKE_HIP_COMPILER_ROCM_ROOT": rocm_root,
    }

    return BuildConfig(
        dp_variant=dp_variant,
        cmake_defines=tuple(
            (key, str(int(value)) if isinstance(value, bool) else value)
            for key, value in settings.items()
        ),
        enable_ipi=dp_ipi,
        build_requires=tuple(build_requires),
        torch_runtime=tuple(torch_runtime),
        torch_version=torch_version,
    )


def _python_only(settings: ScikitBuildSettings) -> bool:
    """Check the native targets before scikit-build-core writes wheel metadata."""
    env = os.environ.copy()
    set_environment_from_settings(env, settings)
    args = get_cmake_args_from_settings(settings, env)

    # CMake applies -D arguments after cmake.define, with the last value
    # winning. A preload script or cache removal can change those defaults.
    if any(arg.startswith(("-C", "-U")) for arg in args):
        return False
    parser = ArgumentParser(add_help=False)
    defaults = [f"{key}={value}" for key, value in settings.cmake.define.items()]
    parser.add_argument("-D", dest="defines", action="append", default=defaults)
    options, _ = parser.parse_known_args(args)
    defines = {}
    for definition in options.defines:
        key, _, value = definition.partition("=")
        defines[key.partition(":")[0].strip()] = value
    return all(
        defines[key].lower() in _FALSE_VALUES
        for key in ("ENABLE_PYTORCH", "BUILD_CPP_IF")
    )


def scikit_build_settings(
    config_settings: dict[str, Any] | None = None,
    *,
    state: Literal[
        "wheel", "editable", "metadata_wheel", "metadata_editable"
    ] = "wheel",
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
    defaults = {f"cmake.define.{key}": value for key, value in config.cmake_defines}
    settings = defaults | (config_settings or {})
    effective = SettingsReader(read_pyproject(), settings, state=state).settings
    if effective.wheel.platlib is None and _python_only(effective):
        settings["wheel.platlib"] = "false"
    return settings
