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
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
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
    from collections.abc import (
        Iterator,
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

    settings: dict[str, Any]
    enable_ipi: bool
    use_rocm: bool
    build_requires: tuple[str, ...]
    torch_runtime: tuple[str, ...]
    torch_version: Version | None


BuildState = Literal["wheel", "editable", "metadata_wheel", "metadata_editable"]


def _cmake_defaults() -> dict[str, str]:
    """Set all feature switches when reusing a build tree between wheel builds."""
    variant = os.environ.get("DP_VARIANT", "cpu").strip().lower() or "cpu"
    if variant not in {"cpu", "cuda", "rocm"}:
        raise RuntimeError(f"Unsupported DP_VARIANT option: {variant!r}")

    rocm_root = ""
    if variant == "rocm":
        rocm_root = os.environ.get("ROCM_ROOT") or os.environ.get("ROCM_PATH", "")
    values: dict[str, bool | str] = {
        "BUILD_PY_IF": True,
        "DEEPMD_INSTALL_SDK": False,
        "CIBUILDWHEEL": parse_bool_env("CIBUILDWHEEL", False),
        "USE_CUDA_TOOLKIT": variant == "cuda",
        "USE_ROCM_TOOLKIT": variant == "rocm",
        "BUILD_TESTING": parse_bool_env("DP_BUILD_TESTING", False),
        "ENABLE_NATIVE_OPTIMIZATION": parse_bool_env(
            "DP_ENABLE_NATIVE_OPTIMIZATION", False
        ),
        "LAMMPS_VERSION": os.environ.get("DP_LAMMPS_VERSION", ""),
        "LAMMPS_SOURCE_ROOT": "",
        "DEEPMD_LAMMPS_KOKKOS": parse_bool_env("DP_ENABLE_LAMMPS_KOKKOS", False),
        "ENABLE_IPI": parse_bool_env("DP_ENABLE_IPI", False),
        "ENABLE_PYTORCH": parse_bool_env("DP_ENABLE_PYTORCH", True),
        "CMAKE_HIP_COMPILER_ROCM_ROOT": rocm_root,
    }
    return {
        key: str(int(value)) if isinstance(value, bool) else value
        for key, value in values.items()
    }


def _cmake_overrides(
    settings: dict[str, Any], state: BuildState
) -> tuple[dict[str, str], bool]:
    """Resolve frontend definitions and ordered -D arguments as passed to CMake."""
    effective = SettingsReader(read_pyproject(), settings, state=state).settings
    env = os.environ.copy()
    set_environment_from_settings(env, effective)
    args = get_cmake_args_from_settings(effective, env)
    parser = ArgumentParser(add_help=False)
    defaults = [f"{key}={value}" for key, value in effective.cmake.define.items()]
    parser.add_argument("-D", dest="defines", action="append", default=defaults)
    options, _ = parser.parse_known_args(args)
    defines = {}
    for definition in options.defines:
        key, _, value = definition.partition("=")
        defines[key.partition(":")[0].strip()] = value
    # Preload scripts and cache removals can change the selected targets.
    infer_tag = effective.wheel.platlib is None and not any(
        arg.startswith(("-C", "-U")) for arg in args
    )
    return defines, infer_tag


def _cmake_enabled(value: str) -> bool:
    """Interpret an existing cache entry with CMake's variable truth rules."""
    normalized = value.lower()
    return (
        normalized not in _FALSE_VALUES
        and normalized not in {"", "n", "ignore", "notfound"}
        and not normalized.endswith("-notfound")
    )


def resolve_build_config(
    config_settings: dict[str, Any] | None = None, *, state: BuildState = "wheel"
) -> BuildConfig:
    """Resolve CMake options, dependencies and wheel metadata for one PEP 517 hook."""
    settings = config_settings or {}
    overrides, infer_tag = _cmake_overrides(settings, state)
    defaults = _cmake_defaults()
    selected = defaults | overrides
    enable_ipi = _cmake_enabled(selected["ENABLE_IPI"])
    lammps = bool(selected["LAMMPS_VERSION"] or selected["LAMMPS_SOURCE_ROOT"])
    if _cmake_enabled(selected["DEEPMD_LAMMPS_KOKKOS"]) and not lammps:
        raise RuntimeError(
            "DP_ENABLE_LAMMPS_KOKKOS=1 requires DP_LAMMPS_VERSION or "
            "LAMMPS_SOURCE_ROOT to build the LAMMPS plugin"
        )
    defaults["BUILD_CPP_IF"] = str(int(lammps or enable_ipi))
    build_cpp = overrides.get("BUILD_CPP_IF", defaults["BUILD_CPP_IF"])
    cibuildwheel = _cmake_enabled(selected["CIBUILDWHEEL"])
    if cibuildwheel:
        validate_cuda_version(os.environ.get("CUDA_VERSION", ""))

    pt_root = None
    torch_version = None
    build_requires: list[str] = []
    torch_runtime: list[str] = []
    if _cmake_enabled(selected["ENABLE_PYTORCH"]):
        use_cuda = _cmake_enabled(selected["USE_CUDA_TOOLKIT"])
        if use_cuda and not os.environ.get("CUDA_HOME"):
            warnings.warn(
                "CUDA_HOME is unset. For jobs that compile CUDA code with PyTorch, "
                "set CUDA_HOME to the CUDA toolkit directory before starting Python.",
                UserWarning,
                stacklevel=2,
            )
        root = overrides.get("PYTORCH_ROOT", os.environ.get("PYTORCH_ROOT"))
        pt_root = Path(root).absolute() if root else find_torch()
        if pt_root is not None and not pt_root.is_dir():
            raise RuntimeError(
                f"Expected a torch package directory at PYTORCH_ROOT={root!r}."
            )
        requirement, torch_version = resolve_torch(pt_root)
        torch_runtime.append(requirement)
        if pt_root is None:
            if cibuildwheel and torch_version is None:
                build_requires.extend(read_dependency_group("pin_pytorch_cpu"))
            else:
                build_requires.append(requirement)
        # Repaired wheels load MPI from the host package on Linux and macOS.
        if cibuildwheel and sys.platform in {"linux", "darwin"}:
            build_requires.append("mpich")
            torch_runtime.append("mpich")
    elif infer_tag and not _cmake_enabled(build_cpp):
        settings = settings | {"wheel.platlib": "false"}

    defaults["PYTORCH_ROOT"] = str(pt_root) if pt_root else ""
    cmake_settings = {f"cmake.define.{key}": val for key, val in defaults.items()}
    return BuildConfig(
        settings=cmake_settings | settings,
        enable_ipi=enable_ipi,
        use_rocm=_cmake_enabled(selected["USE_ROCM_TOOLKIT"]),
        build_requires=tuple(build_requires),
        torch_runtime=tuple(torch_runtime),
        torch_version=torch_version,
    )


# The metadata provider receives the pyproject fields but no PEP 517 options.
# A source distribution has no active wheel and uses portable defaults.
active_wheel: ContextVar[BuildConfig | None] = ContextVar("wheel", default=None)


@contextmanager
def wheel_settings(
    config_settings: dict[str, Any] | None = None, *, state: BuildState = "wheel"
) -> Iterator[dict[str, Any]]:
    """Expose one build selection to CMake and the metadata callback."""
    config = resolve_build_config(config_settings, state=state)
    original = os.environ.get("HIPFLAGS")
    extra = os.environ.get("HIP_HIPCC_FLAGS", "").strip()
    append_flags = config.use_rocm and extra and extra not in (original or "")
    token = active_wheel.set(config)
    try:
        if append_flags:
            os.environ["HIPFLAGS"] = f"{original or ''} {extra}".strip()
        yield config.settings
    finally:
        active_wheel.reset(token)
        if append_flags:
            if original is None:
                os.environ.pop("HIPFLAGS", None)
            else:
                os.environ["HIPFLAGS"] = original
