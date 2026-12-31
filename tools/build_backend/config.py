# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build configuration, environment parsing, and package discovery."""

from __future__ import (
    annotations,
)

import os
import runpy
import sys
import tomllib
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
    cache,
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
    accepted = ", ".join(sorted(_TRUE_VALUES | _FALSE_VALUES))
    raise ValueError(f"Invalid value for {name}: {raw!r}. Expected one of {accepted}.")


def validate_cuda_version(cuda_version: str) -> None:
    """Validate that a configured CUDA version falls within the supported range."""
    if cuda_version == "":
        return
    if Version(cuda_version) not in SUPPORTED_CUDA_SPEC:
        raise RuntimeError(
            f"Unsupported CUDA version {cuda_version!r}; expected {SUPPORTED_CUDA_SPEC}."
        )


@cache
def read_pyproject() -> dict[str, Any]:
    """Load and cache ``pyproject.toml`` from the project root."""
    with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as fh:
        project = tomllib.load(fh)
    required = SpecifierSet(project["project"]["requires-python"])
    python = ".".join(map(str, sys.version_info[:3]))
    if python not in required:
        raise RuntimeError(f"Expected Python {required}, found {python}.")
    return project


def find_torch(overrides: dict[str, str]) -> Path | None:
    """Match CMake's explicit package and prefix choices before auto-discovery."""
    directory = overrides.get("Torch_DIR", "")
    if _cmake_enabled(directory):
        return Path(directory).resolve().parent.parent.parent
    root = overrides.get("Torch_ROOT", "")
    if _cmake_enabled(root):
        return Path(root).resolve()
    root = overrides.get("PYTORCH_ROOT", os.environ.get("PYTORCH_ROOT", ""))
    if _cmake_enabled(root):
        package = Path(root).absolute()
        if not (package / "version.py").is_file():
            raise RuntimeError(
                f"Expected a torch package directory at PYTORCH_ROOT={root!r}."
            )
        return package

    spec = find_spec("torch")
    if spec is not None and spec.submodule_search_locations:
        return Path(spec.submodule_search_locations[0])
    # pip isolates imports while running the backend with the target interpreter.
    # Reuse its installed headers and libraries without importing the runtime.
    package = Path(get_path("platlib")) / "torch"
    return package if (package / "version.py").is_file() else None


def resolve_torch(root: Path | None) -> Version | None:
    """Identify the PyTorch release selected for native extensions."""
    default = read_pyproject()["tool"]["deepmd_build_backend"]["torch"]
    if root is None:
        version = os.environ.get("PYTORCH_VERSION")
        if not version:
            return None
    elif (root / "version.py").is_file():
        # Package replacement can preserve the timestamp and size used to
        # validate bytecode. Read version.py from the selected installation.
        version = runpy.run_path(str(root / "version.py"), run_name="torch.version")[
            "__version__"
        ]
    elif (root / "build-version").is_file():
        version = (root / "build-version").read_text(encoding="utf-8").strip()
    else:
        raise RuntimeError(f"Expected version.py or build-version in {root}.")
    release = Version(version)
    if not Requirement(default).specifier.contains(release, prereleases=False):
        raise RuntimeError(f"Expected {default}, found torch {version}.")
    return release


def _torch_requirement(version: Version | None) -> str:
    # Prefix matching accepts CPU and CUDA local versions of the same release.
    if version is not None:
        return f"torch=={version.major}.{version.minor}.{version.micro}.*"
    return read_pyproject()["tool"]["deepmd_build_backend"]["torch"]


def torch_runtime(version: Version | None = None) -> tuple[str, ...]:
    """Select portable dependencies or pin the ABI used by native extensions."""
    backend = read_pyproject()["tool"]["deepmd_build_backend"]
    return _torch_requirement(version), backend["vesin"], backend["vesin-torch"]


@dataclass(frozen=True)
class BuildConfig:
    """CMake settings and matching Python dependencies for one build."""

    settings: dict[str, Any]
    enable_ipi: bool
    use_rocm: bool
    build_requires: tuple[str, ...]
    runtime_requires: tuple[str, ...]


BuildState = Literal["wheel", "editable", "metadata_wheel", "metadata_editable"]


def _cmake_defaults() -> dict[str, str]:
    """Set all feature switches when reusing a build tree between wheel builds."""
    variant = os.environ.get("DP_VARIANT", "cpu").strip().lower() or "cpu"
    if variant not in {"cpu", "cuda", "rocm"}:
        raise RuntimeError(f"Expected DP_VARIANT=cpu, cuda or rocm, got {variant!r}.")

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
    }
    return {
        key: str(int(value)) if isinstance(value, bool) else value
        for key, value in values.items()
    }


def _cmake_overrides(
    settings: dict[str, Any], state: BuildState
) -> tuple[dict[str, str], bool | None]:
    """Resolve frontend definitions and ordered -D arguments as passed to CMake."""
    effective = SettingsReader(read_pyproject(), settings, state=state).settings
    # Even a compiler-free wheel needs the generated deepmd.lib metadata.
    install = effective.install
    if not effective.wheel.cmake or (
        (install.components or install.targets) and "python" not in install.components
    ):
        raise ValueError(
            "DeePMD-kit requires wheel.cmake=true and the python install component. "
            "Use DP_ENABLE_PYTORCH=0 to disable the native PyTorch operators."
        )
    if Path(effective.wheel.install_dir) != Path("."):
        raise ValueError(
            "CMake installs deepmd/lib relative to the wheel root. "
            "Remove the wheel.install-dir override."
        )
    env = os.environ.copy()
    set_environment_from_settings(env, effective)
    args = get_cmake_args_from_settings(effective, env)
    parser = ArgumentParser(add_help=False)
    parser.add_argument("-D", dest="defines", action="append", default=[])
    options, _ = parser.parse_known_args(args)
    defines = {
        key.partition(":")[0].strip(): value
        for key, value in effective.cmake.define.items()
    }
    for definition in options.defines:
        key, _, value = definition.partition("=")
        defines[key.partition(":")[0].strip()] = value
    # Preload scripts and cache removals can change the selected targets.
    platlib = effective.wheel.platlib
    if platlib is None and any(arg.startswith(("-C", "-U")) for arg in args):
        platlib = True
    return defines, platlib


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
    overrides, platlib = _cmake_overrides(settings, state)
    defaults = _cmake_defaults()
    selected = defaults | overrides
    enable_ipi = _cmake_enabled(selected["ENABLE_IPI"])
    lammps = _cmake_enabled(selected["LAMMPS_VERSION"]) or _cmake_enabled(
        selected["LAMMPS_SOURCE_ROOT"]
    )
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
    native_ops = _cmake_enabled(selected["ENABLE_PYTORCH"])
    if platlib is False and (native_ops or _cmake_enabled(build_cpp)):
        raise ValueError(
            "Native libraries require a platform wheel. Remove wheel.platlib=false."
        )
    if native_ops:
        use_cuda = _cmake_enabled(selected["USE_CUDA_TOOLKIT"])
        if use_cuda and not os.environ.get("CUDA_HOME"):
            warnings.warn(
                "CUDA_HOME is unset. For jobs that compile CUDA code with PyTorch, "
                "set CUDA_HOME to the CUDA toolkit directory before starting Python.",
                UserWarning,
                stacklevel=2,
            )
        # A reused build directory must not supply a higher-priority package
        # selector from a different wheel. Direct CMake builds retain their cache.
        for name in ("Torch_DIR", "Torch_ROOT"):
            if name not in overrides:
                defaults[name] = ""
        pt_root = find_torch(overrides)
        torch_version = resolve_torch(pt_root)
    elif platlib is None and not _cmake_enabled(build_cpp):
        settings = {"wheel.py-api": "py313", "wheel.platlib": "false"} | settings

    runtime_requires = torch_runtime(torch_version)
    if native_ops and pt_root is None:
        if torch_version is not None:
            # A local version selects a device build from a package index.
            # Installed wheels may omit this tag in METADATA.
            build_requires.append(
                f"torch=={torch_version}"
                if torch_version.local
                else _torch_requirement(torch_version)
            )
        elif cibuildwheel:
            build_requires.extend(read_pyproject()["dependency-groups"]["pin_pytorch"])
        else:
            # Resolve an ABI supported by the bindings before pinning it.
            backend = read_pyproject()["tool"]["deepmd_build_backend"]
            build_requires.extend((backend["torch"], backend["vesin-torch"]))
    # Repaired wheels load MPI from the host package on Linux and macOS.
    if native_ops and cibuildwheel and sys.platform in {"linux", "darwin"}:
        build_requires.append("mpich")
        runtime_requires += ("mpich",)

    defaults["PYTORCH_ROOT"] = str(pt_root) if pt_root else ""
    defaults["DEEPMD_TORCH_VERSION"] = (
        torch_version.base_version if torch_version else ""
    )
    # Preload scripts and cache removals can override parsed definitions.
    # Check the effective targets before building a wheel with this metadata.
    defaults["DEEPMD_WHEEL_FEATURES"] = ";".join(
        key
        for key, enabled in (
            ("BUILD_PY_IF", True),
            ("BUILD_CPP_IF", _cmake_enabled(build_cpp)),
            ("ENABLE_IPI", enable_ipi),
            ("ENABLE_PYTORCH", native_ops),
            ("CIBUILDWHEEL", cibuildwheel),
        )
        if enabled
    )
    cmake_settings = {f"cmake.define.{key}": val for key, val in defaults.items()}
    return BuildConfig(
        settings=cmake_settings | settings,
        enable_ipi=enable_ipi,
        use_rocm=_cmake_enabled(selected["USE_ROCM_TOOLKIT"]),
        build_requires=tuple(build_requires),
        runtime_requires=runtime_requires,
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
    append_flags = config.use_rocm and extra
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
