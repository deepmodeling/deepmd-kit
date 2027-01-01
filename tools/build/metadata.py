# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve the version and runtime dependencies before invoking CMake."""

from __future__ import (
    annotations,
)

import re
import sys
import sysconfig
import tomllib
from contextvars import (
    ContextVar,
)
from dataclasses import (
    dataclass,
)
from importlib.metadata import (
    PackageNotFoundError,
    distribution,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from packaging.requirements import (
    Requirement,
)
from packaging.version import (
    Version,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Build:
    version: str
    dependencies: list[str]
    defines: dict[str, str]


# The dynamic metadata protocol does not pass PEP 517 config_settings.
active_build: ContextVar[Build] = ContextVar("active_build")


def base_version() -> str:
    value = (ROOT / "VERSION").read_text(encoding="utf-8").removesuffix("\n")
    if Version(value).public != value:
        raise ValueError(
            f"Expected a canonical public version in VERSION, got {value!r}"
        )
    return value


def release_targets() -> dict[str, Any]:
    with (ROOT / "tools/release/targets.toml").open("rb") as stream:
        return tomllib.load(stream)


def _torch() -> tuple[Version, Path]:
    """Read the distribution visible to this interpreter without importing torch."""
    try:
        dist = distribution("torch")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "A native build requires PyTorch and the build requirements in the "
            "current environment. Install them first and use --no-build-isolation."
        ) from exc
    directory = Path(dist.locate_file("torch/share/cmake/Torch")).resolve()
    if not (directory / "TorchConfig.cmake").is_file():
        raise FileNotFoundError(f"Missing TorchConfig.cmake in {directory}")
    return Version(dist.version), directory


def resolve(native: str | None = None, release: str | None = None) -> Build:
    """Select a portable wheel, a local native build or a release wheel."""
    version = base_version()
    with (ROOT / "pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["tool"]["deepmd"]["dependencies"]
    defines = {}
    expected_torch = None
    if release is not None:
        if native is not None or (ROOT / "PKG-INFO").exists():
            raise ValueError(
                "deepmd.release requires a direct wheel build from the source "
                "checkout without deepmd.native."
            )
        target = release_targets().get(release)
        if not target or "cuda" not in target:
            raise ValueError(f"Unknown CUDA release target {release!r}")
        if (
            sys.implementation.name != "cpython"
            or sysconfig.get_python_version() != target["python"]
            or sysconfig.get_config_var("Py_GIL_DISABLED")
            or sysconfig.get_platform().replace("-", "_") != target["platform"]
        ):
            raise ValueError(
                f"{release} requires standard CPython {target['python']} "
                f"on {target['platform']}."
            )
        native = "nv"
        expected_torch = target["torch"]
        version += f"+{release}"
        defines["DEEPMD_CUDA_VERSION"] = target["cuda"]
        defines["CMAKE_CUDA_ARCHITECTURES"] = ";".join(
            map(str, target["architectures"])
        )
    if native is None:
        return Build(version, dependencies, defines)
    if native not in ("cpu", "nv"):
        raise ValueError(f"Expected deepmd.native=cpu or nv, got {native!r}")
    actual, directory = _torch()
    if expected_torch is not None and str(actual) != expected_torch:
        raise ValueError(f"{release} requires torch=={expected_torch}, found {actual}")
    index, requirement = next(
        (index, dep)
        for index, dep in enumerate(map(Requirement, dependencies))
        if dep.name == "torch"
    )
    if actual not in requirement.specifier:
        raise ValueError(f"Expected {requirement}, found torch {actual}")
    dependencies[index] = f"torch=={actual}"
    defines.update(DEEPMD_NATIVE=native, Torch_DIR=str(directory))
    return Build(version, dependencies, defines)


def _readme(version: str) -> str:
    """Resolve checkout-relative links against the release source."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    url = "https://github.com/deepmodeling/deepmd-kit"
    ref = f"v{Version(version).public}"
    text = re.sub(
        r'((?:srcset|src)=")(?!https?://)(?:\./)?',
        rf"\g<1>{url}/raw/{ref}/",
        text,
    )
    return re.sub(
        r"\]\((?!https?://|#)(?:\./)?",
        f"]({url}/tree/{ref}/",
        text,
    )


def dynamic_metadata(
    settings: Mapping[str, object], project: Mapping[str, Any]
) -> dict[str, Any]:
    """Supply all target-dependent project fields together."""
    build = active_build.get()
    return {
        "version": build.version,
        "dependencies": build.dependencies,
        "readme": {"text": _readme(build.version), "content-type": "text/markdown"},
    }


def dynamic_wheel(settings: Mapping[str, object]) -> dict[str, bool]:
    """Only the local Torch dependency may change when building from an sdist."""
    return {"dependencies": True}
