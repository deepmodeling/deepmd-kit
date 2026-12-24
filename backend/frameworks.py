# SPDX-License-Identifier: LGPL-3.0-or-later
"""Framework version discovery, build-time requirements, and ABI metadata overlays."""

from __future__ import (
    annotations,
)

import importlib.util
import os
import re
from functools import (
    lru_cache,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

from packaging.requirements import (
    Requirement,
)
from packaging.version import (
    Version,
)

from .config import (
    read_dependency_group,
    read_pyproject,
)

if TYPE_CHECKING:
    from .config import (
        BuildConfig,
    )


@lru_cache
def read_tf_version(tf_path: str | Path | None) -> str:
    """Read the installed TensorFlow version from its headers or package metadata."""
    if not tf_path:
        return ""
    base = Path(tf_path)
    version_file = base / "include" / "tensorflow" / "core" / "public" / "version.h"
    major = minor = patch = None
    suffix = ""
    if version_file.is_file():
        with version_file.open() as fh:
            for line in fh:
                if line.startswith("#define TF_MAJOR_VERSION"):
                    major = line.split()[-1]
                elif line.startswith("#define TF_MINOR_VERSION"):
                    minor = line.split()[-1]
                elif line.startswith("#define TF_PATCH_VERSION"):
                    patch = line.split()[-1]
                elif line.startswith("#define TF_VERSION_SUFFIX"):
                    suffix = line.split()[-1].strip('"')
    if None in (major, minor, patch):
        # TensorFlow 2.20+ stores the version in tools/pip_package/setup.py.
        setup_file = base / "tools" / "pip_package" / "setup.py"
        if setup_file.is_file():
            with setup_file.open() as fh:
                for line in fh:
                    match = re.search(
                        r"_VERSION[ \t]*=[ \t]*'(\d+)\.(\d+)\.(\d+)([a-zA-Z0-9]*)?'",
                        line,
                    )
                    if match:
                        major, minor, patch, suffix = match.groups()
                        suffix = suffix or ""
                        break
    if None in (major, minor, patch):
        raise RuntimeError(f"Failed to read TensorFlow version from {tf_path!r}.")
    return f"{major}.{minor}.{patch}{suffix}"


@lru_cache
def read_pt_version(pt_path: str | Path | None) -> str:
    """Read the installed PyTorch version from ``torch/version.py``."""
    if not pt_path:
        return ""
    version_file = Path(pt_path) / "version.py"
    spec = importlib.util.spec_from_file_location("torch.version", version_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load PyTorch version module at {version_file}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.__version__)


def _static_optional_deps() -> dict[str, list[str]]:
    raw = read_pyproject()["tool"]["deepmd_build_backend"]["optional-dependencies"]
    return {name: list(reqs) for name, reqs in raw.items()}


def tf_build_requires(config: BuildConfig) -> list[str]:
    """Return PEP 517 build-time TensorFlow requirements when not preinstalled."""
    if not config.enable_tensorflow or config.tf_root is not None:
        return []
    requires: list[str] = []
    tf_version = os.environ.get("TENSORFLOW_VERSION", "")
    if config.cibuildwheel and not tf_version:
        requires.extend(read_dependency_group("pin_tensorflow_cpu"))
    extras = apply_tf_extra_overlay(_static_optional_deps(), tf_version)
    requires.extend(extras["cpu"])
    return requires


def pt_build_requires(config: BuildConfig) -> list[str]:
    """Return PEP 517 build-time PyTorch requirements when not preinstalled."""
    if not config.enable_pytorch or config.pt_root is not None:
        return []
    requires: list[str] = []
    pt_version = os.environ.get("PYTORCH_VERSION", "")
    if config.cibuildwheel and not pt_version:
        requires.extend(read_dependency_group("pin_pytorch_cpu"))
    torch_req = (
        f"torch=={Version(pt_version).base_version}.*" if pt_version else "torch>=2.1.0"
    )
    requires.append(torch_req)
    return requires


def _pin_requirement(spec: str, package: str, version_clause: str) -> str:
    """Pin ``package`` in a PEP 508 requirement string while preserving markers."""
    req = Requirement(spec)
    if req.name.lower() != package:
        return spec
    marker = f"; {req.marker}" if req.marker is not None else ""
    return f"{req.name}{version_clause}{marker}"


def apply_tf_extra_overlay(
    extras: dict[str, list[str]], tf_version: str
) -> dict[str, list[str]]:
    """Overlay compiled TensorFlow ABI pins onto static optional-dependencies."""
    result = {name: list(reqs) for name, reqs in extras.items()}
    if not tf_version:
        return result

    ver = Version(tf_version)
    pin = f"=={tf_version}"
    result["cpu"] = [
        _pin_requirement(
            _pin_requirement(spec, "tensorflow-cpu", pin), "tensorflow", pin
        )
        for spec in result["cpu"]
        if not (
            Requirement(spec).name.lower() == "tensorflow-cpu"
            and Requirement(spec).marker is not None
            and "Windows" in str(Requirement(spec).marker)
        )
    ]
    result["gpu"] = [
        _pin_requirement(spec, "tensorflow", pin) for spec in result["gpu"]
    ]
    if ver < Version("2.12"):
        # TensorFlow < 2.12 uses protobuf 3.x and needs libpython preloaded.
        result["cpu"].append("protobuf<3.20")
        result["gpu"].append("protobuf<3.20")
        result["lmp"].append("find_libpython")
        result["ipi"].append("find_libpython")
    return result


def apply_pt_extra_overlay(
    extras: dict[str, list[str]],
    pt_version: str,
    *,
    cibuildwheel: bool = False,
) -> dict[str, list[str]]:
    """Overlay compiled PyTorch ABI pins and wheel runtime libraries."""
    result = {name: list(reqs) for name, reqs in extras.items()}
    torch_reqs = result["torch"]

    if pt_version:
        ver = Version(pt_version)
        # PEP 440 prefix matching matches local versions such as `2.11.0+cpu`.
        torch_pin = f"=={ver.base_version}.*"
        torch_reqs = [_pin_requirement(spec, "torch", torch_pin) for spec in torch_reqs]
        if ver < Version("2.3"):
            # Vesin's torch bindings require PyTorch >= 2.3.
            torch_reqs = [
                spec
                for spec in torch_reqs
                if Requirement(spec).name.lower() not in {"vesin", "vesin-torch"}
            ]

    if cibuildwheel and "mpich" not in torch_reqs:
        torch_reqs.append("mpich")

    result["torch"] = torch_reqs
    return result


def apply_framework_overlays(
    extras: dict[str, list[str]], config: BuildConfig
) -> dict[str, list[str]]:
    """Apply compiled framework ABI overlays without leaking CI build pins."""
    tf_version = config.tf_version or (
        os.environ.get("TENSORFLOW_VERSION", "") if config.enable_tensorflow else ""
    )
    pt_version = config.pt_version or (
        os.environ.get("PYTORCH_VERSION", "") if config.enable_pytorch else ""
    )
    result = apply_tf_extra_overlay(extras, tf_version)
    result = apply_pt_extra_overlay(
        result,
        pt_version,
        cibuildwheel=config.cibuildwheel and config.enable_pytorch,
    )
    return result
