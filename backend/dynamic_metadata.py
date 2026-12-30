# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dynamic project metadata provider for scikit-build-core."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from dependency_groups import resolve as resolve_dependency_group
from packaging.version import (
    Version,
)

from .config import (
    read_pyproject,
    resolve_build_config,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

__all__ = ["build_state", "dynamic_metadata", "dynamic_wheel"]

_BUILD_STATE: str | None = None


def __dir__() -> list[str]:
    return __all__


def build_state(state: str) -> None:
    """Record the active scikit-build-core build phase (sdist vs wheel/editable)."""
    global _BUILD_STATE
    _BUILD_STATE = state


def dynamic_wheel(settings: Mapping[str, object]) -> dict[str, bool]:
    """Declare PEP 643 dynamic metadata fields that vary between sdist and wheel."""
    field = settings.get("field")
    if field in {"optional-dependencies", "scripts"}:
        return {str(field): True}
    return {}


def dynamic_metadata(
    settings: Mapping[str, object],
    _project: Mapping[str, Any],
) -> dict[str, Any]:
    """Return one metadata fragment using scikit-build-core's dynamic provider protocol."""
    field = settings.get("field")
    if not isinstance(field, str) or field not in {
        "optional-dependencies",
        "scripts",
    }:
        raise ValueError(f"Unsupported dynamic metadata field: {field!r}")

    backend_cfg = read_pyproject()["tool"]["deepmd_build_backend"]

    config = None if _BUILD_STATE == "sdist" else resolve_build_config()
    if field == "scripts":
        scripts = dict(backend_cfg["scripts"])
        if config and config.enable_ipi:
            scripts["dp_ipi"] = "deepmd.entrypoints.ipi:dp_ipi"
        return {"scripts": scripts}

    extras = backend_cfg["optional-dependencies"]
    groups = backend_cfg["shared"] | extras
    if config and config.torch_runtime:
        groups["torch-runtime"] = config.torch_runtime
        if config.torch_version is not None and config.torch_version < Version("2.3"):
            groups["vesin-bindings"] = ()
    return {
        "optional-dependencies": {
            name: list(resolve_dependency_group(groups, name)) for name in extras
        }
    }
