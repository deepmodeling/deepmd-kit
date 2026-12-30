# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dynamic project metadata provider for scikit-build-core."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from .config import (
    read_pyproject,
    resolve_build_config,
)
from .frameworks import (
    apply_framework_overlays,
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


def _expand_optional_dependencies(table: Mapping[str, Any]) -> dict[str, list[str]]:
    """Flatten shared dependency fragments into each extra's PEP 508 list."""
    shared: Mapping[str, list[str]] = table.get("shared", {})
    includes: Mapping[str, list[str]] = table.get("extra-includes", {})
    extras: dict[str, list[str]] = {
        name: list(reqs) for name, reqs in table["optional-dependencies"].items()
    }
    for extra_name, group_names in includes.items():
        if extra_name not in extras:
            raise KeyError(
                f"extra-includes references unknown optional-dependency {extra_name!r}."
            )
        target = extras[extra_name]
        for group_name in group_names:
            if group_name not in shared:
                raise KeyError(
                    f"extra-includes[{extra_name!r}] references unknown shared group {group_name!r}."
                )
            for req in shared[group_name]:
                if req not in target:
                    target.append(req)
    return extras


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

    if field == "scripts":
        scripts = dict(backend_cfg["scripts"])
        if _BUILD_STATE != "sdist":
            scripts.update(resolve_build_config().extra_scripts)
        return {"scripts": scripts}

    extras = _expand_optional_dependencies(backend_cfg)
    if _BUILD_STATE != "sdist":
        extras = apply_framework_overlays(extras, resolve_build_config())
    return {"optional-dependencies": extras}
