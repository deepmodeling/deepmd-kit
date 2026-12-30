# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dynamic project metadata provider for scikit-build-core."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from packaging.version import (
    Version,
)

from .config import (
    active_wheel,
    read_pyproject,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

__all__ = ["dynamic_metadata", "dynamic_wheel"]


def dynamic_wheel(settings: Mapping[str, object]) -> dict[str, bool]:
    """Declare PEP 643 dynamic metadata fields that vary between sdist and wheel."""
    field = settings.get("field")
    if field in {"dependencies", "scripts"}:
        return {str(field): True}
    return {}


def dynamic_metadata(
    settings: Mapping[str, object],
    _project: Mapping[str, Any],
) -> dict[str, Any]:
    """Return one metadata fragment using scikit-build-core's dynamic provider protocol."""
    field = settings.get("field")
    if field not in ("dependencies", "scripts"):
        raise ValueError(f"Unsupported dynamic metadata field: {field!r}")

    project = read_pyproject()
    backend_cfg = project["tool"]["deepmd_build_backend"]
    config = active_wheel.get()
    if field == "scripts":
        scripts = dict(backend_cfg["scripts"])
        if config and config.enable_ipi:
            scripts["dp_ipi"] = "deepmd.cli.ipi:dp_ipi"
        return {"scripts": scripts}

    dependencies = [
        *project["dependency-groups"]["numpy-reference"],
        backend_cfg["nvalchemi"],
    ]
    if config and config.runtime_requires:
        dependencies.extend(config.runtime_requires)
    else:
        dependencies.append(backend_cfg["torch"])
    if (
        config is None
        or config.torch_version is None
        or config.torch_version >= Version("2.3")
    ):
        dependencies.extend((backend_cfg["vesin"], backend_cfg["vesin-torch"]))
    return {"dependencies": dependencies}
