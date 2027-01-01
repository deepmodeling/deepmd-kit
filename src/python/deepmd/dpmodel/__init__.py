# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical model definitions and component selection."""

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.definition.registry import (
    Component,
    lookup,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.assembly.build import (
        build,
    )

__all__ = ["Component", "build", "lookup"]


def __getattr__(name: str) -> Any:
    """Import the model implementation only when construction is requested."""
    if name == "build":
        from deepmd.dpmodel.assembly.build import (
            build,
        )

        return build
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
