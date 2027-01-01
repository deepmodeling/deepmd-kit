# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze a source model or load a self-contained inference program."""

from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from .freezer import (
        freeze,
    )
    from .loader import (
        load,
    )

__all__ = ["freeze", "load"]


def __getattr__(name: str) -> Any:
    if name == "freeze":
        from .freezer import (
            freeze,
        )

        return freeze
    if name == "load":
        from .loader import (
            load,
        )

        return load
    raise AttributeError(name)
