# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prediction and analysis of atomistic models."""

from importlib import (
    import_module,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from .api import (
        DeepDensity,
        DeepDOS,
        DeepEval,
        DeepPopulation,
        DeepPot,
        DeepProperty,
        DeepTensor,
    )
    from .prediction import (
        Session,
        open_session,
    )

__all__ = [
    "DeepDOS",
    "DeepDensity",
    "DeepEval",
    "DeepPopulation",
    "DeepPot",
    "DeepProperty",
    "DeepTensor",
    "Session",
    "open_session",
]


def __getattr__(name: str) -> Any:
    """Load only the operation requested by the caller."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in {"Session", "open_session"}:
        module = "prediction"
    else:
        module = "api"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
