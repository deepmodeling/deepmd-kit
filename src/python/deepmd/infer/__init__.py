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
    from deepmd.execution.runtime.precision import (
        prediction_precision,
    )

    from .analysis.evaluation import (
        DatasetSplit,
        evaluate_dataset,
    )
    from .analysis.predictions import (
        iter_predictions,
    )
    from .embed import (
        write_embeddings,
    )
    from .model_devi import (
        model_deviation,
        write_model_deviation,
    )
    from .session import (
        Session,
        open_session,
    )

__all__ = [
    "DatasetSplit",
    "Session",
    "evaluate_dataset",
    "iter_predictions",
    "model_deviation",
    "open_session",
    "prediction_precision",
    "write_embeddings",
    "write_model_deviation",
]


def __getattr__(name: str) -> Any:
    """Load only the operation requested by the caller."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "prediction_precision":
        module = "deepmd.execution.runtime.precision"
    elif name in {"Session", "open_session"}:
        module = ".session"
    elif name == "write_embeddings":
        module = ".embed"
    elif name in {"model_deviation", "write_model_deviation"}:
        module = ".model_devi"
    elif name == "iter_predictions":
        module = ".analysis.predictions"
    else:
        module = ".analysis.evaluation"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
