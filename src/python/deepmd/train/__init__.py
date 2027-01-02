# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train models and resume from full training checkpoints."""

from typing import (
    TYPE_CHECKING,
    Any,
)

from .progress.result import (
    PublishedCheckpoint,
    TrainingResult,
)

if TYPE_CHECKING:
    from deepmd.train.session.workflow import (
        ResolvedTraining,
        resolve,
        run,
    )

__all__ = [
    "PublishedCheckpoint",
    "ResolvedTraining",
    "TrainingResult",
    "resolve",
    "run",
]


def __getattr__(name: str) -> Any:
    """Keep training field queries independent of the workflow."""
    if name not in {"ResolvedTraining", "resolve", "run"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .session import (
        workflow,
    )

    return getattr(workflow, name)
