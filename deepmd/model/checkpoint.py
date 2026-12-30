# SPDX-License-Identifier: LGPL-3.0-or-later
"""Restore a single model from training weights."""

from __future__ import (
    annotations,
)

from copy import (
    deepcopy,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.model.factory import (
    get_model,
)
from deepmd.model.records import (
    select_checkpoint_head,
)
from deepmd.model.state import (
    ModelState,
)

if TYPE_CHECKING:
    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.model.model import (
        BaseModel,
    )


@dataclass(frozen=True)
class CheckpointModel:
    """One selected model and the complete script used for branch inspection."""

    model: BaseModel
    script: dict[str, Any]
    head: str | None

    @property
    def params(self) -> dict[str, Any]:
        """Return the training parameters of the selected model alone."""
        return (
            self.script if self.head is None else self.script["model_dict"][self.head]
        )


def restore_model_state(state: dict[str, Any]) -> BaseModel:
    """Construct a fresh model from an already selected single-task state."""
    model = get_model(deepcopy(state["_extra_state"]["model_params"]))
    ModelState(model).load_state_dict(state)
    return model


def restore_checkpoint(
    state: dict[str, Any],
    head: CheckpointHead = None,
    *,
    require_head: bool = False,
) -> CheckpointModel:
    """Normalize the model state and strictly restore the selected head.

    Inference accepts an implicit Default task. A CLI freeze requires an
    explicit task for a multi-task checkpoint, including one with a Default.
    """
    state, script, selected = select_checkpoint_head(
        state, head, require_head=require_head
    )
    return CheckpointModel(restore_model_state(state), script, selected)
