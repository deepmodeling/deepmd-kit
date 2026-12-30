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

from deepmd.pt_expt.checkpoint import (
    select_checkpoint_head,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)
from deepmd.pt_expt.model.state import (
    ModelState,
)

if TYPE_CHECKING:
    from deepmd.config.branches import (
        CheckpointHead,
    )
    from deepmd.pt_expt.model.model import (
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


def _checkpoint_model_key(key: str) -> str | None:
    """Map a task weight to its model key, excluding compiled graph artifacts.

    The wrapper owns only the level directly below the task. A task or a
    submodule of its underlying model can independently use the same names.
    """
    if not key.startswith("model."):
        return key
    task, _, name = key.removeprefix("model.").partition(".")
    if name.startswith(("compiled_forward_lower.", "_task_")):
        return None
    if name.startswith("original_model."):
        return f"model.{task}.{name.removeprefix('original_model.')}"
    return key


def checkpoint_weights(state: dict[str, Any]) -> dict[str, Any]:
    """Resolve archived wrapper paths without modifying the supplied state."""
    if not isinstance(state, dict):
        raise ValueError("Expected a dictionary of model weights.")
    weights = state
    for key, value in state.items():
        if not isinstance(key, str):
            raise ValueError(f"Expected a string model state key, got {key!r}.")
        target = _checkpoint_model_key(key)
        if target == key:
            continue
        if weights is state:
            weights = state.copy()
        del weights[key]
        if target is not None:
            if target in weights:
                raise ValueError(f"Duplicate checkpoint weights for {target!r}.")
            weights[target] = value
    return weights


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
    state = checkpoint_weights(state)
    state, script, selected = select_checkpoint_head(
        state, head, require_head=require_head
    )
    return CheckpointModel(restore_model_state(state), script, selected)
