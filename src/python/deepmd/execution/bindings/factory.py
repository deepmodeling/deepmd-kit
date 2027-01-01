# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct live PyTorch models from input definitions and selected weights."""

from typing import (
    Any,
)

import torch

from deepmd.checkpoint.definition import (
    restore_definition,
)
from deepmd.config.factory import (
    ModelFactory,
    prepare_model_config,
)
from deepmd.execution.bindings import (
    atomic_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.checkpoint import (
    load_model_state,
    select_checkpoint_head,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
    CheckpointHead,
)

_FACTORY = ModelFactory(BaseModel, atomic_model)


@torch.inference_mode(False)
def get_model(
    data: dict,
    *,
    reference_state: dict[str, Any] | None = None,
    prefix: str = f"model.{DEFAULT_TASK_KEY}.",
) -> BaseModel:
    """Construct one task, restoring any saved tabulated terms.

    The parameters and buffers participate in local autograd for forces,
    even when the caller constructs and evaluates the model in inference mode.

    Parameters
    ----------
    data
        A single task definition.
    reference_state
        Checkpoint containing the task's spline grids and any recorded
        pair-embedding prior. These determine tensor shapes. On restart,
        the trainer restores task weights before binding shared parameters.
    prefix
        Task prefix in the checkpoint when the complete state is available.
    """
    definition = prepare_model_config(
        data,
        fitting_base=BaseModel._fitting_base,
        recorded=reference_state is not None,
    )
    if reference_state is not None:
        definition = restore_definition(definition, reference_state, prefix)
    return _FACTORY.get_model(definition)


def restore_model_state(state: dict[str, Any]) -> BaseModel:
    """Bind the parameters and persistent buffers of one selected checkpoint."""
    model = get_model(state["_extra_state"]["model_params"], reference_state=state)
    ModelState(model).load_state_dict(state)
    return model


def restore_checkpoint_head(
    path: str, head: CheckpointHead = None, *, require_head: bool = False
) -> tuple[BaseModel, dict[str, Any], dict[str, Any]]:
    """Read one checkpoint branch and return the eval model, full script and params."""
    selected = select_checkpoint_head(
        load_model_state(path), head, require_head=require_head
    )
    return restore_model_state(selected.state).eval(), selected.script, selected.params
