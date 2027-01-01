# SPDX-License-Identifier: LGPL-3.0-or-later
"""Construct live PyTorch models from input definitions and selected weights."""

from copy import (
    deepcopy,
)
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
from deepmd.dpmodel.charge_state import (
    validate_charge_state,
)
from deepmd.execution.bindings import (
    atomic_model,
)
from deepmd.execution.bindings.models import (
    BaseModel,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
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
    # Record expanded presets before injecting tensor-backed spline grids
    # and priors. The saved definition must be independent of the input object.
    recorded = deepcopy(definition if "preset" in data else data)
    if reference_state is not None:
        definition = restore_definition(definition, reference_state, prefix)
    model = _FACTORY.get_model(definition)
    model.definition = recorded
    if "_fixed_charge_spin" in definition:
        model.fixed_charge_spin = tuple(
            validate_charge_state(definition["_fixed_charge_spin"])
        )
    return model
