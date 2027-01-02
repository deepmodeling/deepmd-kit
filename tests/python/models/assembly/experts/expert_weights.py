# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic initialization of expert maps and task increments."""

from collections.abc import (
    Callable,
)

import numpy as np
import torch

from deepmd.dpmodel.nn.experts.routing import (
    ExpertComponent,
)

EXPERT_ARRAYS = ("element_weight", "element_bias", "expert_weight", "expert_bias")


@torch.no_grad()
def set_component_state(
    component: ExpertComponent,
    draw: Callable[[torch.Tensor], torch.Tensor | np.ndarray],
) -> None:
    """Initialize the expert and task parameters without replacing their identities."""
    maps, _ = component._unit_maps()
    for layer in maps:
        for name in EXPERT_ARRAYS:
            value = getattr(layer, name)
            if value is not None:
                value.copy_(torch.as_tensor(draw(value)))
    for value in component.branch_local_parameters():
        value.copy_(torch.as_tensor(draw(value)))
