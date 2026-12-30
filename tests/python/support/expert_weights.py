# SPDX-License-Identifier: LGPL-3.0-or-later
"""Deterministic initialization of portable expert maps and task increments."""

from collections.abc import (
    Callable,
)

import numpy as np

from deepmd.dpmodel.nn.expert_linear import (
    ExpertWeights,
)
from deepmd.dpmodel.nn.expert_route import (
    ExpertComponent,
)

EXPERT_ARRAYS = ("element_weight", "element_bias", "expert_weight", "expert_bias")


def set_expert_arrays(
    layer: ExpertWeights, draw: Callable[[np.ndarray], np.ndarray]
) -> None:
    for name in EXPERT_ARRAYS:
        value = getattr(layer, name)
        if value is not None:
            setattr(layer, name, draw(value))


def set_component_state(
    component: ExpertComponent, draw: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Replace every expert array and task increment of a component by ``draw(array)``."""
    maps, _ = component._unit_maps()
    for layer in maps:
        set_expert_arrays(layer, draw)
    component.task_weight = [draw(value) for value in component.task_weight]
    component.task_bias = [draw(value) for value in component.task_bias]
    if component.adam_task_embedding is not None:
        component.adam_task_embedding = draw(component.adam_task_embedding)
