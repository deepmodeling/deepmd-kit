# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trainable routing coefficients and task-local expert parameters."""

from collections.abc import (
    Iterator,
)

import torch

from deepmd.dpmodel.nn.expert_route import ConditionRouter as ConditionRouterDP
from deepmd.dpmodel.nn.expert_route import (
    ExpertComponent,
)
from deepmd.execution.bindings.module import (
    Module,
)


class ConditionRouter(Module, ConditionRouterDP):
    """Router with separate optimizer roles for embeddings and biases."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        for weight in (
            self.adamw_chg_spin,
            self.adamw_element,
            self.adamw_hidden,
            self.adamw_head,
        ):
            if weight is not None:
                yield weight, "adamw"
        if self.hidden_bias is not None:
            yield self.hidden_bias, "adam"
        yield self.head_bias, "adam"


def expert_parameter_roles(
    owner: ExpertComponent,
) -> Iterator[tuple[torch.Tensor, str]]:
    """Route task weights by row coverage and keep task offsets free of decay.

    A task may cover only a subset of the rows of a shared map. Adaptive
    updates leave inactive rows untouched except for decay toward the
    shared weight.
    """
    for weight in owner.task_weight:
        yield weight, "sparse"
    for bias in owner.task_bias:
        yield bias, "adam"
    if owner.adam_task_embedding is not None:
        yield owner.adam_task_embedding, "adam"
