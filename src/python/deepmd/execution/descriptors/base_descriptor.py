# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor import BaseDescriptor as BaseDescriptorDP
from deepmd.dpmodel.descriptor.descriptor import (
    DescriptorOp,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.bindings.state import (
    share_parameters,
)


class DescriptorModule(Module):
    """Run both graph and slot evaluation through the PyTorch module hooks."""

    forward = DescriptorOp.__call__

    @property
    def may_have_unused_parameters(self) -> bool:
        """Whether a forward can bypass registered descriptor parameters."""
        return False

    def bind_calibration_parameters(self, source: "DescriptorModule") -> None:
        """Environment statistics use the input geometry alone by default."""


class EnvironmentDescriptor(DescriptorModule):
    """Share SE and attention weights with pooled environment statistics."""

    _type_embedding_cls: type | None = None

    def share_params(
        self,
        base_class: "EnvironmentDescriptor",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind weights and normalization while keeping each task's exclusions.

        Level zero shares all weights. Level one shares only the type embedding
        when present. Each compatible block shares its owner's buffers. The
        task group pools raw moments once, except during restart.
        """
        if type(self) is not type(base_class):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if shared_level == 1 and self._type_embedding_cls is not None:
            share_parameters(self.type_embedding, base_class.type_embedding)
            return
        if shared_level != 0:
            raise NotImplementedError(
                f"{type(self).__name__} does not support shared_level={shared_level}."
            )
        share_parameters(self, base_class)
        for block, base in zip(
            self._environment_blocks(), base_class._environment_blocks(), strict=True
        ):
            # Independently selected quotas have distinct slot layouts.
            if block.get_sel() != base.get_sel():
                continue
            block.set_stat_mean_and_stddev(*base.get_stat_mean_and_stddev())


class BaseDescriptor(BaseDescriptorDP, registry=BaseDescriptorDP):
    """Construct a PyTorch descriptor from a registered portable type."""


class GraphLowerState:
    """Keep the task's selection of full or bounded neighbors in checkpoints.

    The device buffer follows the model. The plain flag makes the decision
    constant during tracing, including when the model tensors are fake.
    """

    _state_key = "graph_lower_disabled"

    @staticmethod
    def disabled_paths(state_dict: Mapping[str, Any], task: str) -> set[str]:
        """Return task-relative descriptor paths using bounded neighbors."""
        prefix = f"model.{task}."
        suffix = "." + GraphLowerState._state_key
        return {
            name.removeprefix(prefix).removesuffix(suffix)
            for name, value in state_dict.items()
            if name.startswith(prefix) and name.endswith(suffix) and value
        }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer(
            self._state_key, torch.tensor(False, device="cpu", dtype=torch.bool)
        )

    def disable_graph_lower(self) -> None:
        super().disable_graph_lower()
        self.graph_lower_disabled.fill_(True)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + self._state_key
        if key not in state_dict:
            state_dict[key] = self.graph_lower_disabled.detach().clone()
        self._graph_lower_disabled = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
