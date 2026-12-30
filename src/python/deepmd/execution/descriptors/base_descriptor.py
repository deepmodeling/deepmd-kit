# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor import BaseDescriptor as BaseDescriptorDP
from deepmd.dpmodel.descriptor.descriptor import (
    DescriptorOp,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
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

    def bind_calibration_parameters(self, source: "DescriptorModule") -> None:
        """Environment statistics use the input geometry alone by default."""


class EnvironmentDescriptor(DescriptorModule):
    """Share SE and attention weights with pooled environment statistics."""

    _type_embedding_cls: type | None = None

    def _environment_blocks(self) -> tuple[DescriptorModule, ...]:
        """Return the owners of the environment normalization buffers."""
        return (self,)

    def share_params(
        self,
        base_class: "EnvironmentDescriptor",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Bind weights and normalization while keeping each task's exclusions.

        Level zero shares all weights. Level one shares only the type embedding
        when present. A restart reads the pooled statistics from the checkpoint.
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
            if not resume:
                merge_env_stat(base, block, model_prob)
            block.set_stat_mean_and_stddev(*base.get_stat_mean_and_stddev())


class BaseDescriptor(BaseDescriptorDP, registry=BaseDescriptorDP):
    """Construct a PyTorch descriptor from a registered portable type."""


class GraphLowerState:
    """Keep the task's selection of full or bounded neighbors in checkpoints.

    The device buffer follows the model. The plain flag makes the decision
    constant during tracing, including when the model tensors are fake.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "graph_lower_disabled", torch.tensor(False, device="cpu", dtype=torch.bool)
        )

    def disable_graph_lower(self) -> None:
        super().disable_graph_lower()
        self.graph_lower_disabled.fill_(True)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + "graph_lower_disabled"
        if key not in state_dict:
            state_dict[key] = self.graph_lower_disabled.detach().clone()
        self._graph_lower_disabled = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
