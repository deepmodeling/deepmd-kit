# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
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
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.execution.layers.module import (
    Module,
    matching_weights,
    share_parameters,
)


def check_saved_indices(
    state: Mapping[str, Any], key: str, expected: torch.Tensor, definition: str
) -> None:
    """Validate an archived index table against its defining configuration."""
    if key not in state:
        return
    saved = state[key]
    if (
        not isinstance(saved, torch.Tensor)
        or saved.dtype != expected.dtype
        or not torch.equal(saved, expected.to(saved.device))
    ):
        raise ValueError(
            f"Checkpoint indices at {key!r} disagree with the {definition}."
        )


def has_trainable_parameters(*modules: torch.nn.Module | None) -> bool:
    """Check the bound projections and residuals, including partially frozen layers."""
    return any(
        parameter.requires_grad
        for module in modules
        if module is not None
        for parameter in module.parameters()
    )


class DescriptorModule(Module):
    """Run both graph and slot evaluation through the PyTorch module hooks."""

    forward = DescriptorOp.__call__

    def may_have_unused_parameters(self, fitting: BaseFitting) -> bool:
        """Whether the fitting can bypass trainable descriptor parameters."""
        return False

    def bind_calibration_parameters(self, source: "DescriptorModule") -> None:
        """Environment statistics use the input geometry alone by default."""


class EnvironmentDescriptor(DescriptorModule):
    """Share SE and attention weights with pooled environment statistics."""

    _type_embedding_cls: type | None = None

    def element_tables(self) -> Iterator[torch.Tensor]:
        """Yield state with one row per atom type in the descriptor's order."""
        if (
            self._type_embedding_cls is not None
            and not self.type_embedding.use_econf_tebd
        ):
            yield self.type_embedding.embedding_net[0].w
        for block in self._environment_blocks():
            yield from block.get_stat_mean_and_stddev()

    def _shared_modules(
        self, source: "EnvironmentDescriptor", level: int
    ) -> tuple[torch.nn.Module, torch.nn.Module]:
        """Identify the target and source weights for sampling and binding."""
        if type(self) is not type(source):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if level == 0:
            return self, source
        if level == 1 and self._type_embedding_cls is not None:
            return self.type_embedding, source.type_embedding
        raise NotImplementedError(
            f"{type(self).__name__} does not support shared_level={level}."
        )

    def validate_sharing(self, source: "EnvironmentDescriptor", level: int) -> None:
        """Verify the shared slots without attaching the source buffers."""
        matching_weights(*self._shared_modules(source, level))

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
        share_parameters(*self._shared_modules(base_class, shared_level))
        if shared_level != 0:
            return
        for block, base in zip(
            self._environment_blocks(), base_class._environment_blocks(), strict=True
        ):
            # Independently selected quotas have distinct slot layouts.
            if block.get_sel() != base.get_sel():
                continue
            block.set_stat_mean_and_stddev(*base.get_stat_mean_and_stddev())


class BaseDescriptor(BaseDescriptorDP, registry=BaseDescriptorDP):
    """Construct a PyTorch descriptor from a registered portable type."""


class NeighborSelectionState:
    """Keep the task's selection of full or ranked neighbors in checkpoints.

    The device buffer follows the model. The plain flag makes the decision
    constant during tracing, including when the model tensors are fake.
    """

    _state_key = "graph_lower_disabled"

    @staticmethod
    def ranked_paths(state_dict: Mapping[str, Any], task: str) -> set[str]:
        """Return task-relative descriptor paths using ranked neighbors."""
        prefix = f"model.{task}."
        suffix = "." + NeighborSelectionState._state_key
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

    def select_ranked_neighbors(self) -> None:
        super().select_ranked_neighbors()
        getattr(self, self._state_key).fill_(True)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + self._state_key
        if key not in state_dict:
            state_dict[key] = getattr(self, self._state_key).detach().clone()
        self._ranked_neighbors = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
