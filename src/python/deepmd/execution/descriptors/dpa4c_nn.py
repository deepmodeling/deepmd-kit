# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch components for the DPA4C graph descriptor."""

from collections.abc import (
    Iterator,
)

import torch

from deepmd.dpmodel.descriptor import dpa4c_nn as reference
from deepmd.dpmodel.descriptor.dpa4c_nn.mlp import SwiGLUMLP as SwiGLUMLPDP
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.layers.network import (
    SwiGLU,
)

from .type_tables import (
    SeZMTypeEmbedding,
)


class SwiGLUMLP(Module, SwiGLUMLPDP):
    """Bind the gated activation between the affine maps."""

    _activation_cls = SwiGLU


class BlockAttention(Module, reference.BlockAttention):
    """Attention and transport of the neighbor keys in a further block."""

    _mlp_cls = SwiGLUMLP

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_field_gain, "adam"


class ChargeStateEmbedding(Module, reference.ChargeStateEmbedding):
    """Condition the type and pair representations on frame charge and spin."""

    _type_embedding_cls = SeZMTypeEmbedding
    _mlp_cls = SwiGLUMLP


class InvariantReadout(Module, reference.InvariantReadout):
    """Degree-local alignment and invariant contractions."""


class OrderedPairFiLM(Module, reference.OrderedPairFiLM):
    """Ordered chemical pairs with optional spin conditioning."""

    _mlp_cls = SwiGLUMLP

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        for weight in (self.adamw_spin_head, self.adamw_soc_pair_film):
            if weight is not None:
                yield weight, "adamw"
        for anchor in (self.adam_spin_scale_anchor, self.adam_spin_shift_anchor):
            if anchor is not None:
                yield anchor, "adam"


class SpinChannels(Module, reference.SpinChannels):
    """On-site and neighborhood spin invariants."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield self.adam_spin_vector_weight, "adam"
        yield self.adam_spin_quadrupole_weight, "adam"
