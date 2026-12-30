# SPDX-License-Identifier: LGPL-3.0-or-later
"""Trainable channel, focus and degree projections for DPA4."""

from collections.abc import (
    Iterator,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    so3,
)
from deepmd.execution.bindings.module import (
    Module,
)


class _Linear(Module):
    """Biases are optimized without weight decay."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.bias is not None:
            yield self.bias, "adam"


class _ExpertLinear(_Linear):
    """Bias tables follow the same optimizer rule as the shared bias."""

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        yield from super().parameter_roles()
        if self.element_bias is not None:
            yield self.element_bias, "adam"
        if self.expert_bias is not None:
            yield self.expert_bias, "adam"


class ChannelLinear(_Linear, so3.ChannelLinear):
    """Channel projection shared across angular components."""


class FocusLinear(_Linear, so3.FocusLinear):
    """Independent channel projections per focus."""


class SO3Linear(_Linear, so3.SO3Linear):
    """Degree-wise projection with shared weights across orders."""


class ExpertChannelLinear(_ExpertLinear, so3.ExpertChannelLinear):
    PLAIN = ChannelLinear


class ExpertFocusLinear(_ExpertLinear, so3.ExpertFocusLinear):
    PLAIN = FocusLinear


class ExpertSO3Linear(_ExpertLinear, so3.ExpertSO3Linear):
    PLAIN = SO3Linear


ChannelLinear.expert_cls = ExpertChannelLinear
FocusLinear.expert_cls = ExpertFocusLinear
SO3Linear.expert_cls = ExpertSO3Linear
