# SPDX-License-Identifier: LGPL-3.0-or-later
import math

import torch

from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.kernels.dpa4c.profile import (
    descriptor_profile,
)


def _restrict_scalar_rank(descriptor: DescrptDPA4C, rank: int) -> None:
    """Confine the scalar-only radial channels to a span of ``rank`` functions.

    The radial map is the bias-free output layer applied to a shared hidden
    state, so replacing the output columns from ``C1`` on by combinations of
    ``rank`` of them confines those channels to the span of ``rank`` functions
    at every distance.
    """
    first = descriptor_profile(descriptor.channels, descriptor.lmax).degree_channels[1]
    weight = descriptor.radial_embedding.layers[-1].w
    generator = torch.Generator(device=weight.device).manual_seed(31)
    mixing = torch.randn(
        rank,
        descriptor.channels - first,
        generator=generator,
        device=weight.device,
        dtype=weight.dtype,
    ) / math.sqrt(rank)
    with torch.no_grad():
        weight[:, first:] = weight[:, first : first + rank] @ mixing
