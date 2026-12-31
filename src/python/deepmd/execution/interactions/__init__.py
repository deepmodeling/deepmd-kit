# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind the differentiable implementations of long-range interactions."""

from deepmd.dpmodel import long_range as dp
from deepmd.execution.layers.radial import (
    LESKernel,
    SOGKernel,
)

from .latent_charge import (
    BaseLongRange,
    LatentChargeLongRange,
)

BaseLongRange._implementations = {dp.LatentChargeLongRange: LatentChargeLongRange}

__all__ = [
    "BaseLongRange",
    "LESKernel",
    "LatentChargeLongRange",
    "SOGKernel",
]
