# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge modules, cells and fixed charges."""

import numpy as np

from deepmd.dpmodel.long_range import (
    LatentChargeLongRange,
    LESKernel,
)
from deepmd.dpmodel.long_range.charge_net import (
    LatentChargeFitting,
)

CHARGES = {
    "les": np.array([[1.0], [-0.5]]),
    "sog": np.array([[1.0, -0.25, 0.75], [-0.5, 0.5, 0.25]]),
}


def _long_range(*, numb_fparam: int = 0, **options: object) -> LatentChargeLongRange:
    charge_net = LatentChargeFitting(
        "latent_charge", 2, 4, 2, neuron=[4], numb_fparam=numb_fparam, seed=1
    )
    return LatentChargeLongRange(charge_net, LESKernel(alpha=0.3), **options)


def _cells() -> np.ndarray:
    """Two cells of different sizes, the second the larger one."""
    return np.array(
        [
            [[8.0, 0.6, 0.0], [0.0, 7.5, 0.4], [0.0, 0.0, 9.0]],
            [[12.0, 0.5, 0.0], [0.2, 11.0, 0.3], [0.1, 0.4, 10.5]],
        ]
    )
