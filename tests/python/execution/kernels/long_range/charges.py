# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge systems and radial kernels for pair and multipole operators."""

from __future__ import (
    annotations,
)

import numpy as np
import torch

from deepmd.dpmodel.long_range import (
    LESKernel,
    SOGKernel,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

_CUDA = is_nvidia(backend_device_type())

KERNELS = {
    "les": lambda precision="default": LESKernel(alpha=0.8, precision=precision),
    "sog": lambda precision="float32": SOGKernel(
        amplitude=[0.7, -0.2, 0.1], width=[0.8, 1.7, 3.2], precision=precision
    ),
}


def _system(
    n_node: list[int],
    channels: int,
    padding: int,
    seed: int,
    offset: float,
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, ...]:
    """Random frames with an optional coordinate offset and trailing padding nodes.

    Every seventh node carries no charge, and every frame a total charge.
    """
    rng = np.random.default_rng(seed)
    total = sum(n_node) + padding
    coord = offset + rng.uniform(0.0, 4.0 * max(n_node) ** (1 / 3), (total, 3))
    charge = rng.normal(0.0, 0.5, (total, channels))
    node_mask = torch.ones(total, dtype=torch.bool, device=device)
    node_mask[::7] = False
    return (
        torch.tensor(coord, dtype=torch.float64, device=device),
        torch.tensor(charge, dtype=torch.float32, device=device),
        node_mask,
        torch.tensor(n_node, dtype=torch.int64, device=device),
        torch.tensor(
            rng.integers(-2, 3, len(n_node)), dtype=torch.float64, device=device
        ),
    )


def _cells(frame_count: int, length: float, seed: int = 3) -> torch.Tensor:
    """Triclinic cells of about ``length`` per side, row-major, one row per frame."""
    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(frame_count):
        cell = np.diag(length * rng.uniform(0.8, 1.2, 3))
        cell[1, 0], cell[2, 0], cell[2, 1] = length * rng.uniform(-0.2, 0.2, 3)
        cells.append(cell.reshape(9))
    return torch.tensor(np.asarray(cells), dtype=torch.float64)
