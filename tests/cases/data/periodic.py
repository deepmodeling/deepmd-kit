# SPDX-License-Identifier: LGPL-3.0-or-later
"""Seeded triclinic geometries for graph and periodic response tests."""

import numpy as np
import torch

from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def periodic_geometry(
    types: list[int], device: torch.device, seed: int = GLOBAL_SEED
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample fractional positions inside a symmetric triclinic cell."""
    generator = torch.Generator(device=device).manual_seed(seed)
    cell = torch.rand((3, 3), dtype=torch.float64, device=device, generator=generator)
    cell = cell + cell.T + 5.0 * torch.eye(3, device=device)
    fractional = torch.rand(
        (len(types), 3), dtype=torch.float64, device=device, generator=generator
    )
    atype = torch.tensor([types], dtype=torch.int64, device=device)
    return (fractional @ cell)[None], atype, cell[None]


def _periodic_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A compact cluster (all atoms within rcut of each other) in a large triclinic cell."""
    box = np.array([[9.0, 0.4, 0.0], [0.0, 8.5, 0.3], [0.0, 0.0, 9.5]])
    rng = np.random.default_rng(7)
    coord = 3.0 + rng.uniform(0.0, 1.4, (6, 3))
    atype = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    return coord[None], atype[None], box[None]
