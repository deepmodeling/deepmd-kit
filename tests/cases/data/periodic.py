# SPDX-License-Identifier: LGPL-3.0-or-later
"""Seeded periodic inputs for comparing graph and neighbor-list evaluations."""

import torch

from ..seed import (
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
