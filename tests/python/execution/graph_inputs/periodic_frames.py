# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic DPA4 frames and tolerances for compact evaluations."""

from __future__ import (
    annotations,
)

import pytest
import torch

from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    default_device,
)

_CUDA = pytest.mark.skipif(
    not is_nvidia(default_device()) or not torch.cuda.is_available(),
    reason="the compact canonical lower serves CUDA devices",
)

#: Box side in Å of the periodic frames, about three cutoffs.
_SIDE = 7.0


def _frame(owned: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and types of a periodic frame of ``owned`` atoms."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    points = _SIDE * torch.rand(owned, 3, dtype=torch.float64, generator=generator)
    return points.to(default_device()), (torch.arange(owned) % 3).to(default_device())


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare at the precision of a float32 model, relative to the largest entry."""
    scale = max(expected.abs().max().item(), 1.0)
    torch.testing.assert_close(
        actual.double(), expected.double(), atol=2e-5 * scale, rtol=2e-5
    )
