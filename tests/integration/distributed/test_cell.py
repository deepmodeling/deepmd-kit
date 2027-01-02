# SPDX-License-Identifier: LGPL-3.0-or-later
"""Cell validation across CUDA devices."""

import pytest
import torch

from deepmd.atomistic.cell import (
    validate_cells,
)


@pytest.mark.cuda_ci
def test_cell_on_another_device() -> None:
    """Lattice normalization runs on the input GPU and restores the caller."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    current = torch.cuda.current_device()
    device = torch.device("cuda", 1 if current == 0 else 0)
    cell = torch.eye(3, dtype=torch.float64, device=device)
    validate_cells(cell, reciprocal=True)
    assert torch.cuda.current_device() == current
    with pytest.raises(ValueError, match="periodic cell"):
        validate_cells(cell * 0)
    assert torch.cuda.current_device() == current
