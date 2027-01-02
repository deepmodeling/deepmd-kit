# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.tensors.device import (
    default_device,
)


def test_density_excludes_empty_grids_and_padding() -> None:
    """A real zero density counts. A missing point or frame contributes no gradient."""
    from deepmd.train.loss.properties.grid_density import (
        GridDensityLoss,
    )

    pred = torch.tensor(
        [[torch.nan] * 2, [3.0, torch.nan], [1.0, 0.0], [torch.nan] * 2],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    loss = GridDensityLoss(start_pref_d=3.0, limit_pref_d=1.0)
    mask = pred.new_tensor([[0, 0], [1, 0], [1, 1], [1, 1]])
    labels = {
        "density": torch.zeros_like(pred),
        "frame_mask": pred.new_tensor([1, 1, 1, 0]),
    }
    value, metrics = loss(0.5, 19, {"density": pred, "mask": mask}, labels)
    assert value.item() == 9.5
    assert metrics["rmse_d"].item() == pytest.approx(np.sqrt(4.75))
    assert metrics["mae_d"].item() == 1.75
    value.backward()
    torch.testing.assert_close(
        pred.grad, pred.new_tensor([[0.0, 0.0], [6.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    )
