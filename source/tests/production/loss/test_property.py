# SPDX-License-Identifier: LGPL-3.0-or-later
"""Property loss values and gradients for PyTorch tensors."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.loss.property import (
    PropertyLoss,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.env import (
    PRECISION_DICT,
)

from ...common.test_mixins import (
    get_tols,
)
from ...seed import (
    GLOBAL_SEED,
)


def _make_data(
    rng: np.random.Generator,
    nframes: int,
    task_dim: int,
    var_name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build model prediction and label dicts as torch tensors."""
    model_pred = {
        var_name: torch.tensor(
            rng.random((nframes, task_dim)), dtype=dtype, device=device
        ),
    }
    label = {
        var_name: torch.tensor(
            rng.random((nframes, task_dim)), dtype=dtype, device=device
        ),
    }
    return model_pred, label


class TestPropertyLoss:
    def setup_method(self) -> None:
        self.device = env.DEVICE

    @pytest.mark.parametrize(
        ("prec", "loss_func"), [("float64", "mse"), ("float32", "smooth_mae")]
    )
    def test_consistency(self, prec: str, loss_func: str) -> None:
        """Extreme output scales survive serialization in both precisions."""
        rng = np.random.default_rng(GLOBAL_SEED)
        nframes = 2
        task_dim = 5
        var_name = "foo"
        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        learning_rate = 1e-3
        natoms = 6

        loss0 = PropertyLoss(
            task_dim=task_dim,
            var_name=var_name,
            loss_func=loss_func,
            metric=["mae"],
            beta=1.0,
            out_bias=[0.1, 0.5, 1.2, -0.1, -10.0],
            out_std=[8.0, 10.0, 0.001, -0.2, -10.0],
            intensive=False,
        )

        model_pred, label = _make_data(
            rng, nframes, task_dim, var_name, dtype, self.device
        )

        # Forward
        l0, more0 = loss0(learning_rate, natoms, model_pred, label)
        assert l0.shape == ()

        # Serialize / deserialize round-trip
        loss1 = PropertyLoss.deserialize(loss0.serialize())
        l1, more1 = loss1(learning_rate, natoms, model_pred, label)

        np.testing.assert_allclose(
            l0.detach().cpu().numpy(),
            l1.detach().cpu().numpy(),
            rtol=rtol,
            atol=atol,
        )
        for key in more0:
            np.testing.assert_allclose(
                more0[key].detach().cpu().numpy(),
                more1[key].detach().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"key={key}",
            )

        # Compare with dpmodel (numpy)
        dp_loss = PropertyLoss.deserialize(loss0.serialize())
        model_pred_np = {k: v.detach().cpu().numpy() for k, v in model_pred.items()}
        label_np = {k: v.detach().cpu().numpy() for k, v in label.items()}
        l_dp, _more_dp = dp_loss(learning_rate, natoms, model_pred_np, label_np)

        # Use relative tolerance: extreme out_std values (e.g. 0.001) can produce
        # large loss values where torch/numpy accumulation order differs at machine epsilon.
        np.testing.assert_allclose(
            l0.detach().cpu().numpy(),
            np.array(l_dp),
            rtol=max(rtol, 1e-14 if prec == "float64" else 1e-5),
            atol=atol,
            err_msg="PyTorch vs dpmodel",
        )

    def test_constant_property_scale(self) -> None:
        """A constant column retains unit weight unless explicitly rescaled."""

        def tensor(values: list) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float64, device=self.device)

        pred = tensor([[8, 12], [2, 2], [np.nan, np.nan]]).requires_grad_()
        model = {
            "volume": pred,
            "mask": tensor([[1, 1], [1, 0], [0, 0]]),
            "_out_bias": tensor([3, 4]),
            "_out_std": tensor([0, 2]),
        }
        labels = {
            "volume": tensor([[6, 4], [3, 6], [np.nan, np.nan]]),
            "frame_mask": tensor([1, 1, 0]).bool(),
        }
        # Per-atom residuals are (1, 4) and (-1, -4). Doubling both
        # normalization scales divides the MSE and its gradient by four.
        for scale, factor in ((None, 1.0), ([2.0, 4.0], 0.25)):
            loss = PropertyLoss(2, "volume", loss_func="mse", out_std=scale)
            value, metrics = loss(1.0, 2, model, labels)
            (gradient,) = torch.autograd.grad(value, pred)
            assert value.item() == 10.0 * factor
            assert metrics["mae"].item() == 2.5
            torch.testing.assert_close(
                gradient, factor * tensor([[1, 1], [-2, -2], [0, 0]])
            )
        with pytest.raises(ValueError, match="out_std"):
            PropertyLoss(2, "volume", out_std=[0.0, 2.0])

    @pytest.mark.parametrize(
        ("prec", "loss_func", "intensive"),
        [("float64", "mse", True), ("float32", "mae", False)],
    )
    def test_identity_normalization(
        self, prec: str, loss_func: str, intensive: bool
    ) -> None:
        """An omitted bias and scale leave the raw property unchanged."""
        rng = np.random.default_rng(GLOBAL_SEED + 1)
        nframes = 2
        task_dim = 3
        var_name = "band_gap"
        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        learning_rate = 1e-3
        natoms = 6

        loss0 = PropertyLoss(
            task_dim=task_dim,
            var_name=var_name,
            loss_func=loss_func,
            metric=["mae", "rmse"],
            beta=1.0,
            out_bias=None,
            out_std=None,
            intensive=intensive,
        )

        model_pred, label = _make_data(
            rng, nframes, task_dim, var_name, dtype, self.device
        )

        l0, more0 = loss0(learning_rate, natoms, model_pred, label)
        assert l0.shape == ()
        assert "mae" in more0
        assert "rmse" in more0

        # Compare with dpmodel
        dp_loss = PropertyLoss.deserialize(loss0.serialize())
        model_pred_np = {k: v.detach().cpu().numpy() for k, v in model_pred.items()}
        label_np = {k: v.detach().cpu().numpy() for k, v in label.items()}
        l_dp, _ = dp_loss(learning_rate, natoms, model_pred_np, label_np)

        np.testing.assert_allclose(
            l0.detach().cpu().numpy(),
            np.array(l_dp),
            rtol=rtol,
            atol=atol,
            err_msg="PyTorch vs dpmodel",
        )
