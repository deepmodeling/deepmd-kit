# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the PyTorch DOSLoss wrapper."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.loss.dos import DOSLoss
from deepmd.dpmodel.loss.dos import DOSLoss as DOSLossDP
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
    natoms: int,
    numb_dos: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build model prediction and label dicts as torch tensors."""
    model_pred = {
        "dos": torch.tensor(
            rng.random((nframes, numb_dos)), dtype=dtype, device=device
        ),
        "atom_dos": torch.tensor(
            rng.random((nframes, natoms, numb_dos)), dtype=dtype, device=device
        ),
    }
    label = {
        "dos": torch.tensor(
            rng.random((nframes, numb_dos)), dtype=dtype, device=device
        ),
        "atom_dos": torch.tensor(
            rng.random((nframes, natoms, numb_dos)), dtype=dtype, device=device
        ),
        "find_dos": torch.tensor(1.0, dtype=dtype, device=device),
        "find_atom_dos": torch.tensor(1.0, dtype=dtype, device=device),
    }
    return model_pred, label


class TestDOSLoss:
    def setup_method(self) -> None:
        self.device = env.DEVICE

    @pytest.mark.parametrize("prec", ["float64", "float32"])  # precision
    def test_cdf_terms(self, prec) -> None:
        """Test with CDF loss terms enabled."""
        rng = np.random.default_rng(GLOBAL_SEED + 1)
        nframes, natoms, numb_dos = 2, 6, 4
        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        learning_rate = 1e-3

        loss0 = DOSLoss(
            starter_learning_rate=1e-3,
            numb_dos=numb_dos,
            start_pref_dos=0.0,
            limit_pref_dos=0.0,
            start_pref_cdf=1.0,
            limit_pref_cdf=0.5,
            start_pref_ados=0.0,
            limit_pref_ados=0.0,
            start_pref_acdf=1.0,
            limit_pref_acdf=0.5,
        )

        model_pred, label = _make_data(
            rng, nframes, natoms, numb_dos, dtype, self.device
        )

        l0, _more0 = loss0(learning_rate, natoms, model_pred, label)
        assert l0.shape == ()

        # Compare with dpmodel
        dp_loss = DOSLossDP.deserialize(loss0.serialize())
        model_pred_np = {k: v.detach().cpu().numpy() for k, v in model_pred.items()}
        label_np = {
            k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            for k, v in label.items()
        }
        l_dp, _ = dp_loss(learning_rate, natoms, model_pred_np, label_np)

        np.testing.assert_allclose(
            l0.detach().cpu().numpy(),
            np.array(l_dp),
            rtol=rtol,
            atol=atol,
            err_msg="PyTorch vs dpmodel (cdf terms)",
        )
