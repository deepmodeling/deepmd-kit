# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy, force, virial and Hessian objectives with Torch tensor labels."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.loss.ener import EnergyLoss
from deepmd.dpmodel.loss.ener import EnergyLoss as EnergyLossDP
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
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build model prediction and label dicts as torch tensors."""
    model_pred = {
        "energy": torch.tensor(rng.random((nframes,)), dtype=dtype, device=device),
        "force": torch.tensor(
            rng.random((nframes, natoms, 3)), dtype=dtype, device=device
        ),
        "virial": torch.tensor(rng.random((nframes, 9)), dtype=dtype, device=device),
        "atom_energy": torch.tensor(
            rng.random((nframes, natoms)), dtype=dtype, device=device
        ),
    }
    label = {
        "energy": torch.tensor(rng.random((nframes,)), dtype=dtype, device=device),
        "force": torch.tensor(
            rng.random((nframes, natoms, 3)), dtype=dtype, device=device
        ),
        "virial": torch.tensor(rng.random((nframes, 9)), dtype=dtype, device=device),
        "atom_ener": torch.tensor(
            rng.random((nframes, natoms)), dtype=dtype, device=device
        ),
        "atom_pref": torch.ones((nframes, natoms, 3), dtype=dtype, device=device),
        "find_energy": torch.tensor(1.0, dtype=dtype, device=device),
        "find_force": torch.tensor(1.0, dtype=dtype, device=device),
        "find_virial": torch.tensor(1.0, dtype=dtype, device=device),
        "find_atom_ener": torch.tensor(1.0, dtype=dtype, device=device),
        "find_atom_pref": torch.tensor(1.0, dtype=dtype, device=device),
    }
    return model_pred, label


class TestEnergyLoss:
    def setup_method(self) -> None:
        self.device = env.DEVICE

    @pytest.mark.parametrize(
        ("prec", "use_huber"), [("float64", False), ("float32", True)]
    )
    def test_consistency(self, prec: str, use_huber: bool) -> None:
        """Check serialization and NumPy parity with tensor-valued label flags."""
        rng = np.random.default_rng(GLOBAL_SEED)
        nframes, natoms = 2, 6
        dtype = PRECISION_DICT[prec]
        rtol, atol = get_tols(prec)
        learning_rate = 1e-3

        loss0 = EnergyLoss(
            starter_learning_rate=1e-3,
            start_pref_e=0.02,
            limit_pref_e=1.0,
            start_pref_f=1000.0,
            limit_pref_f=1.0,
            start_pref_v=1.0,
            limit_pref_v=1.0,
            start_pref_ae=1.0,
            limit_pref_ae=1.0,
            start_pref_pf=0.0 if use_huber else 1.0,
            limit_pref_pf=0.0 if use_huber else 1.0,
            use_huber=use_huber,
        )

        model_pred, label = _make_data(rng, nframes, natoms, dtype, self.device)

        # Forward
        l0, more0 = loss0(learning_rate, natoms, model_pred, label)
        assert l0.shape == ()
        assert "rmse" in more0

        # Serialize / deserialize round-trip
        loss1 = EnergyLoss.deserialize(loss0.serialize())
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
        dp_loss = EnergyLossDP.deserialize(loss0.serialize())
        model_pred_np = {k: v.detach().cpu().numpy() for k, v in model_pred.items()}
        label_np = {
            k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            for k, v in label.items()
        }
        l_dp, _more_dp = dp_loss(learning_rate, natoms, model_pred_np, label_np)

        np.testing.assert_allclose(
            l0.detach().cpu().numpy(),
            np.array(l_dp),
            rtol=rtol,
            atol=atol,
            err_msg="PyTorch vs dpmodel",
        )


def _energy_only_options(loss_func: str) -> dict:
    """Return the loss options of a pure energy term with unit prefactors."""
    return {
        "starter_learning_rate": 1e-3,
        "start_pref_e": 1.0,
        "limit_pref_e": 1.0,
        "start_pref_f": 0.0,
        "limit_pref_f": 0.0,
        "start_pref_v": 0.0,
        "limit_pref_v": 0.0,
        "start_pref_ae": 0.0,
        "limit_pref_ae": 0.0,
        "start_pref_pf": 0.0,
        "limit_pref_pf": 0.0,
        "start_pref_gf": 0.0,
        "limit_pref_gf": 0.0,
        "loss_func": loss_func,
    }


def test_weighted_energy_excludes_missing_frames_and_padding() -> None:
    """Only observed atomic contributions enter the signed sum and its gradient."""
    loss = EnergyLoss(**_energy_only_options("mse"), enable_atom_ener_coeff=True)
    atomic = torch.tensor(
        [[1.0, 5.0, 9.0], [2.0, 3.0, 4.0]], device=env.DEVICE, requires_grad=True
    )
    model = {
        "atom_energy": atomic,
        "mask": atomic.new_tensor([[1, 1, 0], [1, 1, 1]]),
    }
    labels = {
        "energy": atomic.new_tensor([1.0, 2.0]),
        "find_energy": atomic.new_tensor([1, 0]),
        "atom_ener_coeff": atomic.new_tensor(
            [[-2.0, 1.0, torch.nan], [torch.nan, torch.inf, 1.0]]
        ),
    }
    actual, metrics = loss(1e-3, 3, model, labels)
    residual = -2 * atomic[0, 0] + atomic[0, 1] - labels["energy"][0]
    expected = residual.square() / 2
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["rmse_e"], residual.abs() / 2)
    torch.testing.assert_close(
        torch.autograd.grad(actual, atomic), torch.autograd.grad(expected, atomic)
    )


@pytest.mark.parametrize(
    "terms",
    [
        {"limit_pref_pf": 1.0, "relative_f": 0.2},
        {"start_pref_gf": 1.0, "numb_generalized_coord": 2},
    ],
)
def test_indirect_force_objectives(terms: dict[str, float]) -> None:
    """Only the frame carrying both force and its auxiliary label contributes."""
    rng = np.random.default_rng(GLOBAL_SEED)
    predictions, labels = _make_data(rng, 3, 4, torch.float64, env.DEVICE)
    force = predictions["force"].requires_grad_()
    labels["find_force"] = force.new_tensor([1.0, 1.0, 0.0])
    labels["force"][[0, 2]] = torch.nan
    auxiliary = force.new_tensor([0.0, 1.0, 1.0])
    residual = labels["force"][1] - force[1]
    if "limit_pref_pf" in terms:
        labels["find_atom_pref"] = auxiliary
        labels["atom_pref"][1] = 2.0
        norms = torch.linalg.vector_norm(labels["force"][1], dim=1, keepdim=True)
        error = 2.0 * (residual / (norms + terms["relative_f"])).square().mean()
        metric = "rmse_pf"
    else:
        labels["find_drdq"] = auxiliary
        labels["drdq"] = force.new_tensor(rng.normal(size=(3, 12, 2)))
        error = (residual.flatten() @ labels["drdq"][1]).square().mean()
        metric = "rmse_gf"

    options = _energy_only_options("mse")
    options.update(start_pref_e=0.0, limit_pref_e=0.0, **terms)
    loss = EnergyLoss(**options)
    assert loss.required_outputs == {"force"}
    actual, metrics = loss(5e-4, 4, {"force": force}, labels)
    expected = 0.5 * error
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics[metric], error.sqrt())
    torch.testing.assert_close(
        torch.autograd.grad(actual, force), torch.autograd.grad(expected, force)
    )


def test_projected_hessian_matches_full_mse() -> None:
    """Orthogonal sign probes recover the full per-frame MSE and its gradient."""
    from scipy.linalg import (
        hadamard,
    )

    options = _energy_only_options("mae")
    loss = EnergyLoss(
        **options,
        f_use_norm=True,
        start_pref_h=4.0,
        limit_pref_h=0.0,
        hvp={"num_probes": 8},
    )
    assert {r.key for r in loss.label_requirement} == {"energy", "hvp_probe", "hvp"}
    assert loss.training_metric_names == ("rmse", "mae_e", "rmse_hvp")
    loss = EnergyLoss.deserialize(loss.serialize())
    h = torch.arange(72, dtype=torch.float64).reshape(2, 6, 6).requires_grad_()
    mask = torch.tensor([[False, True], [True, True]])
    signs = h.new_tensor(hadamard(8)[:6])
    probes = signs * mask.repeat_interleave(3, dim=1)[..., None]
    products = (h @ probes).reshape(2, 2, 3, 8)
    expected = (h[0, 3:, 3:].square().mean() + h[1].square().mean()) / 2
    expected_grad = torch.autograd.grad(2 * expected, h)[0]
    for flat in (False, True):
        pred = {"energy": h.new_zeros(2), "hvp": products}
        if flat:
            pred.update(hvp=products[mask], n_node=mask.sum(1))
        else:
            pred["mask"] = mask
        labels = {
            "energy": pred["energy"],
            "find_energy": 1.0,
            "hvp": torch.zeros_like(pred["hvp"]),
        }
        value, metrics = loss(5e-4, 3 if flat else 2, pred, labels)
        torch.testing.assert_close(metrics["rmse_hvp"], expected.sqrt())
        torch.testing.assert_close(value, 2 * expected)
        actual_grad = torch.autograd.grad(value, h, retain_graph=True)[0]
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("masked", [False, True])
def test_huber_intensive_reduces_to_squared_term(masked: bool) -> None:
    """A Huber energy term equals half the squared term in its quadratic branch."""
    rng = np.random.default_rng(GLOBAL_SEED)
    nframes, natoms = 6, 8
    dtype = PRECISION_DICT["float64"]
    device = env.DEVICE
    pred, label = _make_data(rng, nframes, natoms, dtype, device)
    pred["energy"] = label["energy"] + 1e-3 * torch.tensor(
        rng.standard_normal(nframes), dtype=dtype, device=device
    )
    if masked:
        pred["mask"] = torch.ones((nframes, natoms), dtype=dtype, device=device)
        pred["mask"][1, natoms // 2 :] = 0.0
    options = {**_energy_only_options("mse"), "intensive_ener_virial": True}
    squared, _ = EnergyLoss(**options)(1e-3, natoms, pred, label)
    huber, _ = EnergyLoss(**options, use_huber=True, huber_delta=1e3)(
        1e-3, natoms, pred, label
    )
    np.testing.assert_allclose(
        huber.detach().cpu().numpy(),
        0.5 * squared.detach().cpu().numpy(),
        rtol=1e-10,
        atol=0.0,
    )


@pytest.mark.parametrize("intensive", [False, True])
@pytest.mark.parametrize("loss_func", ["mse", "mae"])
def test_masked_statistics_match_unmasked_path(intensive: bool, loss_func: str) -> None:
    """A uniform mask and its absence report the same loss and energy statistics."""
    import re

    rng = np.random.default_rng(GLOBAL_SEED)
    nframes, natoms = 5, 7
    dtype = PRECISION_DICT["float64"]
    device = env.DEVICE
    pred, label = _make_data(rng, nframes, natoms, dtype, device)
    masked = dict(pred)
    masked["mask"] = torch.ones((nframes, natoms), dtype=dtype, device=device)
    options = _energy_only_options(loss_func)
    options["intensive_ener_virial"] = intensive
    loss = EnergyLoss(**options)
    offset = 1e-3 * torch.tensor(
        rng.standard_normal(nframes), dtype=dtype, device=device
    )
    pred["energy"] = label["energy"] + offset
    masked["energy"] = label["energy"] + offset
    _, plain_metrics = loss(1e-3, natoms, pred, label)
    _, masked_metrics = loss(1e-3, natoms, masked, label)
    reference = plain_metrics if plain_metrics else masked_metrics
    for name in reference:
        if not re.fullmatch(r"(rmse|mae)_e(_all)?", name):
            continue
        np.testing.assert_allclose(
            masked_metrics[name].detach().cpu().numpy(),
            plain_metrics[name].detach().cpu().numpy(),
            rtol=1e-12,
            atol=0.0,
            err_msg=name,
        )
