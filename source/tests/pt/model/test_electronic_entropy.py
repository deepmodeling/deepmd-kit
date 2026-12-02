# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt.loss.ener import (
    EnergyStdLoss,
)
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils.env import (
    DEVICE,
)


def make_model(electronic_temperature=True, numb_fparam=1):
    return get_model(
        {
            "type_map": ["W"],
            "electronic_temperature": electronic_temperature,
            "descriptor": {
                "type": "se_e2_a",
                "sel": [8],
                "rcut": 4.0,
                "rcut_smth": 3.5,
                "neuron": [8, 16],
                "axis_neuron": 4,
                "seed": 19,
            },
            "fitting_net": {
                "type": "ener",
                "neuron": [16, 16],
                "numb_fparam": numb_fparam,
                "seed": 19,
            },
        }
    ).to(DEVICE)


@pytest.fixture
def model_input():
    return {
        "coord": torch.tensor(
            [[5.0, 1.0, 1.0, 7.0, 1.0, 1.0]], dtype=torch.float64, device=DEVICE
        ),
        "atype": torch.tensor([[0, 0]], device=DEVICE),
        "box": torch.eye(3, dtype=torch.float64, device=DEVICE).reshape(1, 9) * 12,
        "fparam": torch.tensor([[700.0]], dtype=torch.float64, device=DEVICE),
    }


def test_entropy_derivative_and_internal_energy(model_input):
    model = make_model().eval()
    prediction = model(**model_input)
    temperature = model_input["fparam"]
    step = 0.01
    plus = model(**(model_input | {"fparam": temperature + step}))["energy"]
    minus = model(**(model_input | {"fparam": temperature - step}))["energy"]
    torch.testing.assert_close(
        prediction["ele_entropy"], (minus - plus) / (2 * step), atol=1e-8, rtol=1e-5
    )
    torch.testing.assert_close(
        prediction["internal_energy"],
        prediction["energy"] + temperature * prediction["ele_entropy"],
    )
    restored = type(model).deserialize(model.serialize()).to(DEVICE).eval()
    torch.testing.assert_close(restored(**model_input), prediction)


def test_relative_ts_loss_and_checkpoint(model_input):
    model = make_model().train()
    loss = EnergyStdLoss(
        0.001,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_ts=600.0,
        limit_pref_ts=600.0,
        relative_ts=0.01,
    )
    versioned = loss.serialize()
    assert versioned["@version"] == 6
    assert EnergyStdLoss.deserialize(versioned).serialize() == versioned

    label = {
        "ele_entropy": torch.full_like(model_input["fparam"], 0.001),
        "find_ele_entropy": 1.0,
    }
    prediction, value, _ = loss(model_input, model, label, 2, 0.001)
    temperature = model_input["fparam"]
    residual = temperature * (prediction["ele_entropy"] - label["ele_entropy"])
    expected = (
        600.0 / 2 * (residual / (temperature * label["ele_entropy"] + 0.01)).square()
    )
    torch.testing.assert_close(value, expected.mean())
    value.backward()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.parameters()
    )
    _, missing, _ = loss(
        model_input, model, label | {"find_ele_entropy": 0.0}, 2, 0.001
    )
    assert missing.item() == 0.0


@pytest.mark.parametrize("enabled", [False, True])
def test_frozen_inference_preserves_eval_tuple(tmp_path, model_input, enabled):
    model = make_model(electronic_temperature=enabled).eval()
    path = tmp_path / "model.pth"
    torch.jit.save(torch.jit.script(model), str(path))
    potential = DeepPot(str(path), nlist_backend="native")
    coords = model_input["coord"].cpu().numpy()
    cells = model_input["box"].cpu().numpy()
    temperature = model_input["fparam"].cpu().numpy()
    energy, _, _ = potential.eval(coords, cells, [0, 0], fparam=temperature)
    outputs = potential.eval_full(coords, cells, [0, 0], fparam=temperature)
    assert potential.has_electronic_entropy == enabled
    assert ("ele_entropy" in outputs) == enabled
    if enabled:
        np.testing.assert_allclose(
            outputs["internal_energy"],
            energy + temperature * outputs["ele_entropy"],
        )


def test_only_scalar_frame_parameter_can_be_temperature():
    with pytest.raises(ValueError, match="one frame parameter"):
        make_model(numb_fparam=2)


@pytest.mark.parametrize("feature, value", [("use_srtab", "table.txt"), ("spin", {})])
def test_electronic_temperature_rejects_unsupported_models(feature, value):
    with pytest.raises(ValueError, match=f"not supported with {feature}"):
        get_model({feature: value, "electronic_temperature": True})


def test_linear_model_rejects_electronic_temperature():
    with pytest.raises(ValueError, match="not supported in linear_ener sub-models"):
        get_model(
            {
                "type": "linear_ener",
                "models": [{"type": "standard", "electronic_temperature": True}],
            }
        )


@pytest.mark.parametrize("term", ["se", "ts"])
@pytest.mark.parametrize("loss_func, metric", [("mse", "rmse"), ("mae", "mae")])
def test_entropy_supervision_validates_inputs(term, loss_func, metric):
    loss = EnergyStdLoss(
        0.001,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        loss_func=loss_func,
        **{f"start_pref_{term}": 1.0, f"limit_pref_{term}": 1.0},
    )
    entropy = torch.zeros((2, 1), device=DEVICE)
    energy = torch.ones_like(entropy, requires_grad=True)
    label = {"ele_entropy": entropy, "find_ele_entropy": 1.0}
    mask = torch.tensor([[True], [False]], device=DEVICE)

    def predict(**kwargs):
        return {"energy": energy, "ele_entropy": entropy, "mask": mask}

    with pytest.raises(ValueError, match="electronic temperatures in fparam"):
        loss({}, predict, label, 1, 0.001)
    with pytest.raises(ValueError, match="at least one real atom per frame"):
        loss({"fparam": torch.ones_like(entropy)}, predict, label, 1, 0.001)
    _, value, metrics = loss({}, predict, label | {"find_ele_entropy": 0.0}, 1, 0.001)
    assert value.item() == 0.0
    value.backward()
    torch.testing.assert_close(energy.grad, torch.zeros_like(energy))
    assert np.isnan(metrics[f"{metric}_{term}"])
    if loss_func == "mse":
        assert np.isnan(metrics[f"l2_{term}_loss"])


@pytest.mark.parametrize("loss_func", ["mse", "mae"])
def test_entropy_loss_uses_real_atom_counts(loss_func):
    loss = EnergyStdLoss(
        0.001,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_se=1.0,
        limit_pref_se=1.0,
        start_pref_ts=1.0,
        limit_pref_ts=1.0,
        loss_func=loss_func,
    )
    temperature = torch.tensor([[2.0], [4.0]], dtype=torch.float64, device=DEVICE)
    entropy = torch.full_like(temperature, 2.0)
    mask = torch.tensor([[True, True], [True, False]], device=DEVICE)

    def predict(**kwargs):
        return {"ele_entropy": entropy, "mask": mask}

    _, value, metrics = loss(
        {"fparam": temperature},
        predict,
        {"ele_entropy": torch.zeros_like(entropy), "find_ele_entropy": 1.0},
        2,
        0.001,
    )
    inverse_counts = torch.tensor([[0.5], [1.0]], dtype=torch.float64, device=DEVICE)
    if loss_func == "mse":
        expected = (
            (temperature * entropy.square() + (temperature * entropy).square())
            * inverse_counts
        ).mean()
        metric = (entropy * inverse_counts).square().mean().sqrt()
        torch.testing.assert_close(metrics["rmse_se"], metric)
    else:
        expected = (2.0 * temperature * entropy * inverse_counts).mean()
        torch.testing.assert_close(metrics["mae_se"], (entropy * inverse_counts).mean())
    torch.testing.assert_close(value, expected)
