# SPDX-License-Identifier: LGPL-3.0-or-later
"""Per-atom normalization, output statistics and physical diagnostics."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.options import (
    DEFAULT_TASK_KEY,
)
from deepmd.train.loss import (
    PopulationLoss,
    PropertyLoss,
)
from deepmd.train.objective import (
    TrainingObjective,
)
from deepmd.train.tasks import (
    TrainingTask,
)

from ....cases.training.config import (
    normalize_model,
    se_a_water_model,
)


def test_intensive_property_requires_contributing_sites() -> None:
    """Only the oxygen-containing frame defines the average and its gradient."""
    config = se_a_water_model()
    config["atom_exclude_types"] = [1]
    config["fitting_net"].update(
        type="property", property_name="gap", task_dim=1, intensive=True
    )
    model = build(normalize_model(config)).to(DEVICE)
    objective = PropertyLoss.from_config(
        model, 1.0, loss_func="rmse", metric=["mae", "rmse", "mape"]
    )
    task = TrainingTask(DEFAULT_TASK_KEY, model, objective)
    module = TrainingObjective({task.key: task})
    types = torch.tensor([[0, 1], [1, 1]], device=DEVICE)
    coord = torch.zeros((2, 2, 3), device=DEVICE, dtype=torch.float64)
    coord[:, 1, 0] = 1
    prediction = model(coord, types)["gap"]
    target = prediction.detach().clone()
    target[0] += 2
    target[1] = -0.001
    objective.validate_batch(
        {"gap": target.cpu().numpy(), "atype": types.cpu().numpy()}
    )
    labels = {"gap": target, "find_gap": True}
    for training in (True, False):
        value, metrics, report, sites = module.train(training)(
            coord, types, label=labels, cur_lr=1.0, collect_metrics="totals"
        )
        assert value.item() == pytest.approx(2)
        assert metrics["mae"].item() == pytest.approx(2)
        assert metrics["mape"].isfinite()
        assert all(total.weight == 1 for total in report.totals.values())
        if training:
            assert sites["gap"].tolist() == [True, False]
            parameters = [p for p in model.parameters() if p.requires_grad]
            reference = torch.autograd.grad(
                -prediction[0].sum(), parameters, allow_unused=True
            )
            actual = torch.autograd.grad(value, parameters, allow_unused=True)
            torch.testing.assert_close(actual, reference)
    labels["find_gap"] = types[:, 0] == 1
    value, _, report, sites = module.train()(
        coord, types, label=labels, cur_lr=1.0, collect_metrics="totals"
    )
    assert not value.requires_grad and not sites["gap"].any()
    assert all(total.weight == 0 for total in report.totals.values())


def test_property_scale() -> None:
    """Property names cannot supply an implicit objective scale."""

    def tensor(values: list) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float64, device=DEVICE)

    pred = tensor([[8, 12], [2, 2], [np.nan, np.nan]]).requires_grad_()
    model = {
        "_out_std": pred,
        "mask": tensor([[1, 1], [1, 0], [0, 0]]),
    }
    labels = {
        "_out_std": tensor([[6, 4], [3, 6], [np.nan, np.nan]]),
    }
    # Per-atom residuals are (1, 4) and (-1, -4). Component scales
    # affect only the objective and its gradient.
    for scale, expected, grad in (
        (None, 34.0, [[1, 4], [-2, -8], [0, 0]]),
        ([2.0, 4.0], 2.5, [[0.25, 0.25], [-0.5, -0.5], [0, 0]]),
    ):
        loss = PropertyLoss(2, "_out_std", loss_func="mse", out_std=scale)
        value, metrics = loss(1.0, 2, model, labels)
        (gradient,) = torch.autograd.grad(value, pred)
        assert value.item() == expected
        assert metrics["mae"].item() == 2.5
        torch.testing.assert_close(gradient, tensor(grad))
    for invalid in ([0, 2], [1], [1, 2, 3], [[1], [2]], [1, np.inf], [1, np.nan]):
        with pytest.raises(ValueError, match="out_std"):
            PropertyLoss(2, "volume", out_std=invalid)
    with pytest.raises(ValueError, match="rmse_f"):
        PropertyLoss(2, "volume", metric=["rmse_f"])
    with pytest.raises(ValueError, match="rmse_f"):
        PopulationLoss(metric=["rmse_f"])


def test_extensive_property_at_exact_fit() -> None:
    """Per-atom normalization preserves a zero mixed-precision residual."""
    pred = torch.ones((1, 1), dtype=torch.float32, device=DEVICE, requires_grad=True)
    target = pred.detach().double()
    loss = PropertyLoss(1, "gap", loss_func="mae")
    value, metrics = loss(1.0, 3, {"gap": pred}, {"gap": target})
    (gradient,) = torch.autograd.grad(value, pred)
    assert value.item() == metrics["mae"].item() == gradient.item() == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_property_mape_denominator(dtype: type[np.floating]) -> None:
    """The offset applies to observed targets after per-atom normalization."""
    adjacent = np.nextafter(dtype(-0.001), dtype(0))
    batch = {
        "gap": np.array([[-0.002], [-0.001], [adjacent]], dtype=dtype),
        "atype": np.array([[0, 1], [0, -1], [1, -1]]),
        "frame_mask": np.array([True, True, True]),
    }
    extensive = PropertyLoss(1, "gap", loss_func="mape")
    intensive = PropertyLoss(1, "gap", intensive=True, metric=["mape"])
    for loss, index in ((extensive, 0), (intensive, 1)):
        with pytest.raises(ValueError, match=f"MAPE.*gap.*frame {index}"):
            loss.validate_batch(batch)
        batch["frame_mask"][index] = False
    extensive.validate_batch(batch)
    intensive.validate_batch(batch)

    # A wider prediction must not change the denominator of the adjacent label.
    label = torch.as_tensor(batch["gap"], device=DEVICE)
    mask = torch.as_tensor(batch["atype"] >= 0, device=DEVICE)
    value, _ = extensive(
        1.0,
        2,
        {"gap": torch.zeros_like(label, dtype=torch.float64), "mask": mask},
        {
            "gap": label,
            "frame_mask": torch.as_tensor(batch["frame_mask"], device=DEVICE),
        },
    )
    assert value.item() == pytest.approx(abs(adjacent / (adjacent + dtype(0.001))))


def test_property_mape_half_precision() -> None:
    """The nearest half-precision label has a nonzero denominator in float32."""
    loss = PropertyLoss(1, "gap", loss_func="mape", intensive=True)
    label = np.array([[-0.001]], dtype=np.float16)
    loss.validate_batch({"gap": label})
    prediction = torch.zeros((1, 1), device=DEVICE, requires_grad=True)
    value, _ = loss(
        1.0, 1, {"gap": prediction}, {"gap": torch.as_tensor(label, device=DEVICE)}
    )
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize(
    ("mode", "objective"),
    [
        ("smooth_mae", 1.625),
        ("mae", 2.5),
        ("mse", 4.25),
        ("rmse", np.sqrt(4.25 / 2)),
        ("mape", (1 / 1.001 + 2 / 2.001) / 2),
    ],
)
def test_intensive_property_reports_unscaled_errors(
    mode: str, objective: float
) -> None:
    """Only the objective uses the model scale. MAPE uses unscaled labels."""
    loss = PropertyLoss(
        2,
        "gap",
        loss_func=mode,
        metric=["mse", "mae", "rmse", "smooth_mae", "mape"],
        intensive=True,
        out_std=[2, 1],
    )
    prediction = torch.tensor(
        [[2.0, 4.0]], dtype=torch.float64, device=DEVICE, requires_grad=True
    )
    label = {"gap": prediction.new_tensor([[1.0, 2.0]])}

    def evaluate(value: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model = {"gap": value, "mask": value.new_tensor([[1, 1, 0]])}
        return loss(1.0, 3, model, label)

    value, metrics = evaluate(prediction)
    assert value.item() == pytest.approx(objective)
    assert {k: v.item() for k, v in metrics.items()} == pytest.approx(
        {
            "mae": 1.5,
            "mse": 2.5,
            "rmse": np.sqrt(2.5),
            "smooth_mae": 1.0,
            "mape": (1 / 1.001 + 2 / 2.001) / 2,
        }
    )
    assert torch.autograd.gradcheck(lambda x: evaluate(x)[0], (prediction,))


def test_population_totals_exclude_unobserved_frames() -> None:
    """The spin sum and mean atom count exclude frames with no included sites."""
    nan = torch.nan
    population = torch.tensor(
        [[nan, nan], [1.0, 0.0], [0.0, 0.0]], device=DEVICE, requires_grad=True
    )
    model = {
        "population": population,
        "n_node": torch.tensor([1, 2], device=DEVICE),
        "mask": population.new_tensor([0, 1, 1]),
    }
    loss = PopulationLoss(loss_func="mae", metric=["mae", "rmse"])
    value, metrics = loss(
        1.0, 3, model, {"atom_population": torch.zeros_like(population)}
    )
    # The two local terms each contribute 1 / 2. Spin and alpha totals contribute 1 each.
    assert value.item() == 3
    assert metrics["spin_total"].item() == 1
    assert metrics["mae"].item() == 0.25
    assert metrics["rmse"].item() == 0.5
    value.backward()
    torch.testing.assert_close(
        population.grad, population.new_tensor([[0.0, 0.0], [3.0, -1.5], [2.0, -1.0]])
    )


@pytest.mark.parametrize(
    ("prediction_dtype", "label_dtype"),
    [(torch.float16, torch.float16), (torch.float32, torch.float64)],
    ids=["half", "mixed"],
)
def test_population_totals_at_exact_fit(
    prediction_dtype: torch.dtype, label_dtype: torch.dtype
) -> None:
    """Identical populations yield zero frame residuals and gradients."""
    # The total exceeds the FP16 range and its last term is below one FP32 ULP.
    pred = torch.full((4096, 2), 20.0, dtype=prediction_dtype, device=DEVICE)
    pred[-1, 0] = 2.0**-10
    target = pred.to(label_dtype, copy=True)
    pred.requires_grad_()
    value, _ = PopulationLoss()(
        1.0, len(pred), {"population": pred}, {"atom_population": target}
    )
    value.backward()
    assert value.item() == 0.0
    assert torch.count_nonzero(pred.grad).item() == 0
