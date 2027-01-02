# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy, force and virial objectives for unequal and partially labeled frames."""

import numpy as np
import pytest
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    FORCE,
    ModelOutputs,
)
from deepmd.config.task_names import (
    DEFAULT_TASK_KEY,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.supervision.definition import (
    LossInputs,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
)
from deepmd.train.session.objective import (
    TrainingObjective,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.training.config import (
    normalize_model,
)


def test_force_projection_with_excluded_energy_site() -> None:
    """A neighbor excluded from atomic energy still moves under a displacement."""
    config = se_a_water_model()
    config["atom_exclude_types"] = [1]
    for component in ("descriptor", "fitting_net"):
        config[component]["precision"] = "float64"
    model = build(normalize_model(config)).to(default_device())
    types = torch.tensor([[0, 1]], device=default_device())
    coord = torch.zeros((1, 2, 3), dtype=torch.float64, device=default_device())
    coord[0, 1, 0] = 1
    evaluate = execution.bind(
        model,
        execution.Request(("force",), parameter_gradients=("force",)),
        execution.Target(default_device()),
    )
    force = evaluate(AtomicFrames(coord, types))["force"]
    target = force.detach().clone()
    target[0, :, 0] += force.new_tensor([2.0, -2.0])
    residual = target - force
    parameters = [p for p in model.parameters() if p.requires_grad]
    for ordinary, direction in ((False, [1, 1]), (False, [0, 1]), (True, [0, 1])):
        loss = EnergyLoss(
            1.0,
            start_pref_e=0.0,
            limit_pref_e=0.0,
            start_pref_f=float(ordinary),
            limit_pref_f=float(ordinary),
            start_pref_pf=float(ordinary),
            limit_pref_pf=float(ordinary),
            start_pref_gf=1.0,
            limit_pref_gf=1.0,
            numb_generalized_coord=1,
        )
        task = TrainingTask(DEFAULT_TASK_KEY, model, loss)
        objective = TrainingObjective({task.key: task})
        jacobian = torch.zeros_like(force)
        jacobian[0, :, 0] = force.new_tensor(direction)
        labels = {
            "force": target,
            "find_force": True,
            "drdq": jacobian,
            "find_drdq": True,
            "atom_pref": force.new_tensor([[[2.0] * 3, [9.0] * 3]]),
            "find_atom_pref": True,
        }
        value, _, report, sites = objective(
            coord, types, label=labels, cur_lr=1.0, collect_metrics="totals"
        )
        expected = (residual * jacobian).sum().square()
        assert report.totals["rmse_gf"].weight == 1
        torch.testing.assert_close(report.totals["rmse_gf"].total, expected)
        if ordinary:
            expected = expected + 3 * residual[0, 0].square().mean()
            assert report.totals["rmse_f"].weight == 3
            assert report.totals["rmse_pf"].weight == 3
        assert sites["force"].tolist() == [[ordinary or bool(direction[0]), True]]
        torch.testing.assert_close(value, expected)
        reference = torch.autograd.grad(
            expected, parameters, allow_unused=True, retain_graph=True
        )
        actual = torch.autograd.grad(value, parameters, allow_unused=True)
        torch.testing.assert_close(actual, reference)


def test_partial_force_projection() -> None:
    """A missing real force invalidates its column while padding has no effect."""
    types = torch.tensor([[0, -1, 1]], device=default_device())
    force = torch.zeros((1, 3, 3), device=default_device(), requires_grad=True)
    outputs = ModelOutputs(
        {"force": force}, {"force": FORCE}, validity={"force": types == 0}
    )
    model = LossInputs(outputs, types)
    target = torch.full_like(force, torch.nan)
    target[0, 0] = force.new_tensor([2, 0, 0])
    jacobian = force.new_zeros((1, 3, 3, 2))
    jacobian[0, :, 0] = force.new_tensor([[1, 1], [9, 9], [0, 1]])
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_gf=1.0,
        numb_generalized_coord=2,
    )
    report = BatchMetrics(types)
    labels = {"force": target, "find_force": True, "drdq": jacobian, "find_drdq": True}
    sites = {}
    value, _ = loss(1.0, 3, model, labels, supervised_positions=sites, report=report)
    assert sites["force"].tolist() == [[True, False, False]]
    assert value.item() == 4 and report.totals["rmse_gf"].weight == 1
    value.backward()
    expected = torch.zeros_like(force)
    expected[0, 0, 0] = -4
    torch.testing.assert_close(force.grad, expected)


def test_weighted_energy_excludes_missing_frames_and_padding() -> None:
    """Only observed atomic contributions enter the signed sum and its gradient."""
    loss = EnergyLoss(
        1e-3,
        start_pref_e=1.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        enable_atom_ener_coeff=True,
    )
    # The first weighted sum loses its unit digit in single precision.
    atomic = torch.tensor(
        [[2**24, 5.0, 9.0], [2.0, 3.0, 4.0], [6.0, 7.0, 8.0]],
        dtype=torch.float32,
        device=default_device(),
        requires_grad=True,
    )
    mask = torch.tensor(
        [[1, 1, 1], [1, 1, 1], [1, 0, 0]], device=default_device(), dtype=torch.bool
    )
    coeff = atomic.new_tensor(
        [
            [-2.0, 1.0, 0.0],
            [torch.nan, torch.inf, 1.0],
            [0.5, torch.nan, torch.nan],
        ]
    )
    labels = {
        "energy": atomic.new_tensor([2 - 2**25, 2.0, 2.0], dtype=torch.float64),
        "find_energy": atomic.new_tensor([1, 0, 1]),
    }
    first = -2 * atomic[0, 0].double() + atomic[0, 1] - labels["energy"][0]
    last = 0.5 * atomic[2, 0] - labels["energy"][2]
    # A site with a zero coefficient still counts in the per-atom normalization.
    expected = (first.square() / 3 + last.square()) / 2
    metric = ((first.square() / 9 + last.square()) / 2).sqrt()
    (expected_gradient,) = torch.autograd.grad(expected, atomic)
    for flat in (False, True):
        if flat:
            model = {"atom_energy": atomic[mask], "n_node": mask.sum(dim=1)}
        else:
            model = {"atom_energy": atomic, "mask": mask}
        labels["atom_ener_coeff"] = coeff[mask] if flat else coeff
        supervised = {}
        actual, metrics = loss(
            1e-3, 7 if flat else 3, model, labels, supervised_positions=supervised
        )
        observed = mask & labels["find_energy"].bool()[:, None]
        torch.testing.assert_close(
            supervised["atom_energy"], observed[mask] if flat else observed
        )
        torch.testing.assert_close(actual, expected, rtol=1e-13, atol=0)
        torch.testing.assert_close(metrics["rmse_e"], metric, rtol=1e-13, atol=0)
        (gradient,) = torch.autograd.grad(actual, atomic)
        torch.testing.assert_close(gradient, expected_gradient)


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
    force = torch.tensor(
        rng.random((3, 4, 3)),
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    labels = {
        "force": force.new_tensor(rng.random((3, 4, 3))),
        "atom_pref": torch.ones_like(force),
    }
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

    loss = EnergyLoss(
        1e-3,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        **terms,
    )
    label = "atom_pref" if metric == "rmse_pf" else "drdq"
    assert {field.key for field in loss.label_requirement} == {"force", label}
    assert loss.required_outputs == {"force"}
    actual, metrics = loss(5e-4, 4, {"force": force}, labels)
    expected = 0.5 * error
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics[metric], error.sqrt())
    torch.testing.assert_close(
        torch.autograd.grad(actual, force), torch.autograd.grad(expected, force)
    )
    labels["find_force"] = False
    supervised = {}
    missing, metrics = loss(
        5e-4, 4, {"force": force}, labels, supervised_positions=supervised
    )
    assert not supervised and not missing.requires_grad
    assert missing.item() == 0
    assert metrics[metric].isnan()
    if metric == "rmse_gf":
        with pytest.raises(NotImplementedError, match="same number of atoms"):
            loss(
                5e-4,
                12,
                {"force": force, "n_node": force.new_tensor([4, 4, 4])},
                labels,
            )


@pytest.mark.parametrize("mode", ["mse", "intensive", "mae", "huber"])
def test_frame_and_site_weights(mode: str) -> None:
    """Frame errors weigh one and three included sites equally, atomic errors pool sites."""
    loss = EnergyLoss(
        1.0,
        start_pref_e=1.0,
        start_pref_f=1.0,
        start_pref_v=1.0,
        start_pref_ae=1.0,
        intensive_ener_virial=mode == "intensive",
        huber_delta=[1.0, 2.0, 3.0],
        loss_func="mse" if mode == "intensive" else mode,
    )
    assert ("rmse_f" in loss.training_metrics) == (mode != "mae")
    assert {item.key for item in loss.label_requirement} == {
        "energy",
        "force",
        "virial",
        "atom_ener",
    }
    # The first frame has two physical atoms, one excluded. Frame three has
    # no included sites and no defined per-atom normalization.
    nan = float("nan")
    mask = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=bool)
    physical = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=bool)
    atom = np.array([[1, nan, nan], [-2, 0, 3], [nan, nan, nan]])
    force = np.repeat(atom[..., None], 3, axis=-1) * 2
    energy = np.array([0.5, -6, nan])
    virial = np.repeat(np.array([[4], [3], [nan]]), 9, axis=-1)
    labels = {
        "energy": np.zeros((3, 1)),
        "virial": np.zeros((3, 9)),
        "find_energy": True,
        "find_virial": True,
        "find_force": True,
        "find_atom_ener": True,
    }
    # Per-frame residuals after division by count are (0.5, -2) and (4, 1).
    # For the Huber branch the four terms exercise both sides of each transition.
    expected = {
        "mse": (0.25 + 36 / 3 + 16 + 9 / 3) / 2 + 5 * (1 + 4 + 0 + 9) / 4,
        "intensive": (0.25 + 4 + 16 + 1) / 2 + 5 * (1 + 4 + 0 + 9) / 4,
        "mae": (0.5 + 2 + 4 + 1) / 2 + 3 * (1 + 2 + 0 + 3) / 4,
        "huber": (0.125 + 1.5 + 7.5 + 0.5) / 2 + (0.5 + 1.5 + 2.5 + 2 + 6 + 10) / 4,
    }
    for flat in (False, True):
        model = {
            "energy": energy[:, None] if flat else energy,
            "virial": virial,
            "force": force[physical] if flat else force,
            "atom_energy": atom[physical] if flat else atom,
            "mask": mask[physical] if flat else mask,
        }
        if flat:
            model["n_node"] = physical.sum(axis=1)
        labels["atom_ener"] = np.zeros_like(model["atom_energy"])
        labels["force"] = np.zeros_like(model["force"])
        value, metrics = loss(1.0, 6 if flat else 3, model, labels, mae=True)
        np.testing.assert_allclose(value, expected[mode], rtol=1e-14, atol=0)
        assert metrics["mae_e"] == 1.25
        assert metrics["mae_e_all"] == 3.25
        assert metrics["mae_v"] == 2.5
        if mode != "mae":
            assert metrics["rmse_e"] == pytest.approx(np.sqrt(2.125))
            assert metrics["rmse_v"] == pytest.approx(np.sqrt(8.5))
            assert metrics["rmse_f"] == pytest.approx(np.sqrt(14.0))
            assert metrics["rmse_ae"] == pytest.approx(np.sqrt(3.5))


@pytest.mark.parametrize("mode", ["relative", "huber"])
def test_force_norm_with_padding(mode: str) -> None:
    """Use one vector per atom for the norm objective and three components for MAE."""
    relative = mode == "relative"
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=1.0,
        loss_func="mae" if relative else "huber",
        f_use_norm=True,
        relative_f=1.0 if relative else None,
        huber_delta=1.0,
    )
    force = torch.zeros(
        (1, 3, 3), dtype=torch.float64, device=default_device(), requires_grad=True
    )
    mask = torch.tensor([[1, 0, 1]], device=default_device())
    labels = force.new_tensor([[3, 4, 0, torch.nan, torch.nan, torch.nan, 0, 0, 0]])
    value, metrics = loss(
        1.0,
        3,
        {"force": force, "mask": mask},
        {"force": labels, "find_force": True},
        mae=True,
    )
    scale = 6.0 if relative else 1.0
    expected = (5 / scale if relative else 4.5) / 2
    assert value.item() == pytest.approx(expected)
    assert metrics["mae_f"].item() == pytest.approx(7 / (6 * scale))
    value.backward()
    grad = torch.zeros_like(force)
    grad[0, 0] = force.new_tensor([-3, -4, 0]) / (10 * scale)
    torch.testing.assert_close(force.grad, grad, rtol=1e-14, atol=0)


def test_half_force_norm_preserves_nonzero_gradients() -> None:
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=1.0,
        f_use_norm=True,
        loss_func="mae",
    )
    force = torch.tensor(
        [[1e-4, 0, 0], [300.0, 0, 0]],
        dtype=torch.float16,
        device=default_device(),
        requires_grad=True,
    )
    labels = {"force": torch.zeros_like(force), "find_force": True}
    value, _ = loss(1.0, 2, {"force": force}, labels)
    value.backward()
    assert value.item() == pytest.approx(150.00005)
    torch.testing.assert_close(force.grad, force.new_tensor([[0.5, 0, 0]] * 2))


def test_default_force_weights_cover_real_zero_labels() -> None:
    loss = EnergyLoss(
        1.0,
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_pf=1.0,
        limit_pref_pf=1e17,
        use_default_pf=True,
    )
    required = {item.key: item for item in loss.label_requirement}
    weights = required["atom_pref"]
    assert weights.source_policy == "default" and weights.repeat == 3
    force = np.array([[[1.0, -2.0, 0.0]]])
    labels = {
        "force": np.zeros_like(force),
        "find_force": True,
        "find_atom_pref": False,
        "atom_pref": np.full_like(force, weights.default),
    }
    value, _ = loss(1.0, 1, {"force": force}, labels)
    assert value == pytest.approx(5 / 3)

    batch = {
        "atype": np.array([[0, 0, -1], [0, 0, 0]]),
        "find_force": np.array([True, False]),
        "atom_pref": np.repeat([0.0, 1.0, -1.0, -1.0, np.inf, np.nan], 3),
    }
    loss.validate_batch(batch)
    for bad in (-1.0, np.inf, np.nan):
        batch["atom_pref"][:3] = bad
        with pytest.raises(ValueError, match=r"atom_pref.*frame 0"):
            loss.validate_batch(batch)
