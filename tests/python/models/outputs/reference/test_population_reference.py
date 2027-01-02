# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check spin-resolved atomic predictions, objectives and gradients."""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.infer import (
    evaluate_dataset,
    open_session,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.properties.population import (
    PopulationLoss,
)
from deepmd.train.loss.supervision.definition import (
    build_loss,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdData,
)
from deepmd.train.session.tasks import (
    get_additional_data_requirement,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.python.models.outputs.reference.se_a_weights import (
    reference_model,
    reference_parameters,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )

    from deepmd.dpmodel.composition.evaluation.selection import (
        DPModel,
    )

ROOT = REFERENCE / "population"
RECORD = json.loads((ROOT / "reference.json").read_text())


@pytest.fixture
def model() -> DPModel:
    """Construct the two-channel model with fixed weights."""
    return reference_model(RECORD, device=default_device())


def _data(model: DPModel) -> DeepmdData:
    data = DeepmdData(str(ROOT / "data"), shuffle_test=False, sort_atoms=False)
    data.add_data_requirements(get_additional_data_requirement(model))
    data.add_data_requirements(PopulationLoss().label_requirement)
    return data


def test_population_gradients(model: DPModel) -> None:
    """Compare both channels, the five loss terms and all parameter gradients."""
    import torch

    loss = build_loss(RECORD["loss"], model, start_lr=1.0)
    batch = _data(model).get_test()
    device = next(model.parameters()).device
    prediction = forward_graph(
        model,
        torch.as_tensor(batch["coord"], device=device).reshape(2, 3, 3),
        torch.as_tensor(batch["type"], device=device),
        torch.as_tensor(batch["box"], device=device),
        aparam=torch.as_tensor(batch["aparam"], device=device).reshape(2, 3, 1),
        request=loss.required_outputs,
    )
    population = prediction["population"]
    population.retain_grad()
    expected = RECORD["expected"]
    labels = {
        "atom_population": torch.as_tensor(batch["atom_population"], device=device)
    }
    objective, metrics = loss(1.0, 3, prediction, labels)
    objective.backward()

    def check(value: torch.Tensor, reference: float | list) -> None:
        torch.testing.assert_close(
            value, value.new_tensor(reference), rtol=0, atol=1e-11
        )

    check(population, expected["population"])
    check(objective, expected["loss"])
    for key, value in expected["metrics"].items():
        check(metrics[key], value)
    check(population.grad, expected["grad_population"])
    for parameter, values in reference_parameters(model, expected["grad_weights"]):
        check(parameter.grad, values)
    for name in ("mae", "rmse"):
        params = {**RECORD["loss"], "loss_func": name}
        objective, _ = build_loss(params, model, start_lr=1.0)(
            1.0, 3, prediction, labels
        )
        check(objective, expected[f"{name}_loss"])


@pytest.mark.parametrize("case", ["exact_match", "all_masked"])
def test_zero_population_gradient(case: str) -> None:
    """An exact fit or an empty mask has a finite zero RMSE gradient."""
    import torch

    sample = RECORD["loss_cases"][case]
    prediction = torch.tensor(
        sample["population"], dtype=torch.float64, requires_grad=True
    )
    loss = PopulationLoss(loss_func=sample["loss_func"], metric=["mae", "rmse"])
    objective, metrics = loss(
        1.0,
        2,
        {"population": prediction, "mask": torch.tensor(sample["mask"])},
        {"atom_population": prediction.new_tensor(sample["atom_population"])},
    )
    objective.backward()
    expected = sample["expected"]
    assert objective.item() == expected["loss"]
    for key, value in expected["metrics"].items():
        assert metrics[key].item() == value
    for key in ("spin", "spin_total", "pop", "pop_alpha_total", "pop_beta_total"):
        assert metrics[f"{key}_loss"].item() == 0.0
    torch.testing.assert_close(
        prediction.grad,
        prediction.new_tensor(expected["grad_population"]),
        atol=0,
        rtol=0,
    )


def test_zero_labels_in_unequal_frames() -> None:
    """Zero labels carry supervision even when only the frame totals differ."""
    import torch

    # One and three atoms have a mean count of two. The total spin errors
    # are +1 and -1. Both frames contribute, including the final zero site.
    population = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], requires_grad=True
    )
    loss = PopulationLoss(loss_func="mae", limit_pref_spin=3.0)
    objective, _ = loss(
        0.5,
        4,
        {"population": population, "n_node": torch.tensor([1, 3])},
        {"atom_population": torch.zeros_like(population)},
    )
    objective.backward()
    assert objective.item() == 10.0
    torch.testing.assert_close(
        population.grad,
        torch.tensor([[3.5, -2.0], [-1.0, 3.5], [0.5, 2.5], [0.0, 2.0]]),
    )


@pytest.mark.parametrize("extension", ["pt", "pt2"])
def test_population_inference(model: DPModel, tmp_path: Path, extension: str) -> None:
    """Compare the saved weights, independent labels and predictions in atom order."""
    from tests.support.checkpoint.writing import (
        _save_pt_checkpoint,
    )

    expected = RECORD["expected"]
    path = tmp_path / "model.pt"
    _save_pt_checkpoint(model, RECORD["model"], path)
    if extension == "pt2":
        from deepmd import (
            deploy,
        )

        path = deploy.freeze(path, path.with_suffix(".pt2")).path
    with open_session(path) as session:
        data = _data(model)
        errors = evaluate_dataset(
            session, ROOT / "data", detail_file=tmp_path / "detail"
        ).metrics
        for name in ("mae", "rmse"):
            error = errors[f"{name}_population"]
            assert error.weight == 12
            assert error.value == pytest.approx(expected["metrics"][name], abs=1e-11)
        batch = data.get_test()
        frames = AtomicFrames(
            batch["coord"].reshape(2, 3, 3),
            batch["type"][0],
            pbc=True,
            cell=batch["box"].reshape(2, 3, 3),
            conditions={"aparam": batch["aparam"].reshape(2, 3, 1)},
        )
        for size in (1, 2):
            result = session.predict(frames, outputs=("population",), batch_size=size)
            np.testing.assert_allclose(
                result["population"], expected["population"], atol=1e-11, rtol=0
            )
        detail = np.loadtxt(tmp_path / "detail.population.out")
        np.testing.assert_array_equal(
            detail[:, -4:-2], batch["atom_population"].reshape(-1, 2)
        )
        np.testing.assert_allclose(
            detail[:, -2:],
            np.reshape(expected["population"], (-1, 2)),
            atol=1e-11,
            rtol=0,
        )
