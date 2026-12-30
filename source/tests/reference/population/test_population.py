# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check spin-resolved atomic predictions, objectives and gradients."""

from __future__ import (
    annotations,
)

import json
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import pytest

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.dpmodel.loss.factory import (
    build_losses,
)
from deepmd.dpmodel.loss.population import (
    PopulationLoss,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.dpmodel.train.data import (
    get_additional_data_requirement,
)
from deepmd.infer.deep_eval import (
    DeepEval,
)
from deepmd.infer.deep_population import (
    DeepPopulation,
)
from deepmd.infer.model_test import (
    build_tester,
)

from ..weights import (
    reference_model,
    reference_parameters,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.model.dp_model import (
        DPModel,
    )

ROOT = Path(__file__).parent
REFERENCE = json.loads((ROOT / "reference.json").read_text())


@pytest.fixture
def model() -> DPModel:
    """Construct the two-channel model with fixed weights."""
    return reference_model(REFERENCE)


def _data() -> DeepmdData:
    return DeepmdData(str(ROOT / "data"), shuffle_test=False, sort_atoms=False)


def test_population_gradients(model: DPModel) -> None:
    """Compare both channels, the five loss terms and all parameter gradients."""
    import torch

    config = {**REFERENCE, "learning_rate": {"start_lr": 1.0}}
    loss = build_losses(config, {"Default": model})["Default"]
    data = _data()
    data.add_data_requirements(loss.label_requirement)
    data.add_data_requirements(get_additional_data_requirement(model))
    batch = data.get_test()
    device = next(model.parameters()).device
    prediction = model(
        torch.as_tensor(batch["coord"], device=device).reshape(2, 3, 3),
        torch.as_tensor(batch["type"], device=device),
        torch.as_tensor(batch["box"], device=device),
        aparam=torch.as_tensor(batch["aparam"], device=device).reshape(2, 3, 1),
        request=loss.required_outputs,
    )
    population = prediction["population"]
    population.retain_grad()
    expected = REFERENCE["expected"]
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
        params = {**loss.serialize(), "loss_func": name}
        objective, _ = PopulationLoss.deserialize(params)(1.0, 3, prediction, labels)
        check(objective, expected[f"{name}_loss"])


@pytest.mark.parametrize("case", ["exact_match", "all_masked"])
def test_zero_population_gradient(case: str) -> None:
    """An exact fit or an empty mask has a finite zero RMSE gradient."""
    import torch

    sample = REFERENCE["loss_cases"][case]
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
    for key, value in metrics.items():
        assert value.item() == expected["metrics"].get(key, 0.0)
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


def test_population_inference(model: DPModel, tmp_path: Path) -> None:
    """Compare both model formats and their detail files in atom order."""
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
        serialize_model,
    )

    record = serialize_model(model.eval(), REFERENCE["model"])
    expected = REFERENCE["expected"]
    for extension, save in (("dp", save_dp_model), ("pte", deserialize_to_file)):
        path = str(tmp_path / f"model.{extension}")
        save(path, record)
        with DeepEval(path, auto_batch_size=False) as dp:
            assert isinstance(dp, DeepPopulation)
            data = _data()
            tester = build_tester(dp, atomic=False)
            errors = tester.run(data, "TiO", 2, str(tmp_path / "detail"))
            for name in ("mae", "rmse"):
                value, weight = errors[f"{name}_population"]
                assert weight == 12
                assert value == pytest.approx(expected["metrics"][name], abs=1e-11)
            batch = data.get_test()
            for frames in (slice(None), slice(0, 1), slice(1, 2)):
                (population,) = dp.eval(
                    batch["coord"][frames],
                    batch["box"][frames],
                    batch["type"][0],
                    aparam=batch["aparam"][frames],
                )
                np.testing.assert_allclose(
                    population, expected["population"][frames], atol=1e-11, rtol=0
                )
            detail = np.loadtxt(tmp_path / "detail.population.out")
            np.testing.assert_array_equal(
                detail[:, :2], batch["atom_population"].reshape(-1, 2)
            )
            np.testing.assert_allclose(
                detail[:, 2:],
                np.reshape(expected["population"], (-1, 2)),
                atol=1e-11,
                rtol=0,
            )
