# SPDX-License-Identifier: LGPL-3.0-or-later
"""Declared display columns match real loss outputs without sampling a model."""

from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.potential.spin import (
    EnergySpinLoss,
)
from deepmd.train.loss.properties.frame import (
    PropertyLoss,
)
from deepmd.train.loss.properties.tensor import (
    DOSLoss,
    TensorLoss,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
)


def _data() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(812)
    shapes = {
        "energy": (2, 1),
        "force": (2, 3, 3),
        "force_mag": (2, 3, 3),
        "virial": (2, 9),
        "atom_energy": (2, 3, 1),
        "hessian": (2, 9, 9),
        "dos": (2, 4),
        "atom_dos": (2, 3, 4),
        "dipole": (2, 3, 3),
        "global_dipole": (2, 3),
        "property": (2, 2),
    }
    prediction = {key: rng.random(shape) for key, shape in shapes.items()}
    labels = {key: rng.random(shape) for key, shape in shapes.items()}
    labels["atom_ener"] = labels.pop("atom_energy")
    labels["atom_dipole"] = labels.pop("dipole")
    labels["dipole"] = labels.pop("global_dipole")
    labels["atom_pref"] = np.ones((2, 3, 3))
    labels["drdq"] = np.ones((2, 9, 1))
    prediction["mask_mag"] = np.ones((2, 3, 1), dtype=bool)
    return prediction, labels


def _check_metrics(loss: Loss, found: float = 1.0) -> None:
    names = tuple(loss.training_metrics)
    prediction, labels = _data()
    labels.update({f"find_{name}": found for name in list(labels)})
    _, metrics = loss(1.0, 3, prediction, labels)
    assert set(names) == set(metrics)
    assert tuple(loss.training_metrics) == names


@pytest.mark.parametrize(
    "kind,loss_func,all_terms,found",
    [
        ("ener", "mse", True, 1.0),
        ("ener", "mae", True, 1.0),
        ("ener", "mse", False, 0.0),
        ("ener_spin", "mse", True, 1.0),
        ("ener_spin", "mae", True, 1.0),
    ],
)
def test_energy_metric_names(
    found: float, loss_func: str, kind: str, all_terms: bool
) -> None:
    terms = ("e", "f", "v", "ae", "pf", "gf", "h")
    if kind == "ener_spin":
        terms = ("e", "fr", "fm", "v", "ae")
    options: dict[str, Any] = {"loss_func": loss_func}
    for term in terms:
        for endpoint in ("start", "limit"):
            options[f"{endpoint}_pref_{term}"] = float(all_terms or term == "e")
    if kind == "ener":
        options["numb_generalized_coord"] = 1
    loss_type = EnergyLoss if kind == "ener" else EnergySpinLoss
    _check_metrics(loss_type(starter_learning_rate=1.0, **options), found)


@pytest.mark.parametrize(
    "kind,local,global_",
    [
        ("dos", True, True),
        ("dos", False, True),
        ("tensor", True, True),
        ("tensor", True, False),
    ],
)
def test_tensor_metric_names(local: bool, global_: bool, kind: str) -> None:
    loss: Loss
    if kind == "tensor":
        loss = TensorLoss(
            tensor_name="dipole",
            label_name="dipole",
            tensor_size=3,
            pref_atomic=float(local),
            pref=float(global_),
        )
    else:
        options: dict[str, Any] = {"numb_dos": 4}
        for term in ("dos", "cdf", "ados", "acdf"):
            for endpoint in ("start", "limit"):
                options[f"{endpoint}_pref_{term}"] = float(
                    local if term.startswith("a") else global_
                )
        loss = DOSLoss(starter_learning_rate=1.0, **options)
    _check_metrics(loss)


@pytest.mark.parametrize(
    "metric", [["mae"], ["smooth_mae", "mae", "mse", "rmse", "mape"]]
)
def test_property_metric_names(metric: list[str]) -> None:
    loss = PropertyLoss(
        task_dim=2,
        var_name="property",
        metric=metric,
        out_std=[1.0, 1.0],
    )
    _check_metrics(loss)
