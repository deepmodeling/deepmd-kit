# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for backend-independent training metric windows."""

import math

import numpy as np
import pytest

from deepmd.dpmodel.train.metrics import (
    TrainingMetricAccumulator,
)


def test_tasks_have_independent_counts_and_stable_columns() -> None:
    accumulator = TrainingMetricAccumulator(
        {"energy": ("rmse_f", "rmse"), "property": ("mae",)}
    )
    assert list(accumulator.average("energy")) == ["rmse", "rmse_f"]
    assert math.isnan(accumulator.average("property")["mae"])
    accumulator.add("energy", {"rmse": 1.0, "rmse_f": 2.0})
    accumulator.add("energy", {"rmse": 3.0, "rmse_f": 8.0})
    accumulator.add("property", {"mae": 7.0})
    assert accumulator.average("energy") == {"rmse": 2.0, "rmse_f": 5.0}
    assert accumulator.average("property") == {"mae": 7.0}
    assert accumulator.count("energy") == 2
    assert accumulator.count("property") == 1

    accumulator.reset()
    assert accumulator.count("energy") == 0
    assert accumulator.count("property") == 0
    assert list(accumulator.average("energy")) == ["rmse", "rmse_f"]
    assert all(math.isnan(value) for value in accumulator.average("energy").values())
    accumulator.add("energy", {"rmse": 9.0, "rmse_f": 4.0})
    assert accumulator.average("energy") == {"rmse": 9.0, "rmse_f": 4.0}


def test_accumulation_does_not_alias_or_modify_backend_buffers() -> None:
    accumulator = TrainingMetricAccumulator({"task": ("rmse",)})
    value = np.array(2.0, dtype=np.float32)
    accumulator.add("task", {"rmse": value})
    value[...] = 6.0
    accumulator.add("task", {"rmse": value})
    assert value == 6.0
    assert accumulator.average("task") == {"rmse": 4.0}


@pytest.mark.parametrize("length", [4, 3])
@pytest.mark.parametrize("name", ["rmse", "rmse_e"])
@pytest.mark.parametrize(
    ("invalid", "kind"),
    [(float("nan"), "NaN"), (float("inf"), "Infinity"), (-float("inf"), "Infinity")],
)
def test_missing_label_and_nonfinite_metric(
    length: int, name: str, invalid: float, kind: str
) -> None:
    from deepmd.dpmodel.train.metrics import (
        metric_validity,
    )

    accumulator = TrainingMetricAccumulator({"task": ("rmse", "rmse_e")})
    for step in range(length):
        metrics = {"rmse": 2.0, "rmse_e": float("nan") if step == 1 else 4.0}
        accumulator.add(
            "task", metrics, metric_validity(metrics, {"find_energy": step != 1}, None)
        )
    accumulator.synchronize()
    assert accumulator.average("task") == {"rmse": 2.0, "rmse_e": 4.0}
    accumulator.reset()
    for step in range(length):
        accumulator.add("task", {name: invalid if step == 1 else 2.0})
    with pytest.raises(
        RuntimeError, match=f"{kind} detected in training metric task/{name}"
    ):
        accumulator.synchronize()


def test_dos_and_cdf_share_availability():
    from deepmd.dpmodel.train.metrics import (
        metric_validity,
    )

    metrics = {"rmse_local_dos": 1.0, "rmse_global_cdf": 2.0, "rmse_local_cdf": 1.0}
    flags = metric_validity(
        metrics, {"find_atom_dos": False, "find_dos": True}, object()
    )
    assert flags == {
        "rmse_local_dos": False,
        "rmse_global_cdf": True,
        "rmse_local_cdf": False,
    }


def test_unknown_metric_does_not_partially_update_the_window() -> None:
    accumulator = TrainingMetricAccumulator({"task": ("rmse",)})
    with pytest.raises(ValueError, match=r"Undeclared display metrics.*mae"):
        accumulator.add("task", {"rmse": 1.0, "mae": 2.0})
    assert accumulator.count("task") == 0
