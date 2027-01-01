# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for backend-independent training metric windows."""

import math

import numpy as np
import pytest

from deepmd.dpmodel.train.metrics import (
    TrainingMetricAccumulator,
    ValidationMetricAccumulator,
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


@pytest.mark.parametrize("metrics", [{}, {"rmse": float("nan")}])
def test_missing_and_nan_metrics_are_not_silently_zeroed(metrics: dict) -> None:
    accumulator = TrainingMetricAccumulator({"task": ("rmse",)})
    accumulator.add("task", {"rmse": 1.0})
    accumulator.add("task", metrics)
    assert math.isnan(accumulator.average("task")["rmse"])
    assert accumulator.count("task") == 2


def test_unknown_metric_does_not_partially_update_the_window() -> None:
    accumulator = TrainingMetricAccumulator({"task": ("rmse",)})
    with pytest.raises(ValueError, match=r"Undeclared display metrics.*mae"):
        accumulator.add("task", {"rmse": 1.0, "mae": 2.0})
    assert accumulator.count("task") == 0


def test_interval_average_counts_labeled_steps_per_metric() -> None:
    fields = {"rmse_f": ("force",), "rmse_pf": ("force", "atom_pref")}
    metrics = TrainingMetricAccumulator({"task": tuple(fields)}, {"task": fields})
    metrics.add(
        "task",
        {"rmse_f": 1.0, "rmse_pf": math.nan},
        labels={"find_force": np.array([1, 0]), "find_atom_pref": np.array([0, 1])},
    )
    metrics.add(
        "task",
        {"rmse_f": 5.0, "rmse_pf": 2.0},
        labels={"find_force": True, "find_atom_pref": np.array([1, 1, 1])},
    )
    assert metrics.average("task") == {"rmse_f": 3.0, "rmse_pf": 2.0}


@pytest.mark.parametrize("metric", ["rmse_h", "rmse_hvp"])
def test_validation_weights_physical_atoms_and_valid_frames(metric: str) -> None:
    """Unequal batches distinguish frame-pooled RMSE from per-atom averages."""
    metrics = ValidationMetricAccumulator(
        {"mae_e": ("energy",), "rmse_f": ("force",), "rmse_h": ("hessian",)}
    )
    metrics.add(
        {"mae_e": 10.0, "rmse_f": 2.0, metric: 2.0},
        {"atype": np.array([[0, 1, -1], [2, 2, -1]])},
        labels={"find_energy": True, "find_force": True, "find_hessian": True},
        atom_mask=np.array([[1, 1, 0], [0, 0, 0]]),
    )
    metrics.add(
        {"mae_e": 20.0, "rmse_f": math.nan, metric: 4.0},
        {"atype": np.zeros(6, dtype=int), "n_node": np.array([2, 3, 1])},
        labels={
            "frame_mask": np.array([True, True, False]),
            "find_energy": np.array([False, True, True]),
            "find_force": np.array([False, False, True]),
            "find_hessian": True,
        },
    )
    metrics.add(
        {metric: math.nan},
        {"n_node": np.array([1, 2])},
        labels={"frame_mask": np.array([True, False]), "find_hessian": True},
        atom_mask=np.array([0, 1, 1]),
    )
    assert metrics.average() == {
        "mae_e": 100.0 / 7,
        "rmse_f": 2.0,
        metric: math.sqrt(12.0),
    }


def test_validation_pools_labeled_magnetic_components() -> None:
    """One and three labeled sites contribute in proportion to their counts."""
    fields = {"rmse_fm": ("force_mag",), "mae_fm": ("force_mag",)}
    metrics = ValidationMetricAccumulator(fields)
    metrics.add(
        dict.fromkeys(fields, 1.0),
        {"atype": np.zeros((2, 4), dtype=int)},
        labels={"find_force_mag": True},
        atom_mask=np.array([[1, 0, 0, 0], [0, 0, 0, 0]]),
    )
    metrics.add(
        dict.fromkeys(fields, 3.0),
        {"n_node": np.array([4, 2, 1])},
        labels={
            "find_force_mag": np.array([True, False, True]),
            "frame_mask": np.array([True, True, False]),
        },
        atom_mask=np.array([1, 1, 0, 1, 1, 1, 1]),
    )
    metrics.add(
        dict.fromkeys(fields, math.nan),
        {"atype": np.zeros((1, 2), dtype=int)},
        labels={"find_force_mag": True},
        atom_mask=np.array([[0, 0]]),
    )
    assert metrics.average() == {"rmse_fm": math.sqrt(7.0), "mae_fm": 2.5}
