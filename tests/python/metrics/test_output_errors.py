# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent checks of physical row selection and metric denominators."""

import math

import numpy as np
import pytest
import torch

from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    ModelOutputs,
    ObservedValues,
    QuantitySpec,
)
from deepmd.metrics.errors import (
    comparable,
    output_errors,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    WeightedMetrics,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.properties.grid_density import (
    GridDensityLoss,
)


def test_weighted_force_uses_distinct_training_and_test_counts() -> None:
    """Training counts selected components even when a measured weight is zero."""
    force = torch.ones((1, 3, 3), requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    ref = torch.zeros_like(force)
    ref[:, 2] = torch.nan
    weights = torch.tensor([[3.0, 0.0, torch.nan]])
    objective = EnergyLoss(
        starter_learning_rate=1,
        start_pref_e=0,
        limit_pref_e=0,
        start_pref_f=0,
        limit_pref_f=0,
        start_pref_pf=1,
        limit_pref_pf=1,
    )
    loss, _ = objective(
        1,
        3,
        {"force": force, "mask": valid},
        {
            "force": ref,
            "atom_pref": weights.repeat_interleave(3, dim=-1),
            "find_force": True,
            "find_atom_pref": True,
        },
    )
    assert loss.item() == 9 / 6
    (gradient,) = torch.autograd.grad(loss, force)
    expected = torch.zeros_like(force)
    expected[:, 0] = 1
    torch.testing.assert_close(gradient, expected)

    outputs = ModelOutputs({"force": force}, {"force": FORCE}, {"force": valid})
    errors = output_errors(
        outputs, "force", ObservedValues(ref), weights=ObservedValues(weights)
    )
    assert (errors.squared, errors.weight, errors.rmse) == (9, 9, 1)
    assert not errors.squared.requires_grad
    assert output_errors(outputs, "force", ObservedValues(ref)).weight == 6
    assert output_errors(outputs, "force", None).weight == 0
    invalid = output_errors(
        outputs, "force", ObservedValues(ref), weights=ObservedValues(-weights)
    )
    with pytest.raises(ValueError, match="weight"):
        _ = invalid.rmse


def test_row_selection_preserves_response_component_axes() -> None:
    """Three slots must not be confused with either Cartesian axis."""
    response = np.full((2, 3, 3, 3), np.nan)
    response[0, :, 1, :] = np.arange(9).reshape(3, 3)
    spec = QuantitySpec(("xyz", "atom", "xyz"))
    result = ModelOutputs(
        {"response": response},
        {"response": spec},
        {"response": np.array([[True, True, False], [True] * 3])},
    )
    reference = ObservedValues(
        np.zeros_like(response),
        row_present=np.array([[False, True, True], [True] * 3]),
    )
    errors = output_errors(result, "response", reference, np.array([True, False]))
    assert (errors.absolute, errors.squared, errors.weight) == (36, 204, 9)


def test_packed_points_and_per_frame_density_loss() -> None:
    """Packed test errors count points and density training averages frames."""
    points = torch.tensor([1.0, 2.0, 1.0, 3.0, torch.nan])
    output = ModelOutputs(
        {"density": points},
        {"density": QuantitySpec(("point",))},
        point_offsets=torch.tensor([0, 3, 4, 5]),
    )
    reference = ObservedValues(
        torch.zeros_like(points), frame_present=torch.tensor([True, True, False])
    )
    errors = output_errors(output, "density", reference)
    assert (errors.squared, errors.weight) == (15, 4)
    dense = torch.tensor([[1.0, 2.0, 1.0], [3.0, torch.nan, torch.nan]])
    loss, _ = GridDensityLoss()(
        1,
        1,
        {"density": dense, "mask": torch.isfinite(dense)},
        {"density": torch.zeros_like(dense)},
    )
    assert loss.item() == 11 / 2


def test_matrix_blocks_and_window_totals() -> None:
    """A missing matrix and an empty source add no pseudo-observations."""
    matrices = (np.ones((6, 6)), np.zeros((9, 9)), np.full((3, 3), np.nan))
    reference = ObservedValues((np.zeros((6, 6)), np.zeros((9, 9)), None))
    output = ModelOutputs(
        {"hessian": matrices},
        {"hessian": QuantitySpec(("atom", "xyz", "atom", "xyz"))},
    )
    np.testing.assert_equal(
        comparable(output, "hessian", reference), [True, True, False]
    )
    errors = output_errors(output, "hessian", reference)
    assert (errors.squared, errors.weight) == (36, 117)

    pool = WeightedMetrics()
    for energies, counts in (([0.0], [1]), ([torch.nan], [0]), ([8, 12, 4], [2, 3, 1])):
        values = torch.tensor(energies)
        result = ModelOutputs({"energy": values}, {"energy": ENERGY})
        stat = output_errors(
            result,
            "energy",
            ObservedValues(torch.zeros_like(values)),
            divisor=torch.tensor(counts),
        )
        pool.merge(stat.totals("mae", "rmse"))
    assert pool.result() == {"mae": (3, 4), "rmse": (math.sqrt(12), 4)}

    with pytest.raises(ValueError, match="divisors"):
        output_errors(
            ModelOutputs({"energy": np.zeros(1)}, {"energy": ENERGY}),
            "energy",
            ObservedValues(np.zeros(1)),
            divisor=np.array([np.nan]),
        )


def test_device_counts_and_invalid_windows() -> None:
    """A later positive batch must not hide an invalid denominator or square."""
    large = 2**24 + 1
    pool = WeightedMetrics()
    pool.merge({"error": MetricTotal(torch.tensor(1.0), torch.tensor(large))})
    assert pool.result()["error"][1] == large

    for value, weight in ((-2.0, 1), (1.0, -2)):
        pool = WeightedMetrics()
        for total, count in ((value, weight), (3.0, 3)):
            pool.merge(
                {"error": MetricTotal(torch.tensor(total), torch.tensor(count), "rms")}
            )
        with pytest.raises(ValueError, match="weight"):
            pool.result()


def test_device_and_host_scalars_share_a_metric() -> None:
    """A host denominator and a device numerator form one additive pair."""
    pool = WeightedMetrics()
    pool.merge({"x": MetricTotal(torch.tensor(8.0), np.int64(2))})
    pool.merge({"x": MetricTotal(np.float64(7.0), torch.tensor(3))})
    assert pool.result() == {"x": (3.0, 5.0)}
    with pytest.raises(ValueError, match="scalars"):
        MetricTotal(torch.ones(2), 1)
