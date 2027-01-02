# SPDX-License-Identifier: LGPL-3.0-or-later
import math

import numpy as np
import pytest

from deepmd.metrics.errors import (
    compute_error_stat,
)
from deepmd.metrics.reduction import (
    MetricTotal,
    WeightedMetrics,
    merge_weighted_errors,
)


def test_explicit_reduction_is_independent_of_display_names() -> None:
    """Pooling follows declared mean/rms semantics rather than metric key prefixes."""
    first = compute_error_stat(np.array([0.0, 2.0]), np.zeros(2))
    second = compute_error_stat(np.array([4.0, 4.0, 4.0, 4.0]), np.zeros(4))
    merged = merge_weighted_errors(
        [
            {"rmse_linear": MetricTotal(math.nan, 0.0, "mean")},
            {"rmse_signed": MetricTotal(-6.0, 2.0, "mean")},
            {"rms_empty": MetricTotal(-1.0, 0.0, "rms")},
            first.totals("rmse_linear", "energy_rms"),
            second.totals("rmse_linear", "energy_rms"),
        ]
    )
    assert merged == {
        "rmse_linear": pytest.approx((18.0 / 6.0, 6.0)),
        "rmse_signed": pytest.approx((-3.0, 2.0)),
        "energy_rms": pytest.approx((math.sqrt(68.0 / 6.0), 6.0)),
    }

    with pytest.raises(ValueError, match="Squared error total"):
        MetricTotal(-1.0, 1.0, "rms")
    for bad_weight in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="Metric weight"):
            MetricTotal(1.0, bad_weight, "mean")

    import torch

    for bad_tensor in (-1, -1.0, math.nan, math.inf):
        pool = WeightedMetrics()
        pool.merge({"score": MetricTotal(torch.tensor(1.0), torch.tensor(2.0))})
        pool.merge({"score": MetricTotal(torch.tensor(1.0), torch.tensor(bad_tensor))})
        with pytest.raises(ValueError, match="Metric weight"):
            pool.result()

    pool = WeightedMetrics()
    pool.merge({"score": MetricTotal(1.0, 1.0)})
    with pytest.raises(ValueError, match="Conflicting reductions"):
        pool.merge(
            {"other": MetricTotal(2.0, 1.0), "score": MetricTotal(1.0, 1.0, "rms")}
        )
    assert pool.result() == {"score": (1.0, 1.0)}
