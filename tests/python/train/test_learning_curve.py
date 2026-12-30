# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learning-curve columns and missing validation terms."""

from io import (
    StringIO,
)

import torch

from deepmd.evaluation.reduction import (
    Diagnostic,
)
from deepmd.train.reporting.curve import (
    LearningCurveWriter,
)
from deepmd.train.reporting.metrics import (
    TrainingMetricAccumulator,
    metric_values,
)


def test_learning_curve_row_uses_training_metric_order() -> None:
    metrics = TrainingMetricAccumulator(
        {"Default": {"rmse": Diagnostic("step"), "mae": Diagnostic("frame")}}
    )
    metrics.load_state_dict(
        {
            "disp_freq": None,
            "tasks": {"Default": (2, {"mae": (4.0, 2), "rmse": (2.0, 2)})},
        },
        device=torch.device("cpu"),
    )
    stream = StringIO()
    LearningCurveWriter().write_row(
        stream,
        step=1,
        learning_rate=0.1,
        train_results={"Default": metric_values(metrics.result("Default"))},
        valid_results={"Default": {"mae": 3.0}},
    )
    assert stream.getvalue().split() == [
        "1",
        "nan",
        "1.00e+00",
        "3.00e+00",
        "2.00e+00",
        "1.0e-01",
    ]


def test_symmetric_virial_display_is_task_specific() -> None:
    writer = LearningCurveWriter(symm_virial_tasks=["a"])
    values = {"a": {"rmse": 1.0, "mae_v": 2.0}, "b": {"rmse": 3.0, "mae_v": 4.0}}
    header = writer.format_header(values, values)
    assert "mae_symm_v_val_a" in header
    assert "mae_symm_v_trn_a" in header
    assert "mae_v_val_b" in header
    assert "mae_v_trn_b" in header
    assert list(values["a"]) == ["rmse", "mae_v"]
    single = {"a": values["a"]}
    assert "mae_symm_v_trn" in writer.format_header(single, single)
