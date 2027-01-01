# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learning-curve columns and missing validation terms."""

from io import (
    StringIO,
)

import torch

from deepmd.train.loss.supervision.reduction import (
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
    previous = TrainingMetricAccumulator(
        {"Default": {"mae": Diagnostic("frame"), "rmse": Diagnostic("step")}}
    )
    previous.add("Default", {"mae": 2.0, "rmse": 1.0})
    metrics.load_state_dict(previous.state_dict(), device=torch.device("cpu"))
    stream = StringIO()
    LearningCurveWriter().write_row(
        stream,
        step=1,
        learning_rate=0.1,
        train_results={
            "Default": metric_values(
                metrics.result("Default"), step=1, phase="training"
            )
        },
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
    writer = LearningCurveWriter(named_tasks=True)
    metrics = {"rmse": (1.0, 1), "mae_v": (2.0, 1)}
    values = {
        key: metric_values(
            metrics, step=1, phase="training", task=key, symm_virial=key == "a"
        )
        for key in ("a", "b")
    }
    header = writer.format_header(values, values)
    assert "mae_symm_v_val_a" in header
    assert "mae_symm_v_trn_a" in header
    assert "mae_v_val_b" in header
    assert "mae_v_trn_b" in header
    assert list(metrics) == ["rmse", "mae_v"]
    single = {"a": values["a"]}
    assert "mae_symm_v_trn_a" in writer.format_header(single, single)
