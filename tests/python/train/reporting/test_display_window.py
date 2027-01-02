# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import math
from contextlib import (
    nullcontext,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
)
from deepmd.train.loss.unimol.pretraining import (
    UniMolLoss,
)
from deepmd.train.progress.sampling import (
    collect_training_data_progress,
)
from deepmd.train.reporting.metrics import (
    TrainingMetricAccumulator,
    step_metrics,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    TrainingTask,
    training_readers,
)
from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.training.restart import _config as restart_config
from tests.cases.training.restart import (
    _write_directory,
)


def _training_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Snapshot the display metrics for a single optimizer step."""
    return {
        key: float(value.detach()) if torch.is_tensor(value) else float(value)
        for key, value in metrics.items()
    }


def _config(multi_task: bool, validation: bool, disp_avg: bool) -> dict[str, Any]:
    model = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 8],
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [8], "precision": "float64", "seed": 1},
        "data_stat_nbatch": 1,
    }
    data = {
        "training_data": {
            "systems": [WATER_TRAIN],
            "batch_size": 1,
        }
    }
    if validation:
        data["validation_data"] = {**data["training_data"], "numb_batch": 1}
    loss = {
        "type": "ener",
        "start_pref_e": 1.0,
        "limit_pref_e": 1.0,
        "start_pref_f": 1.0,
        "limit_pref_f": 1.0,
    }
    config = {
        "model": model,
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-4,
            "stop_lr": 1e-6,
            "decay_steps": 100,
        },
        "loss": loss,
        "training": {
            **data,
            "numb_steps": 6,
            "disp_freq": 3,
            "disp_avg": disp_avg,
            "save_freq": 6,
            "seed": 1,
        },
    }
    if multi_task:
        config["model"] = {"model_dict": {"a": deepcopy(model), "b": deepcopy(model)}}
        del config["loss"]
        config["loss_dict"] = {"a": loss, "b": {**loss, "loss_func": "mae"}}
        for key in data:
            del config["training"][key]
        config["training"]["data_dict"] = {"a": deepcopy(data), "b": deepcopy(data)}
        config["training"]["model_prob"] = {"a": 0.5, "b": 0.5}
    from deepmd.train.session.workflow import (
        resolve_training,
    )

    return resolve_training(config)[0]


@pytest.mark.parametrize(
    "multi_task,disp_avg,validation",
    [
        (False, False, False),
        (False, True, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_display_matches_optimization_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    multi_task: bool,
    disp_avg: bool,
    validation: bool,
) -> None:
    """Unequal task counts, unseen tasks and window resets preserve batch order."""
    from deepmd.train.session.loop import (
        Trainer,
    )

    monkeypatch.chdir(tmp_path)
    trainer = Trainer(_config(multi_task, validation, disp_avg))
    forward = trainer.wrapper.forward
    observations: list[tuple[str, dict[str, float]]] = []

    def record_forward(*args: Any, **kwargs: Any) -> Any:
        result = forward(*args, **kwargs)
        if trainer.wrapper.training:
            observations.append(
                (kwargs.get("task_key", "Default"), _training_metrics(result[1]))
            )
        return result

    task_order = ["a", "a", "a", "b", "b", "a"]
    sampling = nullcontext()
    if multi_task:
        sampling = patch.object(
            trainer,
            "select_task",
            side_effect=[trainer.tasks[key] for key in task_order],
        )
    with (
        sampling,
        patch.object(trainer.wrapper, "forward", side_effect=record_forward),
        patch.object(trainer, "next_batch", wraps=trainer.next_batch) as next_batch,
    ):
        trainer.run()

    training_reads = [
        call.kwargs.get("task_key", "Default")
        for call in next_batch.call_args_list
        if call.kwargs.get("is_train", True)
    ]
    expected_tasks = task_order if multi_task else ["Default"] * 6
    assert training_reads == expected_tasks
    assert [key for key, _ in observations] == expected_tasks
    lines = (tmp_path / "lcurve.out").read_text().splitlines()
    columns = lines[0].split()[1:]
    rows = [line.split() for line in lines if not line.startswith("#")]
    assert [int(row[0]) for row in rows] == [1, 3, 6]
    assert any("_val" in column for column in columns) is validation
    required = {
        f"{metric}_trn_{task}" if multi_task else f"{metric}_trn"
        for task, values in observations
        for metric in values
    }
    assert sorted(column for column in columns if "_trn" in column) == sorted(required)
    previous_step = 0
    for row in rows:
        assert len(row) == len(columns)
        step = int(row[0])
        window = (
            observations[previous_step:step]
            if disp_avg
            else observations[step - 1 : step]
        )
        for index, column in enumerate(columns):
            if "_trn" not in column:
                continue
            metric, suffix = column.split("_trn", 1)
            key = suffix[1:] if multi_task else "Default"
            values = [metrics[metric] for task, metrics in window if task == key]
            if values:
                assert float(row[index]) == pytest.approx(
                    sum(values) / len(values), rel=5e-3
                )
            else:
                assert math.isnan(float(row[index])), column
        previous_step = step


def test_restart_between_displays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume the interval and the independent sampled validation readers."""
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.session.loop import (
        Trainer,
    )
    from deepmd.train.session.workflow import (
        resolve_training,
    )

    monkeypatch.chdir(tmp_path)
    # Seed 2 selects a, a, b. The first display closes its own interval.
    config = _config(multi_task=True, validation=True, disp_avg=True)
    config["training"].update(numb_steps=3, save_freq=2, seed=2)
    initial = Trainer(deepcopy(config))
    initial.run()
    curve = tmp_path / "lcurve.out"
    lines = curve.read_text().splitlines(keepends=True)
    columns = lines[0].split()[1:]
    expected = lines[-1].split()
    assert all(math.isfinite(float(value)) for value in expected)

    saved = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
    saved["training_metrics"]["tasks"]["a"][1].popitem()
    torch.save(saved, "partial.pt")
    with pytest.raises(ValueError, match="training_metrics"):
        TrainingSource.load(restart_model="partial.pt")

    # Disabled reporting produces no pending sums or validation cursors.
    silent = deepcopy(config)
    silent["training"].update(disp_training=False, save_dir="silent")
    Trainer(silent).run()
    for checkpoint in ("model.ckpt-2.pt", "silent/model.ckpt-2.pt"):
        curve.write_text("".join(lines[:-1]))
        config["training"]["save_dir"] = (
            f"replay-{Path(checkpoint).parent.name or 'initial'}"
        )
        source = TrainingSource.load(restart_model=checkpoint)
        resumed = Trainer(*resolve_training(deepcopy(config), source))
        assert resumed.start_step == 2
        resumed.run()
        rows = [
            line.split()
            for line in curve.read_text().splitlines()
            if not line.startswith("#")
        ]
        assert [int(row[0]) for row in rows] == [1, 3]
        for name, actual, value in zip(columns, rows[-1], expected, strict=True):
            if checkpoint.startswith("silent/") and name.endswith("_trn_a"):
                assert math.isnan(float(actual))
            elif checkpoint.startswith("silent/") and "_val_" in name:
                assert math.isfinite(float(actual))
            else:
                assert actual == value, name


def test_tasks_have_independent_counts_and_stable_columns() -> None:
    accumulator = TrainingMetricAccumulator(
        {
            "energy": {"rmse_f": Diagnostic("atom"), "rmse": Diagnostic("step")},
            "property": {"mae": Diagnostic("frame")},
        }
    )
    assert list(accumulator.result("energy")) == ["rmse_f", "rmse"]
    mae_value, mae_count = accumulator.result("property")["mae"]
    assert math.isnan(mae_value) and mae_count == 0.0
    accumulator.add("energy", {"rmse": 1.0, "rmse_f": 2.0})
    accumulator.add("energy", {"rmse": 3.0, "rmse_f": 8.0})
    accumulator.add("property", {"mae": 7.0})
    assert accumulator.result("energy") == {"rmse": (2.0, 2.0), "rmse_f": (5.0, 2.0)}
    assert accumulator.result("property") == {"mae": (7.0, 1.0)}
    assert accumulator.count("energy") == 2
    assert accumulator.count("property") == 1

    accumulator.reset()
    assert accumulator.count("energy") == 0
    assert accumulator.count("property") == 0
    reset = accumulator.result("energy")
    assert list(reset) == ["rmse_f", "rmse"]
    assert all(math.isnan(value) and count == 0.0 for value, count in reset.values())
    accumulator.add("energy", {"rmse": 9.0, "rmse_f": 4.0})
    assert accumulator.result("energy") == {"rmse": (9.0, 1.0), "rmse_f": (4.0, 1.0)}


def test_resume_display_preserves_comparable_tasks() -> None:
    """A relative force residual cannot continue a window measured in eV/Å."""
    physical = EnergyLoss(1.0).training_metrics
    relative = EnergyLoss(1.0, relative_f=0.5).training_metrics
    component = EnergyLoss(1.0, loss_func="mae").training_metrics
    norm = EnergyLoss(1.0, loss_func="mae", f_use_norm=True).training_metrics
    previous = TrainingMetricAccumulator({"a": physical, "b": physical, "c": component})
    for task in ("a", "b"):
        previous.add(task, {"rmse_f": 2.0})
    previous.add("c", {"mae_f": 7 / 3})
    current = TrainingMetricAccumulator({"a": relative, "b": physical, "c": norm})
    saved = previous.state_dict()
    current.load_state_dict(saved, device="cpu")
    current.add("c", {"mae_f": 5.0})
    assert current.result("c")["mae_f"] == (5.0, 1.0)
    assert current.count("a") == 0
    assert current.result("b")["rmse_f"] == (2.0, 1.0)

    resized = TrainingMetricAccumulator({"b": physical}, world_size=2)
    resized.load_state_dict(saved, device="cpu")
    assert resized.count("b") == 0

    linear = TrainingMetricAccumulator({"x": {"err": Diagnostic("atom", ("force",))}})
    linear.add("x", {"err": 2.0})
    quadratic = TrainingMetricAccumulator(
        {"x": {"err": Diagnostic("atom", ("force",), reduction="rms")}}
    )
    quadratic.load_state_dict(linear.state_dict(), device="cpu")
    assert quadratic.count("x") == 0


def test_resume_display_compares_only_active_penalties() -> None:
    """Preserve compatible windows even when another task changes its objective."""

    def fields(mode: str, beta: float, width: int) -> dict:
        options = {
            "starter_learning_rate": 1.0,
            "start_pref_e": 0.0,
            "limit_pref_e": 0.0,
            "start_pref_f": 0.0,
            "limit_pref_f": 0.0,
            "loss_func": mode,
        }
        return {
            "full": EnergyLoss(**options, start_pref_h=1).training_metrics,
            "projected": EnergyLoss(
                **options, start_pref_h=1, hvp={"num_probes": 2}
            ).training_metrics,
            "generalized": EnergyLoss(
                **options, start_pref_gf=1, numb_generalized_coord=width
            ).training_metrics,
            "molecule": UniMolLoss(beta=beta).training_metrics,
        }

    previous = fields("mse", 1.0, 1)
    saved = TrainingMetricAccumulator(previous)
    for key, values in previous.items():
        saved.add(key, dict.fromkeys(values, 2.0))
    same = TrainingMetricAccumulator(previous)
    same.load_state_dict(saved.state_dict(), device="cpu")
    assert all(same.count(task) == 1 for task in previous)
    changed = TrainingMetricAccumulator(fields("mae", 0.0, 2))
    changed.load_state_dict(saved.state_dict(), device="cpu")
    for task in previous:
        assert changed.count(task) == int(task == "projected"), task


def test_accumulation_does_not_alias_or_modify_backend_buffers() -> None:
    accumulator = TrainingMetricAccumulator({"task": {"rmse": Diagnostic("step")}})
    value = np.array(2.0, dtype=np.float32)
    accumulator.add("task", {"rmse": value})
    value[...] = 6.0
    accumulator.add("task", {"rmse": value})
    assert value == 6.0
    assert accumulator.result("task") == {"rmse": (4.0, 2.0)}


@pytest.mark.parametrize("metrics", [{}, {"rmse": float("nan")}])
def test_missing_and_nan_metrics_are_not_silently_zeroed(metrics: dict) -> None:
    accumulator = TrainingMetricAccumulator({"task": {"rmse": Diagnostic("step")}})
    accumulator.add("task", {"rmse": 1.0})
    accumulator.add("task", metrics)
    value, count = accumulator.result("task")["rmse"]
    assert math.isnan(value) and count == 2.0
    assert accumulator.count("task") == 2


def test_unknown_metric_does_not_partially_update_the_window() -> None:
    accumulator = TrainingMetricAccumulator({"task": {"rmse": Diagnostic("step")}})
    with pytest.raises(ValueError, match=r"Undeclared display metrics.*mae"):
        accumulator.add("task", {"rmse": 1.0, "mae": 2.0})
    assert accumulator.count("task") == 0
    accumulator.add("task", {"rmse": 3.0})
    assert accumulator.result("task") == {"rmse": (3.0, 1.0)}


def test_interval_average_counts_labeled_steps_per_metric() -> None:
    loss = EnergyLoss(
        1.0,
        start_pref_e=0,
        limit_pref_e=0,
        start_pref_f=1,
        start_pref_pf=1,
        start_pref_v=1,
    )
    metrics = TrainingMetricAccumulator({"task": loss.training_metrics})
    for residual, forces, weights, mask in (
        (0.0, [True, False], [False, True], [True, True]),
        (1.0, [True, True, True], [True, True, True], [True] * 3),
        (0.0, [True, False], [True, True], [False, True]),
    ):
        n = len(mask)
        pred = {
            "force": np.full((n, 1, 3), residual),
            "virial": np.zeros((n, 9)),
            "mask": np.array(mask)[:, None],
        }
        labels = {
            "force": np.zeros_like(pred["force"]),
            "find_force": np.array(forces),
            "atom_pref": np.full((n, 1, 3), 3.0),
            "find_atom_pref": np.array(weights),
            "virial": np.full((n, 9), np.nan),
            "find_virial": False,
        }
        report = BatchMetrics(np.zeros((n, 1), dtype=int), per_step=True)
        _, values = loss(1.0, 1, pred, labels, report=report)
        metrics.add("task", values, available=report.available)

    result = metrics.result("task")
    assert result["rmse"] == (1.0, 2.0)
    assert result["rmse_f"] == (0.5, 2.0)
    assert result["rmse_pf"] == pytest.approx((math.sqrt(3), 1.0))
    assert math.isnan(result["rmse_v"][0]) and result["rmse_v"][1] == 0.0

    metrics.add(
        "task",
        {"rmse_f": math.inf, "rmse_pf": math.nan, "rmse_v": math.nan},
        available={"rmse": True, "rmse_f": True, "rmse_pf": True, "rmse_v": False},
    )
    broken = metrics.result("task")
    assert broken["rmse_f"] == (math.inf, 3.0)
    assert math.isnan(broken["rmse_pf"][0]) and broken["rmse_pf"][1] == 2.0
    assert math.isnan(broken["rmse_v"][0]) and broken["rmse_v"][1] == 0.0


def test_display_averages_steps_independently_of_reduction() -> None:
    fields = {
        "total_obj": Diagnostic("objective", reduction="rms"),
        "energy_rms": Diagnostic("populated", ("energy",), reduction="rms"),
        "rmse_linear": Diagnostic("atom", ("force",), reduction="mean"),
    }
    # Per-step training windows retain linear step averaging even for RMS diagnostics.
    training = TrainingMetricAccumulator({"task": fields})
    training.add("task", {"total_obj": 1.0, "energy_rms": 1.0, "rmse_linear": 1.0})
    training.add("task", {"total_obj": 3.0, "energy_rms": 3.0, "rmse_linear": 5.0})
    assert training.result("task") == {
        "total_obj": (2.0, 2.0),
        "energy_rms": (2.0, 2.0),
        "rmse_linear": (3.0, 2.0),
    }

    # Single-step formatting preserves declared column order and unobserved counts.
    available = {"total_obj": True, "energy_rms": True, "rmse_linear": False}
    single = step_metrics(
        fields,
        {"total_obj": 1.0, "energy_rms": 2.0, "rmse_linear": math.nan},
        available=available,
    )
    assert list(single) == ["total_obj", "energy_rms", "rmse_linear"]
    assert single["total_obj"] == (1.0, 1.0)
    assert single["energy_rms"] == (2.0, 1.0)
    assert math.isnan(single["rmse_linear"][0]) and single["rmse_linear"][1] == 0.0


@pytest.mark.parametrize("average", [False, True])
def test_skipped_display_step(
    tmp_path: Path, training_config: dict[str, Any], average: bool
) -> None:
    """Only applied steps contribute, while validation keeps its own clock."""
    training_config["training"].update(
        numb_steps=6, disp_freq=3, disp_avg=average, save_freq=2
    )
    trainer = Trainer(training_config)
    events = []

    def train_step(task: TrainingTask, step: int) -> TrainStepResult:
        return TrainStepResult(
            task.key,
            step,
            learning_rate=1e-3,
            train_results=dict.fromkeys(task.loss.training_metrics, 3.0)
            if step == 1
            else None,
            step_applied=step == 1,
        )

    finish = trainer._finish_step

    def finish_step(step: int) -> None:
        events.append(("finish", step))
        finish(step)

    with (
        patch.object(trainer, "train_step", side_effect=train_step) as steps,
        patch.object(
            trainer,
            "evaluate_validation",
            side_effect=[{"rmse": (i, 1.0)} for i in (1, 2, 3)],
        ),
        patch.object(trainer, "_finish_step", side_effect=finish_step),
        patch.object(
            trainer, "save_checkpoint", side_effect=lambda i: events.append(("save", i))
        ),
    ):
        trainer.run()

    rows = [
        line.split()
        for line in (tmp_path / "lcurve.out").read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [float(row[1]) for row in rows] == [1.0, 2.0, 3.0]
    assert steps.call_count == 6
    assert events == [
        ("finish", 1),
        ("finish", 2),
        ("save", 2),
        ("finish", 3),
        ("finish", 4),
        ("save", 4),
        ("finish", 5),
        ("finish", 6),
        ("save", 6),
    ]
    first, middle, last = (float(row[2]) for row in rows)
    assert math.isnan(first) and math.isnan(last)
    assert middle == 3.0 if average else math.isnan(middle)


@pytest.mark.parametrize(
    ("average", "validation_failure"),
    [(False, None), (True, None), (True, math.inf), (True, math.nan)],
)
def test_display_checks_only_observed_metrics(
    training_config: dict[str, Any], average: bool, validation_failure: float | None
) -> None:
    """A skipped update exempts only its training metrics, even with silent logs."""
    training_config["training"].update(numb_steps=3, disp_freq=1, disp_avg=average)
    failure = (
        "Infinity detected"
        if validation_failure is not None and math.isinf(validation_failure)
        else "NaN detected"
    )
    trainer = Trainer(training_config)
    skipped = TrainStepResult("Default", 0, 1e-3, step_applied=False)
    if validation_failure is not None:
        second = TrainStepResult("Default", 1, 1e-3, step_applied=False)
        trainer.evaluate_validation = Mock(
            side_effect=[
                {"rmse": (0.0, 1.0)},
                {"mae": (validation_failure, 1.0)},
            ]
        )
    else:
        metrics = dict.fromkeys(trainer.tasks["Default"].loss.training_metrics, 0.0)
        metrics["rmse_f"] = math.nan
        second = TrainStepResult("Default", 1, 1e-3, train_results=metrics)
    trainer.train_step = Mock(side_effect=[skipped, second])
    with (
        patch.object(trainer.lcurve_writer, "log_results"),
        pytest.raises(RuntimeError, match=failure),
    ):
        trainer.run()
    assert trainer.train_step.call_count == 2


def test_multitask_display_preserves_shared_training_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation uses a shared reader without moving either training cursor."""
    monkeypatch.chdir(tmp_path)
    _write_directory(tmp_path / "data")
    config = restart_config(tmp_path / "data", mode="directory")
    config["training"].update(numb_steps=1, disp_avg=False)
    trainer = Trainer(config)
    active = trainer.tasks["first"]
    active.validation_data = active.training_data
    result = trainer.train_step(active, 0)
    before = collect_training_data_progress(training_readers(trainer.tasks))
    try:
        train, valid = trainer.collect_display_results(result)
        assert before == collect_training_data_progress(training_readers(trainer.tasks))
        assert train["first"]["rmse"] == float(result.display_metrics()["rmse"])
        assert math.isnan(train["second"]["rmse"])
        assert all(math.isfinite(values["rmse"]) for values in valid.values())
    finally:
        trainer.close()
