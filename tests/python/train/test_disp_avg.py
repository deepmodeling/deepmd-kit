# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end training metric windows and checkpoint restarts."""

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
    patch,
)

import pytest

from ...cases.paths import (
    WATER_TRAIN,
)

torch = pytest.importorskip("torch")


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
    from deepmd.train.workflow import (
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
    from deepmd.train.loop import (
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
    from deepmd.train.loop import (
        Trainer,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )
    from deepmd.train.workflow import (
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
