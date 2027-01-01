# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.schedule.budget import (
    resolve_step_schedule,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)


class SamplingData:
    def __init__(self, size: int) -> None:
        self.size = size

    def get_model_sampling_size(self) -> int:
        return self.size

    epoch_shares = (1,)

    def get_epoch_batch_counts(self, world_size: int) -> list[float]:
        return [self.size / world_size]

    def __len__(self) -> int:
        return 99


def _tasks(*keys: str, batches: int | None = None) -> dict[str, TrainingTask]:
    return {
        key: TrainingTask(
            key,
            None,
            EnergyLoss(1.0),
            training_data=SamplingData(batches) if batches is not None else None,
        )
        for key in keys
    }


def test_explicit_steps_bypass_the_data() -> None:
    schedule = resolve_step_schedule(
        {"numb_steps": 7},
        multi_task=False,
        tasks=_tasks("Default"),
    )

    assert schedule.num_steps == 7
    assert schedule.model_prob is None


def test_single_task_rejects_steps_and_epochs() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_step_schedule(
            {"numb_steps": 7, "numb_epoch": 1.0},
            multi_task=False,
            tasks=_tasks("Default"),
        )


@pytest.mark.parametrize(
    ("num_epoch", "expected"),
    [(2.5, 100), (1.0 / 3.0, 14)],
)
def test_single_task_epochs_round_up(num_epoch: float, expected: int) -> None:
    schedule = resolve_step_schedule(
        {"numb_epoch": num_epoch},
        multi_task=False,
        tasks=_tasks("Default", batches=80),
        world_size=2,
    )

    assert schedule.num_steps == expected
    assert schedule.model_prob is None


def test_decimal_epoch_budget_rounds_once() -> None:
    tasks = _tasks("a", "b", batches=100)
    epochs = {"a": 0.012, "b": 0.012}
    schedule = resolve_step_schedule(
        {"num_epoch_dict": epochs}, multi_task=True, tasks=tasks
    )
    assert schedule.num_steps == 3
    np.testing.assert_array_equal(schedule.model_prob, [0.5, 0.5])
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_step_schedule(
            {"num_epoch_dict": epochs, "model_prob": {"a": 1, "b": 1}},
            multi_task=True,
            tasks=tasks,
        )
    ordinary = resolve_step_schedule(
        {"numb_epoch": 0.14}, multi_task=False, tasks=_tasks("Default", batches=100)
    )
    assert ordinary.num_steps == 14


def test_single_task_requires_a_run_length() -> None:
    with pytest.raises(ValueError, match=r"numb_steps or training\.numb_epoch"):
        resolve_step_schedule(
            {},
            multi_task=False,
            tasks=_tasks("Default"),
        )


@pytest.mark.parametrize("epochs", [0.0, np.nan, np.inf, True, [1]])
def test_single_task_rejects_invalid_epochs(epochs: object) -> None:
    with pytest.raises(
        ValueError, match=r"training\.numb_epoch must be finite and positive"
    ):
        resolve_step_schedule(
            {"numb_epoch": epochs},
            multi_task=False,
            tasks=_tasks("Default"),
        )


def test_empty_training_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive for task 'Default'"):
        resolve_step_schedule(
            {"numb_epoch": 1.0},
            multi_task=False,
            tasks=_tasks("Default", batches=0),
        )


def test_invalid_budget_scalars() -> None:
    tasks = _tasks("a", "b", batches=10)
    for steps in (True, -1, 1.5):
        with pytest.raises(ValueError, match="numb_steps"):
            resolve_step_schedule({"numb_steps": steps}, multi_task=True, tasks=tasks)
    for invalid in (False, [1], -1.0, np.nan):
        with pytest.raises(ValueError, match="num_epoch_dict"):
            resolve_step_schedule(
                {"num_epoch_dict": {"a": 1.5, "b": invalid}},
                multi_task=True,
                tasks=tasks,
            )
        with pytest.raises(ValueError, match="model_prob"):
            resolve_step_schedule(
                {"numb_steps": 0, "model_prob": {"a": 1, "b": invalid}},
                multi_task=True,
                tasks=tasks,
            )


def test_epoch_lengths_are_pinned_to_rank_zero() -> None:
    """A rank derives its run length from the broadcast value, not its own."""
    schedule = resolve_step_schedule(
        {"numb_epoch": 2.0},
        multi_task=False,
        tasks=_tasks("Default", batches=41),
        broadcast=lambda lengths: [40] * len(lengths),
    )

    assert schedule.num_steps == 80


def test_multi_task_budgets_use_epoch_lengths_from_rank_zero() -> None:
    """Task weights include both the requested epochs and each epoch's batch count."""
    schedule = resolve_step_schedule(
        {
            "num_epoch_dict": {"model_1": 1.0, "model_2": 2.0},
            "model_prob_policy": "epoch_length",
        },
        multi_task=True,
        tasks=_tasks("model_1", "model_2", batches=11),
        broadcast=lambda lengths: [40, 10],
    )
    assert schedule.num_steps == 60
    np.testing.assert_allclose(schedule.model_prob, [2 / 3, 1 / 3])


def test_multi_task_epoch_dict_rejects_explicit_steps() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_step_schedule(
            {"numb_steps": 10, "num_epoch_dict": {"model_1": 1.0}},
            multi_task=True,
            tasks=_tasks("model_1", batches=40),
        )


@pytest.mark.parametrize("model_prob", [None, {}])
def test_native_sampling_weights(model_prob: dict[str, float] | None) -> None:
    """Readers set the sampling size independently of their container length."""
    tasks = _tasks("systems", "frames", "group")
    for task, size in zip(tasks.values(), (5, 3, 1), strict=True):
        task.training_data = SamplingData(size)
    schedule = resolve_step_schedule(
        {"numb_steps": 12, "model_prob": model_prob},
        multi_task=True,
        tasks=tasks,
    )
    assert schedule.num_steps == 12
    np.testing.assert_allclose(schedule.model_prob, [5 / 9, 3 / 9, 1 / 9])


def test_multi_task_requires_a_run_length() -> None:
    with pytest.raises(ValueError, match="num_epoch_dict must be set"):
        resolve_step_schedule(
            {},
            multi_task=True,
            tasks=_tasks("model_1"),
        )


def test_fixed_step_epoch_weighting_uses_broadcast_batch_counts() -> None:
    schedule = resolve_step_schedule(
        {"numb_steps": 12, "model_prob_policy": "epoch_length"},
        multi_task=True,
        tasks=_tasks("a", "b", batches=1),
        broadcast=lambda counts: [6, 2],
    )
    assert schedule.num_steps == 12
    np.testing.assert_allclose(schedule.model_prob, [0.75, 0.25])


def test_explicit_prob_overrides_epoch_policy() -> None:
    schedule = resolve_step_schedule(
        {
            "numb_steps": 12,
            "model_prob_policy": "epoch_length",
            "model_prob": {"a": 1, "b": 3},
        },
        multi_task=True,
        tasks=_tasks("a", "b"),
    )
    np.testing.assert_allclose(schedule.model_prob, [0.25, 0.75])


@pytest.mark.parametrize("policy", ["unknown", None])
def test_invalid_fixed_step_policy(policy: str | None) -> None:
    with pytest.raises(ValueError, match="model_prob_policy"):
        resolve_step_schedule(
            {"numb_steps": 1, "model_prob_policy": policy},
            multi_task=True,
            tasks=_tasks("a", "b", batches=1),
        )


def test_step_count_overflow() -> None:
    with pytest.raises(ValueError, match="Training step count must be finite"):
        resolve_step_schedule(
            {"numb_epoch": 1e308},
            multi_task=False,
            tasks=_tasks("a", batches=2),
        )


@pytest.mark.parametrize("key", ["model_prob", "num_epoch_dict"])
def test_multitask_overflow(key: str) -> None:
    params = {key: {"a": 1e308, "b": 1e308}}
    if key == "model_prob":
        params["numb_steps"] = 10
    with pytest.raises(ValueError, match="finite"):
        resolve_step_schedule(
            params,
            multi_task=True,
            tasks=_tasks("a", "b", batches=1),
        )


def test_named_task_budget_uses_its_key() -> None:
    tasks = _tasks("water", batches=4)
    schedule = resolve_step_schedule(
        {"num_epoch_dict": {"water": 1.5}}, multi_task=True, tasks=tasks
    )
    assert schedule.num_steps == 6
    np.testing.assert_array_equal(schedule.model_prob, [1.0])
    with pytest.raises(ValueError, match=r"num_epoch_dict.*missing.*water"):
        resolve_step_schedule(
            {"num_epoch_dict": {"other": 1.5}}, multi_task=True, tasks=tasks
        )


def test_steps_and_prob_follow_epoch_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one frame per batch, both tasks have the same epoch length."""
    monkeypatch.chdir(tmp_path)
    nframes = len(np.load(Path(WATER_TRAIN) / "set.000" / "coord.npy"))
    script = _make_multitask_config(_descriptor_se_e2_a)
    del script["training"]["numb_steps"]
    del script["training"]["model_prob"]
    script["training"]["num_epoch_dict"] = {"model_1": 1.0, "model_2": 3.0}
    trainer = Trainer(*resolve_training(script))
    assert trainer.num_steps == 4 * nframes
    np.testing.assert_allclose(
        [task.probability for task in trainer.tasks.values()], [0.25, 0.75]
    )
    trainer.close()
