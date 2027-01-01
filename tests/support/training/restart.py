# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from unittest.mock import (
    patch,
)

import torch

from deepmd.train.sampling.delivery.batch import (
    Batch,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)


def _snapshot_update(trainer: Trainer, result: TrainStepResult) -> dict:
    """Match each rank's gradients and optimizer slots by model parameter name."""
    assert result.step_applied
    model = trainer.wrapper
    parameters = dict(model.named_parameters())
    return {
        "learning_rate": result.learning_rate,
        "weights": {
            name: value.detach().clone()
            for name, value in (parameters | dict(model.named_buffers())).items()
        },
        "gradients": {
            name: value.grad.detach().clone()
            for name, value in parameters.items()
            if value.grad is not None
        },
        "optimizer": {
            name: deepcopy(trainer.optimizer.state[value])
            for name, value in parameters.items()
            if value in trainer.optimizer.state
        },
        "ema": trainer.model_ema.state_dict()
        if trainer.model_ema is not None
        else None,
    }


def _record_training(
    trainer: Trainer,
    *,
    data_rng_draws: int = 0,
    snapshot: Callable[[Trainer, TrainStepResult], dict] | None = None,
) -> list:
    """Record optimizer batches and optional updates, excluding diagnostic reads."""
    records = []
    next_batch = trainer.next_batch
    train_step = trainer.train_step

    def record_data(is_train: bool = True, task_key: str = "Default") -> Batch:
        batch = next_batch(is_train=is_train, task_key=task_key)
        if is_train:
            if data_rng_draws:
                sampling_rng.random(data_rng_draws)
            fields = tuple(
                {
                    key: value.detach().to("cpu", copy=True)
                    if torch.is_tensor(value)
                    else value
                    for key, value in group.items()
                }
                for group in batch
            )
            records.append((task_key, fields))
        return batch

    def record_step(task: TrainingTask, step: int) -> TrainStepResult:
        with patch.object(trainer, "next_batch", record_data):
            result = train_step(task, step)
        if snapshot is not None:
            records[-1] += (snapshot(trainer, result),)
        return result

    with patch.object(trainer, "train_step", record_step):
        trainer.run()
    return records


def _assert_records_equal(expected: list, actual: list) -> None:
    assert expected and len(expected) == len(actual)
    for left, right in zip(expected, actual, strict=True):
        assert left[0] == right[0]
        torch.testing.assert_close(left[1:], right[1:], rtol=0, atol=0)
