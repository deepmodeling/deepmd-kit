# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small systems and batch records for local and distributed continuation tests."""

from collections.abc import (
    Callable,
    Iterator,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from unittest.mock import (
    patch,
)

import numpy as np
import torch

from deepmd import (
    sampling_rng,
)
from deepmd.train.batches import (
    Batch,
)
from deepmd.train.loop import (
    Trainer,
    TrainStepResult,
)
from deepmd.train.tasks import (
    TrainingTask,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ..data.columns import (
    write_system,
)
from ..data.lmdb import (
    training_array,
    write_lmdb,
)
from ..models.dpa4c import (
    water_model,
)


def _write_directory(path: Path, *, group: str = "") -> None:
    rng = np.random.RandomState(24)
    sets = [
        {
            "coord": rng.uniform(0.5, 2.5, (2, 9)),
            "box": np.tile(np.eye(3).reshape(1, 9) * 8, (2, 1)),
            "energy": np.arange(index * 2, index * 2 + 2) * 0.01,
            "force": rng.normal(size=(2, 9)) * 0.01,
        }
        for index in range(2)
    ]
    write_system(path, np.array([0, 1, 1]), sets, type_map=["O", "H"], group=group)


def _write_lmdb(
    path: Path, *, mixed: bool, periodic: bool = True, seed: int = 24
) -> None:
    """Use a distinct seed per shard so equal frame indices identify different data."""
    nlocs = [3, 4, 3, 4, 3, 4] if mixed else [3] * 4
    metadata = {
        "nframes": len(nlocs),
        "frame_idx_fmt": "012d",
        "frame_nlocs": nlocs,
        "type_map": ["O", "H"],
        "system_info": {"natoms": [1, 2], "nframes": len(nlocs)},
    }

    def frames() -> Iterator[dict]:
        rng = np.random.RandomState(seed)
        for index, nloc in enumerate(nlocs):
            frame = {
                "atom_numbs": [1, nloc - 1],
                "atom_names": ["O", "H"],
                "atom_types": training_array(np.array([0] + [1] * (nloc - 1))),
                "orig": training_array(np.zeros(3)),
                "coords": training_array(rng.uniform(0.5, 2.5, (nloc, 3))),
                "energies": training_array(np.array(index * 0.01)),
                "forces": training_array(rng.normal(size=(nloc, 3)) * 0.01),
            }
            if periodic:
                frame["cells"] = training_array(np.eye(3) * 8)
            if mixed:
                frame["virials"] = training_array(np.eye(3) * 0.05)
                # Each pair contributes a harmonic spring with frame-specific stiffness.
                springs = (nloc * np.eye(nloc) - 1) * (index + 1) * 0.01
                hessian = np.kron(springs, np.eye(3)).astype(np.float32)
                frame["hessian"] = training_array(hessian.ravel())
            yield frame

    write_lmdb(path, metadata, frames())


def _config(
    path: str | Path,
    *,
    mode: str,
    multitask: bool = True,
    task_sampling: str | None = None,
    model: dict | None = None,
) -> dict:
    if model is None:
        model = water_model(precision="float64")
    loss = {
        "type": "ener",
        "start_pref_e": 1,
        "limit_pref_e": 1,
        "start_pref_f": 1,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0,
    }
    dataset = {
        "systems": [str(path)] if mode == "directory" else str(path),
        "batch_size": "mix:7" if mode == "ragged" else 1,
    }
    task_data = {
        "training_data": deepcopy(dataset),
        "validation_data": {**dataset, "numb_btch": 2},
    }
    training = {
        "numb_steps": 10,
        "seed": 19,
        "disp_freq": 3,
        "save_freq": 5,
    }
    if task_sampling is not None:
        training["task_sampling"] = task_sampling
    config = {
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-3,
            "stop_lr": 1e-5,
            "decay_steps": 5,
        },
        "training": training,
    }
    if multitask:
        keys = ["first", "second"]
        config["model"] = {"model_dict": {key: deepcopy(model) for key in keys}}
        config["loss_dict"] = {key: deepcopy(loss) for key in keys}
        training["data_dict"] = {key: deepcopy(task_data) for key in keys}
        training["model_prob"] = {"first": 0.5, "second": 0.5}
    else:
        config.update(model=deepcopy(model), loss=loss)
        training.update(task_data)
    return resolve_training(config)[0]


def _snapshot_update(trainer: Trainer, result: TrainStepResult) -> dict:
    """Match each rank's gradients and optimizer slots by model parameter name."""
    assert result.step_applied
    model = trainer._unwrapped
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
