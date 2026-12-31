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
from deepmd.train.run import (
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
    write_lmdb,
)
from .lmdb_training import (
    _encode_array,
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
                "atom_types": _encode_array(np.array([0] + [1] * (nloc - 1))),
                "orig": _encode_array(np.zeros(3)),
                "coords": _encode_array(rng.uniform(0.5, 2.5, (nloc, 3))),
                "energies": _encode_array(np.array(index * 0.01)),
                "forces": _encode_array(rng.normal(size=(nloc, 3)) * 0.01),
            }
            if periodic:
                frame["cells"] = _encode_array(np.eye(3) * 8)
            if mixed:
                frame["virials"] = _encode_array(np.eye(3) * 0.05)
                frame["hessian"] = _encode_array(
                    np.eye(nloc * 3, dtype=np.float32).ravel()
                )
            yield frame

    write_lmdb(path, metadata, frames())


def _config(
    path: str | Path,
    *,
    mode: str,
    multitask: bool = True,
    task_sampling: str | None = None,
) -> dict:
    descriptor = {
        "type": "se_e2_a",
        "sel": [4, 4],
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 2,
        "seed": 1,
    }
    if mode == "ragged":
        descriptor.update(type="dpa1", sel=8, attn_layer=0)
    model = {
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": {"neuron": [4], "seed": 1},
        "data_stat_nbatch": 1,
    }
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
        config.update(model=model, loss=loss)
        training.update(task_data)
    return resolve_training(config)[0]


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
