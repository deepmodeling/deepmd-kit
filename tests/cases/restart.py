# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small systems and batch records for local and distributed continuation tests."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.train.batches import (
    Batch,
)
from deepmd.train.reporting.curve import (
    TrainStepResult,
)
from deepmd.train.run import (
    Trainer,
)
from deepmd.train.tasks import (
    TrainingTask,
)
from deepmd.utils import random as dp_random
from deepmd.utils.argcheck import (
    normalize,
)


def _write_directory(path: Path) -> None:
    path.mkdir()
    np.savetxt(path / "type.raw", [0, 1, 1], fmt="%d")
    (path / "type_map.raw").write_text("O H\n")
    rng = np.random.RandomState(24)
    for index in range(2):
        target = path / f"set.{index:03d}"
        target.mkdir()
        np.save(target / "coord.npy", rng.uniform(0.5, 2.5, (2, 9)))
        np.save(target / "box.npy", np.tile(np.eye(3).reshape(1, 9) * 8, (2, 1)))
        np.save(target / "energy.npy", np.arange(index * 2, index * 2 + 2) * 0.01)
        np.save(target / "force.npy", rng.normal(size=(2, 9)) * 0.01)


def _write_lmdb(path: Path, *, mixed: bool, periodic: bool = True) -> None:
    def encode(array: np.ndarray) -> dict:
        return {
            "nd": None,
            "type": str(array.dtype),
            "kind": "",
            "shape": list(array.shape),
            "data": array.tobytes(),
        }

    nlocs = [3, 4, 3, 4, 3, 4] if mixed else [3] * 4
    rng = np.random.RandomState(24)
    with lmdb.open(str(path), map_size=10 * 1024 * 1024) as env:
        with env.begin(write=True) as txn:
            txn.put(
                b"__metadata__",
                msgpack.packb(
                    {
                        "nframes": len(nlocs),
                        "frame_idx_fmt": "012d",
                        "frame_nlocs": nlocs,
                        "type_map": ["O", "H"],
                        "system_info": {"natoms": [1, 2], "nframes": len(nlocs)},
                    },
                    use_bin_type=True,
                ),
            )
            for index, nloc in enumerate(nlocs):
                frame = {
                    "atom_numbs": [1, nloc - 1],
                    "atom_names": ["O", "H"],
                    "atom_types": encode(np.array([0] + [1] * (nloc - 1))),
                    "orig": encode(np.zeros(3)),
                    "coords": encode(rng.uniform(0.5, 2.5, (nloc, 3))),
                    "energies": encode(np.array(index * 0.01)),
                    "forces": encode(rng.normal(size=(nloc, 3)) * 0.01),
                }
                if periodic:
                    frame["cells"] = encode(np.eye(3) * 8)
                if mixed:
                    frame["virials"] = encode(np.eye(3) * 0.05)
                    frame["hessian"] = encode(
                        np.eye(nloc * 3, dtype=np.float32).ravel()
                    )
                txn.put(
                    f"{index:012d}".encode(),
                    msgpack.packb(frame, use_bin_type=True),
                )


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
    return normalize(update_deepmd_input(config, warning=False), multi_task=multitask)


def _record_training(trainer: Trainer, *, data_rng_draws: int = 0) -> list:
    """Record real optimizer inputs, excluding diagnostic reads of the data."""
    records = []
    get_data = trainer.get_data
    train_step = trainer.train_step
    in_train_step = False

    def record_data(is_train: bool = True, task_key: str = "Default") -> Batch:
        batch = get_data(is_train=is_train, task_key=task_key)
        if is_train and in_train_step:
            inputs, labels = batch
            if data_rng_draws:
                dp_random.random(data_rng_draws)
            records.append(
                (
                    task_key,
                    {
                        key: value.detach().cpu().clone()
                        for key, value in (
                            inputs | {"hvp_probe": labels.get("hvp_probe")}
                        ).items()
                        if torch.is_tensor(value)
                    },
                    labels["energy"].detach().cpu().clone(),
                )
            )
        return batch

    def record_step(task: TrainingTask, step: int) -> TrainStepResult:
        nonlocal in_train_step
        in_train_step = True
        try:
            return train_step(task, step)
        finally:
            in_train_step = False

    trainer.get_data = record_data
    trainer.train_step = record_step
    trainer.run()
    return records


def _assert_records_equal(expected: list, actual: list) -> None:
    assert len(expected) == len(actual)
    for (task, inputs, energy), (other_task, other_inputs, other_energy) in zip(
        expected, actual, strict=True
    ):
        assert task == other_task
        assert inputs.keys() == other_inputs.keys()
        for key, value in inputs.items():
            torch.testing.assert_close(value, other_inputs[key], rtol=0, atol=0)
        torch.testing.assert_close(energy, other_energy, rtol=0, atol=0)
