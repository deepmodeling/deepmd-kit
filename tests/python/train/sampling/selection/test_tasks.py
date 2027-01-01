# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task-stream parity and checkpoint layout without distributed collectives."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.options.training import (
    task_sampling_mode,
)
from deepmd.train.progress.sampling import (
    make_task_rng,
    restore_task_rng,
    task_rng_checkpoint,
    task_rng_rank_state,
    validate_task_rng_checkpoint,
)
from deepmd.train.sampling.plan.tasks import (
    bind_task_selection,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from tests.cases.training.restart import (
    _config,
    _write_directory,
    _write_lmdb,
)


@pytest.mark.parametrize(
    ("sampling", "seed", "rank", "task_seed"),
    [
        ("synchronized", 0, 1, 0),
        ("independent", 19, 0, [19, 0]),
        ("independent", 2**40 + 19, 7, [19, 7]),
    ],
)
def test_shared_selection_preserves_existing_sequence(
    sampling: str, seed: int, rank: int, task_seed: int | list[int]
) -> None:
    """Task draws and RNG state must match the rank-specific seed convention."""
    reference = np.random.default_rng(task_seed)
    actual = make_task_rng(sampling, seed, rank)
    keys = ["first", "inactive", "second", "third"]
    tasks = {key: TrainingTask(key, None, EnergyLoss(1.0)) for key in keys}
    probabilities = np.array([0.7, 0.0, 0.2, 0.1])
    select = bind_task_selection(tasks, probabilities, actual)
    expected = reference.choice(keys, size=128, p=probabilities)
    assert [select().key for _ in expected] == expected.tolist()
    assert actual.bit_generator.state == reference.bit_generator.state


def test_task_selection_validates_checkpoint_intervals() -> None:
    tasks = {key: TrainingTask(key, None, EnergyLoss(1.0)) for key in ("a", "b")}
    rng = make_task_rng("synchronized", 17, 0)
    weights = np.array([0.25, 0.75])
    with pytest.raises(ValueError, match="task order"):
        bind_task_selection(tasks, weights, rng, saved={"b": 0.75, "a": 0.25})
    with pytest.raises(ValueError, match="Task probabilities"):
        bind_task_selection(tasks, weights, rng, saved={"a": 0.75, "b": 0.25})


def test_single_task_does_not_consume_task_rng() -> None:
    assert task_sampling_mode({}, 1) == "synchronized"
    rng = make_task_rng("synchronized", 19, 0)
    before = deepcopy(rng.bit_generator.state)
    task = TrainingTask("Default", None, EnergyLoss(1.0))
    select = bind_task_selection({task.key: task}, None, rng)
    for _ in range(10):
        assert select() is task
    assert rng.bit_generator.state == before


@pytest.mark.parametrize(
    ("sampling", "seed", "world_size"),
    [("synchronized", 19, 1), ("synchronized", None, 2), ("independent", 19, 2)],
)
def test_task_rng_checkpoint_roundtrip(
    sampling: str, seed: int | None, world_size: int
) -> None:
    seeds = [
        seed + rank if sampling == "independent" and seed is not None else seed
        for rank in range(world_size)
    ]
    generators = [
        make_task_rng(sampling, local_seed, rank)
        for rank, local_seed in enumerate(seeds)
    ]
    for rng in generators:
        rng.random(13)
    ranks = [
        task_rng_rank_state(sampling, seeds[rank], rng)
        for rank, rng in enumerate(generators)
    ]
    progress = task_rng_checkpoint(sampling, generators[0], ranks)
    assert [record["configured_seed"] for record in progress["ranks"]] == seeds
    if sampling == "synchronized":
        # Synchronized checkpoints store one shared task RNG.
        shared = {
            "version": 2,
            "task_sampling": "synchronized",
            "world_size": world_size,
            "task_rng": generators[0].bit_generator.state,
            "ranks": ranks,
        }
        assert progress == shared
    else:
        assert progress["version"] == 2
        assert progress["task_sampling"] == "independent"
        assert "task_rng" not in progress
    assert validate_task_rng_checkpoint(progress, sampling=sampling, reset=False) == (
        world_size,
        ranks,
    )
    for rank in range(world_size):
        restored = restore_task_rng(
            progress, seed=seeds[rank], rank=rank, restart_streams=False
        )
        reference = generators[rank] if sampling == "independent" else generators[0]
        # Do not advance a synchronized reference before the next rank compares.
        expected = np.random.default_rng()
        expected.bit_generator.state = reference.bit_generator.state
        np.testing.assert_array_equal(restored.random(100), expected.random(100))


@pytest.mark.parametrize(
    "changed,reason",
    [
        ({"version": 3}, "version or sampling mode"),
        ({"version": True}, "version or sampling mode"),
        ({"task_sampling": "unknown"}, "version or sampling mode"),
        ({"world_size": 3}, "every rank"),
        ({"world_size": 0}, "world size"),
        ({"world_size": True}, "world size"),
        ({"world_size": 2.0}, "world size"),
        ({"ranks": {}}, "every rank"),
        ({"ranks": [None, None]}, "rank states"),
    ],
)
def test_invalid_rank_records_are_rejected(changed: dict, reason: str) -> None:
    progress = {
        "version": 1,
        "task_sampling": "synchronized",
        "world_size": 2,
        "ranks": [{}, {}],
    }
    for reset in (True, False):
        with pytest.raises(ValueError, match=reason):
            validate_task_rng_checkpoint(
                progress | changed, sampling="synchronized", reset=reset
            )


@pytest.mark.parametrize("saved_mode", ["synchronized", "independent"])
def test_task_sampling_mode_change_requires_reset(saved_mode: str) -> None:
    """A restart cannot silently switch the meaning of its saved task stream."""
    sampling = "independent" if saved_mode == "synchronized" else "synchronized"
    progress = {
        "version": 1,
        "task_sampling": saved_mode,
        "world_size": 1,
        "ranks": [{}],
    }
    with pytest.raises(ValueError, match="Task sampling changed"):
        validate_task_rng_checkpoint(progress, sampling=sampling, reset=False)
    assert validate_task_rng_checkpoint(progress, sampling=sampling, reset=True) == (
        1,
        [{}],
    )


@pytest.mark.parametrize(
    ("sampling", "multitask"), [("synchronized", False), ("independent", True)]
)
def test_explicit_task_sampling_requires_multiple_models(
    tmp_path: Path, sampling: str, multitask: bool
) -> None:
    """Reject normal single-task and one-entry model_dict, including direct calls."""
    config = _config(tmp_path / "missing-data", mode="directory", multitask=multitask)
    if multitask:
        config["model"]["model_dict"].pop("second")
        config["training"]["data_dict"].pop("second")
        config["training"]["model_prob"].pop("second")
        config["loss_dict"].pop("second")
    config["training"]["task_sampling"] = sampling
    with pytest.raises((ValueError, RuntimeError), match="at least two tasks"):
        Trainer(deepcopy(config))


@pytest.mark.parametrize("invalid", [{}, {"task_rng": {"bit_generator": "PCG64"}}])
def test_independent_restart_requires_every_rank_rng(invalid: dict) -> None:
    rng = np.random.default_rng(19).bit_generator.state
    ranks = [{"task_rng": rng}, invalid]
    progress = {
        "version": 1,
        "task_sampling": "independent",
        "configured_seed": 19,
        "world_size": 2,
        "task_rng": rng,
        "ranks": ranks,
    }
    for rank in range(2):
        with pytest.raises(ValueError, match="RNG state"):
            restore_task_rng(progress, seed=19, rank=rank, restart_streams=False)


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("mode", ["directory", "lmdb"])
def test_task_sampling_does_not_change_within_task_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / ("data" if mode == "directory" else "data.lmdb")
    if mode == "directory":
        _write_directory(path)
    else:
        _write_lmdb(path, mixed=False)
    records = []
    for sampling, draws in (
        ("synchronized", 0),
        ("synchronized", 17),
        ("independent", 17),
    ):
        trainer = Trainer(_config(path, mode=mode, task_sampling=sampling))
        batches = []
        try:
            for _ in range(5):
                # Task draws must not perturb the task-local data streams.
                for _ in range(draws):
                    trainer.select_task()
                for key in trainer.tasks:
                    inputs, labels = trainer.next_batch(task_key=key)
                    batches.append((inputs["coord"].clone(), labels["energy"].clone()))
        finally:
            trainer.close()
        records.append(batches)
    for sampled in records[1:]:
        torch.testing.assert_close(sampled, records[0], rtol=0, atol=0)
