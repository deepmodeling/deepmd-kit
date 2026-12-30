# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rank-local task selection, training cursors and metric reduction on Gloo."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepmd.data import random as dp_random
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.train.batches import (
    Batch,
)
from deepmd.train.tasks import (
    training_readers,
)
from deepmd.train.workflow import (
    get_trainer,
)

from ...cases.training.restart import (
    _assert_records_equal,
    _config,
    _record_training,
    _write_directory,
    _write_lmdb,
)

pytestmark = [
    pytest.mark.cpu_ci,
    pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo"),
]


def _check_task_draws(config: dict, sampling: str) -> None:
    """Check asymmetric draws on each rank before recording an uninterrupted run."""
    probability = 0.9 if sampling == "synchronized" else 0.1
    script = deepcopy(config)
    script["training"].update(
        seed=None, model_prob={"first": probability, "second": 1 - probability}
    )
    trainer = get_trainer(script)
    try:
        choices = [trainer.select_task().key for _ in range(10000)]
        ranks = [None, None]
        dist.all_gather_object(ranks, choices)
        for sequence in ranks:
            # A 0.02 margin exceeds six binomial standard errors for both weights.
            assert sequence.count("first") / len(sequence) == pytest.approx(
                probability, abs=0.02
            )
        assert (ranks[0] == ranks[1]) == (sampling == "synchronized")
    finally:
        trainer._close_data_systems()


def _ddp_restart_worker(
    rank: int,
    directory: str,
    rendezvous: str,
    mode: str,
    sampling: str,
    seed: int | None,
) -> None:
    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        path = root / ("data" if mode == "directory" else "data.lmdb")
        config = _config(path, mode=mode, task_sampling=sampling)
        config["training"]["seed"] = seed
        config["training"].update(
            save_ckpt=str(root / "model.ckpt"),
            disp_file=str(root / "lcurve.out"),
        )
        _check_task_draws(config, sampling)
        dp_random.seed([rank, 19])
        trainer = get_trainer(deepcopy(config))
        readers = training_readers(trainer.tasks)
        with preserve_training_data_progress(readers):
            first = next(iter(readers.values()))
            frames = [np.asarray(first.get_batch()["coord"]).tolist() for _ in range(8)]
        ranks = [None, None]
        dist.all_gather_object(ranks, frames)
        assert ranks[0] != ranks[1]
        torch.manual_seed(17 + rank)
        expected = _record_training(trainer, data_rng_draws=rank + 1)
        expected_draw = torch.rand(8)
        dist.all_gather_object(ranks, [record[0] for record in expected])
        if sampling == "synchronized":
            assert ranks[0] == ranks[1]
        else:
            for index, sequence in enumerate(ranks):
                rng = np.random.default_rng([seed, index])
                expected_keys = rng.choice(
                    ["first", "second"], size=len(sequence), p=[0.5, 0.5]
                )
                assert sequence == expected_keys.tolist()
        dist.barrier()
        dp_random.seed([rank, 9876])
        restarted = get_trainer(
            deepcopy(config), restart_model=str(root / "model.ckpt-5.pt")
        )
        actual = _record_training(restarted, data_rng_draws=rank + 1)
        _assert_records_equal(expected[5:], actual)
        assert torch.equal(torch.rand(8), expected_draw)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("mode", "sampling", "seed"),
    [
        ("directory", "synchronized", None),
        ("lmdb", "independent", 19),
    ],
)
def test_two_rank_restart_preserves_each_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    sampling: str,
    seed: int | None,
) -> None:
    """Chief-only statistics/display do not desynchronize saved rank cursors."""
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    if mode == "directory":
        _write_directory(tmp_path / "data")
    else:
        _write_lmdb(tmp_path / "data.lmdb", mixed=False)
    mp.spawn(
        _ddp_restart_worker,
        args=(str(tmp_path), (tmp_path / "rendezvous").as_uri(), mode, sampling, seed),
        nprocs=2,
        join=True,
    )


def _ddp_event_worker(rank: int, directory: str, rendezvous: str) -> None:
    import os

    root = Path(directory)
    os.chdir(root)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        config = _config(root / "data", mode="directory", multitask=False)
        config["training"].update(
            numb_steps=2, tensorboard=True, tensorboard_log_dir="events"
        )
        trainer = get_trainer(config)
        get_data = trainer.get_data

        def read(is_train: bool = True, task_key: str = "Default") -> Batch:
            batch = get_data(is_train=is_train, task_key=task_key)
            if is_train and rank == 1:
                batch.labels["find_force"] = False
            return batch

        trainer.get_data = read
        write_event = trainer._write_train_event

        def record(task_key: str, step: int, metrics: dict, lr: float) -> None:
            write_event(task_key, step, {**metrics, "probe": 2.0 + 2 * rank}, lr)

        trainer._write_train_event = record
        trainer.run()
    finally:
        dist.destroy_process_group()


def test_tensorboard_chief_owns_event_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acc = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    monkeypatch.setenv("DEVICE", "cpu")
    _write_directory(tmp_path / "data")
    mp.spawn(
        _ddp_event_worker,
        args=(str(tmp_path), (tmp_path / "rendezvous").as_uri()),
        nprocs=2,
    )
    files = list((tmp_path / "events").glob("events.out.tfevents.*"))
    assert len(files) == 1
    log = acc.EventAccumulator(str(files[0])).Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 2]
    forces = log.Scalars("Default/train/rmse_f")
    assert len(forces) == 2 and all(
        np.isfinite(e.value) and e.value > 0 for e in forces
    )
    assert [(e.step, e.value) for e in log.Scalars("Default/train/probe")] == [
        (1, 3.0),
        (2, 3.0),
    ]
