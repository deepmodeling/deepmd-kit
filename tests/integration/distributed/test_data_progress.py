# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rank-local task selection, training cursors and metric reduction on Gloo."""

from contextlib import (
    closing,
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
import pytest
import torch
import torch.distributed as dist

from deepmd import (
    sampling_rng,
)
from deepmd.data.progress import (
    preserve_training_data_progress,
)
from deepmd.train import (
    run,
)
from deepmd.train.batches import (
    Batch,
)
from deepmd.train.loop import (
    Trainer,
    TrainStepResult,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.tasks import (
    TrainingBindings,
    TrainingTask,
    training_readers,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.training.restart import (
    _assert_records_equal,
    _config,
    _record_training,
    _snapshot_update,
    _write_directory,
    _write_lmdb,
)
from .ddp_launcher import (
    spawn_two_ranks,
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
    trainer = Trainer(script)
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
        trainer.close()


def _ddp_restart_worker(
    rank: int,
    mode: str,
    sampling: str,
    seed: int | None,
) -> None:
    root = Path.cwd()
    path = root / ("data" if mode == "directory" else "data.lmdb")
    config = _config(path, mode=mode, task_sampling=sampling)
    config["training"]["seed"] = seed
    config["training"].update(
        save_ckpt=str(root / "model.ckpt"),
        disp_file=str(root / "lcurve.out"),
    )
    if mode == "directory":
        config["training"].update(
            numb_steps=8, change_bias_after_training=True, enable_ema=True
        )
    _check_task_draws(config, sampling)
    sampling_rng.seed([rank, 19])
    trainer = Trainer(deepcopy(config))
    readers = training_readers(trainer.tasks)
    with preserve_training_data_progress(readers):
        first = next(iter(readers.values()))
        frames = [np.asarray(first.get_batch()["coord"]).tolist() for _ in range(8)]
    ranks = [None, None]
    dist.all_gather_object(ranks, frames)
    assert ranks[0] != ranks[1]
    torch.manual_seed(17 + rank)
    with patch.object(
        trainer, "save_checkpoint", wraps=trainer.save_checkpoint
    ) as save:
        expected = _record_training(
            trainer, data_rng_draws=rank + 1, snapshot=_snapshot_update
        )
    assert len(expected) == config["training"]["numb_steps"]
    if mode == "directory":
        # Calibration and broadcast precede the single final save.
        assert [call.args[0] for call in save.call_args_list] == [5, 8]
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
    sampling_rng.seed([rank, 9876])
    config["training"]["save_dir"] = "replay"
    restarted = Trainer(
        deepcopy(config),
        TrainingBindings(source=TrainingSource.load(restart_model="model.ckpt-5.pt")),
    )
    actual = _record_training(
        restarted, data_rng_draws=rank + 1, snapshot=_snapshot_update
    )
    _assert_records_equal(expected[5:], actual)
    assert torch.equal(torch.rand(8), expected_draw)

    if mode == "directory":
        source = TrainingSource.load(restart_model="model.ckpt-5.pt")
        source.progress.data_progress["ranks"][1]["rng"] = None
        reason = "Rank 1" if rank == 0 else "data selection RNG"
        with pytest.raises(ValueError, match=reason):
            Trainer(deepcopy(config), TrainingBindings(source=source))

        single = _config(path, mode=mode, multitask=False)
        single["training"]["save_dir"] = "single"
        trainer = Trainer(single)
        message = (
            "NaN detected at batch 1"
            if rank == 0
            else "Rank 0 failed during training display"
        )
        with (
            patch.object(
                trainer, "evaluate_validation", return_value={"rmse": (float("nan"), 1)}
            ),
            pytest.raises(RuntimeError, match=message),
        ):
            trainer.run()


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
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    if mode == "directory":
        _write_directory(tmp_path / "data")
    else:
        _write_lmdb(tmp_path / "data.lmdb", mixed=False)
    spawn_two_ranks(_ddp_restart_worker, tmp_path, mode, sampling, seed, timeout=60)


def _resume_on_two_ranks(rank: int, config: dict) -> None:
    torch.manual_seed(29 + rank)
    source = TrainingSource.load(restart_model="model.ckpt-7.pt")
    previous = source.progress.data_progress["ranks"][0]
    with closing(Trainer(config, TrainingBindings(source=source))) as trainer:
        assert trainer.start_step == 7
        assert trainer.num_steps == 11
        assert [task.probability for task in trainer.tasks.values()] == [8 / 11, 3 / 11]
        assert torch.equal(torch.get_rng_state(), previous["model_rng"]["cpu"]) == (
            rank == 0
        )
        assert (
            trainer.learning_rate == source.progress.optimizer["param_groups"][0]["lr"]
        )
        _, gathered = trainer.checkpoints.collect()
        if rank == 0:
            torch.testing.assert_close(
                gathered["state"], source.progress.optimizer["state"], rtol=0, atol=0
            )
        result = trainer.run()
        assert result.batches_consumed == result.updates_applied == 11
        assert result.final_checkpoint.path == Path("two/model.ckpt-11.pt").resolve()


def test_epoch_budget_survives_optimizer_resharding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Retain an eleven-batch plan through one, two and one training ranks."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(24)
    for name, count in (("first", 8), ("second", 3)):
        frames = {
            "coord": rng.uniform(0.5, 2.5, (count, 9)),
            "box": np.tile(np.eye(3).reshape(1, 9) * 8, (count, 1)),
            "energy": np.arange(count) * 0.01,
            "force": rng.normal(size=(count, 9)) * 0.01,
        }
        write_system(
            tmp_path / name, np.array([0, 1, 1]), [frames], type_map=["O", "H"]
        )
    config = _config(tmp_path / "first", mode="directory")
    training = config["training"]
    del training["numb_steps"], training["model_prob"]
    training.update(
        num_epoch_dict={"first": 1.0, "second": 1.0},
        zero_stage=1,
        disp_training=False,
        save_freq=7,
        enable_ema=True,
    )
    training["data_dict"]["second"]["training_data"]["systems"] = [
        str(tmp_path / "second")
    ]
    initial = run(config)
    assert initial.batches_consumed == 11
    training.update(save_dir="two", save_freq=9)
    spawn_two_ranks(_resume_on_two_ranks, tmp_path, config, timeout=60)

    training["save_dir"] = "single"
    source = TrainingSource.load(restart_model="two/model.ckpt-9.pt")
    with closing(Trainer(config, TrainingBindings(source=source))) as resumed:
        assert "world size changed from 2 to 1" in caplog.text
        assert "batches may repeat" in caplog.text
        assert resumed.start_step == resumed.clock.updates_applied == 9
        torch.testing.assert_close(
            resumed.optimizer.state_dict()["state"],
            source.progress.optimizer["state"],
            rtol=0,
            atol=0,
        )
        saved_ema = source.progress.ema.copy()
        assert resumed.checkpoints.ema_validation_state == saved_ema.pop(
            "validation_state"
        )
        torch.testing.assert_close(
            resumed.model_ema.state_dict(), saved_ema, rtol=0, atol=0
        )
        for name, value in source.model_state.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(
                    resumed.wrapper.state_dict()[name].cpu(), value
                )
        result = resumed.run()
    assert result.batches_consumed == result.updates_applied == 11


def _event_failure_worker(rank: int) -> None:
    config = _config(Path.cwd() / "data", mode="directory", multitask=False)
    config["training"].update(numb_steps=1, tensorboard=True)
    trainer = Trainer(config)
    pattern = "unavailable" if rank == 0 else "Rank 0 failed during"
    with (
        patch.object(
            trainer.tensorboard,
            "open",
            side_effect=ImportError("unavailable") if rank == 0 else None,
        ),
        patch.object(
            trainer, "train_step", side_effect=AssertionError("entered training")
        ) as step,
        pytest.raises(ImportError if rank == 0 else RuntimeError, match=pattern),
    ):
        trainer.run()
    step.assert_not_called()


def test_tensorboard_failure_reaches_every_rank(tmp_path: Path) -> None:
    """Peers must see a writer failure before any training collective."""
    _write_directory(tmp_path / "data")
    spawn_two_ranks(_event_failure_worker, tmp_path, timeout=30)


def _ddp_event_worker(rank: int) -> dict[int, float]:
    root = Path.cwd()
    config = _config(root / "data", mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3,
        disp_freq=3,
        disp_avg=True,
        tensorboard=True,
        tensorboard_log_dir="events",
    )
    config["training"]["training_data"]["batch_size"] = 1 + 2 * rank
    trainer = Trainer(config)
    next_batch = trainer.next_batch

    offsets = iter((2.0, 2.0, 4.0))

    def read(is_train: bool = True, task_key: str = "Default") -> Batch:
        batch = next_batch(is_train=is_train, task_key=task_key)
        if is_train:
            per_atom = next(offsets)
            energy = trainer.tasks[task_key].model(**batch.inputs)["energy"].detach()
            batch.labels["energy"] = (
                energy + per_atom * rank * batch.inputs["atype"].shape[-1]
            )
            if rank == 0 and len(local_force) > 0:
                batch.labels["find_energy"] = False
            if rank == 1:
                batch.labels["find_force"] = False
        return batch

    local_force = {}
    train_step = trainer.train_step

    def record(task: TrainingTask, step: int) -> TrainStepResult:
        result = train_step(task, step)
        if rank == 0:
            local_force[step + 1] = float(result.display_metrics()["rmse_f"])
        else:
            assert result.train_results is None
        return result

    with (
        patch.object(trainer, "next_batch", read),
        patch.object(trainer, "train_step", record),
    ):
        trainer.run()
    return local_force


def test_tensorboard_chief_owns_event_stream(tmp_path: Path) -> None:
    acc = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    _write_directory(tmp_path / "data")
    spawn_two_ranks(_ddp_event_worker, tmp_path)
    files = list((tmp_path / "events").glob("events.out.tfevents.*"))
    assert len(files) == 1
    log = acc.EventAccumulator(str(files[0])).Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 3]
    # One exact observation and three errors of two give sqrt(3). The two
    # remaining steps only observe energy on rank one, at errors two and four.
    energy = log.Scalars("Default/train/rmse_e")
    assert [e.value for e in energy] == pytest.approx([np.sqrt(3), 3.0], rel=1e-6)
    header, _, *rows = (tmp_path / "lcurve.out").read_text().splitlines()
    column = header.split()[1:].index("rmse_e_trn")
    assert [float(row.split()[column]) for row in rows] == [1.73, 3.0]
    forces = log.Scalars("Default/train/rmse_f")
    reference = torch.load(tmp_path / "0.pt", weights_only=True)
    assert [e.step for e in forces] == [1, 3]
    assert all(np.isfinite(value) and value > 0 for value in reference.values())
    np.testing.assert_array_equal(
        [e.value for e in forces],
        np.array([reference[1], (reference[2] + reference[3]) / 2], dtype=np.float32),
    )
