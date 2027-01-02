# SPDX-License-Identifier: LGPL-3.0-or-later
"""Rank-local task selection and training cursors across restarts."""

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

from deepmd.train import (
    run,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.progress.sampling import (
    preserve_training_data_progress,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingBindings,
    training_readers,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.restart import (
    _config,
    _write_directory,
    _write_lmdb,
)
from tests.integration.distributed.training import (
    _trainer,
)
from tests.integration.distributed.two_ranks import (
    spawn_two_ranks,
)
from tests.support.training.restart import (
    _assert_records_equal,
    _record_training,
    _snapshot_update,
)

pytestmark = [
    pytest.mark.cpu_ci,
    pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo"),
]


def _restart_after_open_failure(rank: int) -> None:
    group = dist.group.WORLD
    path = str(Path.cwd() / "data")
    config = _make_config(path, path, numb_steps=3, model=se_a_water_model())
    config["training"].update(seed=19 + rank, save_freq=2)
    if rank == 1:
        with (
            patch(
                "deepmd.train.sampling.plan.sources.Dataset",
                side_effect=OSError("unreadable"),
            ),
            pytest.raises(OSError, match="unreadable") as failure,
        ):
            run(config, process_group=group, skip_neighbor_stat=True)
        notes = " ".join(failure.value.__notes__)
        assert "Rank 1" in notes and "Default" in notes and path in notes
    else:
        with pytest.raises(ValueError, match="Rank 1"):
            run(config, process_group=group, skip_neighbor_stat=True)
    assert dist.group.WORLD is group
    dist.barrier(group)

    expected = _record_training(_trainer(config), snapshot=_snapshot_update)
    assert len(expected) == 3
    config["training"]["save_dir"] = "replay"
    changed = deepcopy(config)
    changed["training"]["seed"] += rank
    reason = "Rank 1" if rank == 0 else r"training\.seed changed on rank 1"
    with pytest.raises(ValueError, match=reason):
        run(changed, process_group=group, restart="model.ckpt-2.pt")

    source = TrainingSource.load(restart_model="model.ckpt-2.pt")
    actual = _record_training(_trainer(config, source), snapshot=_snapshot_update)
    _assert_records_equal(expected[2:], actual)


def test_single_task_restart_after_rank_local_open_failure(tmp_path: Path) -> None:
    """Reuse the caller's group and resume the next NPY batch under each local seed."""
    _write_directory(tmp_path / "data")
    spawn_two_ranks(_restart_after_open_failure, tmp_path, timeout=30)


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
    seeds = (seed, seed + 1) if seed is not None and mode == "lmdb" else (seed, seed)
    config["training"]["seed"] = seeds[rank]
    config["training"].update(
        save_ckpt=str(root / "model.ckpt"),
        disp_file=str(root / "lcurve.out"),
    )
    if mode == "directory":
        config["training"].update(
            numb_steps=8, change_bias_after_training=True, enable_ema=True
        )
    if mode == "prefetch":
        for task in config["training"]["data_dict"].values():
            task["training_data"]["batch_size"] = 2
    _check_task_draws(config, sampling)
    if mode == "lmdb":
        incompatible = deepcopy(config)
        first_task = incompatible["training"]["data_dict"]["first"]
        first_task["training_data"]["batch_size"] = 1 + rank
        with (
            pytest.raises(ValueError, match="lmdb_plans"),
            closing(Trainer(incompatible)),
        ):
            pytest.fail("Training accepted different batch sizes for the same LMDB.")
    sampling_rng.seed([rank, 19])
    trainer = Trainer(deepcopy(config))
    readers = training_readers(trainer.tasks)
    with preserve_training_data_progress(readers):
        first = next(iter(readers.values()))
        frames = [np.asarray(first.get_batch()["fid"]).tolist() for _ in range(8)]
    ranks = [None, None]
    dist.all_gather_object(ranks, frames)
    assert ranks[0] != ranks[1]
    if mode == "lmdb":
        # Interleaving local draws recovers the chief's complete unpadded pass.
        with closing(
            LmdbDataSystem(str(path), None, batch_size=1, seed=seed)
        ) as serial:
            for start in range(0, 8, 2):
                order = [ids[i][0] for i in (start, start + 1) for ids in ranks]
                assert sorted(order) == [0, 1, 2, 3]
                assert order == [serial.get_batch()["fid"][0] for _ in range(4)]
    torch.manual_seed(17 + rank)

    def save_checkpoint(step: int, **kwargs: object) -> object:
        if mode == "prefetch" and step == 5:
            assert any(reader._batch_iterator._futures for reader in readers.values())
        return checkpoint(step, **kwargs)

    checkpoint = trainer.save_checkpoint
    with patch.object(trainer, "save_checkpoint", wraps=save_checkpoint) as save:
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
            rng = np.random.default_rng([seeds[index], index])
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
        ("prefetch", "independent", 19),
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
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "2" if mode == "prefetch" else "0")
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
