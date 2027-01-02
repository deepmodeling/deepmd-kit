# SPDX-License-Identifier: LGPL-3.0-or-later
"""TensorBoard writer ownership and failure propagation on Gloo."""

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

from deepmd.train.sampling.delivery.batch import (
    Batch,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.objective import (
    training_frames,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from tests.cases.training.restart import (
    _config,
    _write_directory,
)
from tests.integration.distributed.two_ranks import (
    spawn_two_ranks,
)

pytestmark = [
    pytest.mark.cpu_ci,
    pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo"),
]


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
            task = trainer.tasks[task_key]
            frames = training_frames(task.model, **batch.inputs)
            assert task.training_evaluator is not None
            energy = task.training_evaluator(frames)["energy"].detach()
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
