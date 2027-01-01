# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import pytest

from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)


def test_tensorboard_follows_learning_curve(training_config: dict) -> None:
    accumulator = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    training_config["training"].update(
        numb_steps=3,
        tensorboard=True,
        disp_avg=True,
        tensorboard_log_dir="events",
        disp_freq=3,
    )
    trainer = Trainer(training_config)
    trainer.run()
    assert trainer.tensorboard.writer is None
    log = accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 3]
    header, _, *rows = Path("lcurve.out").read_text().splitlines()
    column = header.split()[1:].index("rmse_f_trn")
    events = log.Scalars("Default/train/rmse_f")
    assert [e.step for e in events] == [1, 3]
    assert [float(row.split()[column]) for row in rows] == pytest.approx(
        [e.value for e in events], rel=5e-3
    )
    validation_tag = next(tag for tag in log.Tags()["scalars"] if "/validation/" in tag)
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3]
    from torch.utils.tensorboard import (
        SummaryWriter,
    )

    with SummaryWriter("events") as writer:
        writer.add_scalar("train/learning_rate", -1.0, 4)
    training_config["training"]["numb_steps"] = 6
    source = TrainingSource.load(restart_model="model.ckpt.pt")
    restart = Trainer(*resolve_training(training_config, source))
    restart.run()
    log.Reload()
    rates = log.Scalars("train/learning_rate")
    assert [e.step for e in rates] == [1, 3, 4, 6]
    assert rates[2].value == -1.0
    assert "# Restart from batch 3" in Path("lcurve.out").read_text()
    assert [e.step for e in log.Tensors("train/restart/text_summary")] == [3]
    from tensorboard.backend.event_processing import (
        plugin_event_accumulator,
    )

    plugin = plugin_event_accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in plugin.Tensors("train/learning_rate")] == [1, 3, 4, 6]
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3, 6]
