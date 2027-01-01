# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.train.optimizer.hybrid_muon import (
    HybridMuonOptimizer,
)
from deepmd.train.session import (
    loop,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.parallel import (
    run_on_chief,
)
from deepmd.train.session.workflow import (
    resolve_training,
    run,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _decay_config,
)


def test_mps_training_precision(
    water: dict, monkeypatch: pytest.MonkeyPatch, mps_target: torch.device
) -> None:
    """Even without clipping the optimizer checks a double-precision norm."""
    monkeypatch.setattr(loop, "default_device", lambda: mps_target)
    with pytest.raises(ValueError, match=r"gradient norm.*float64.*MPS"):
        run(water)


def test_successful_training_reports_profiler_error_inside_except(
    training_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    training_config["training"].update(numb_steps=2, profiling=True)
    profiler = Mock()
    profiler.stop.side_effect = OSError("export failed")
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    try:
        raise ValueError("handled by caller")
    except ValueError:
        with pytest.raises(OSError, match="export failed"):
            Trainer(training_config).run()


@pytest.mark.parametrize("training_fails", [False, True])
def test_training_resources_close_after_curve_error(
    training_config: dict,
    monkeypatch: pytest.MonkeyPatch,
    tensorboard_writer: Mock,
    training_fails: bool,
) -> None:
    training_config["training"].update(numb_steps=2, profiling=True, tensorboard=True)
    trainer = Trainer(training_config)
    profiler = Mock()
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    with trainer.lcurve_writer.open(Path(trainer.disp_file)) as real_curve:

        def fail_close() -> None:
            real_curve.close()
            raise OSError("curve close failed")

        curve = Mock(wraps=real_curve)
        curve.close.side_effect = fail_close
        monkeypatch.setattr(
            trainer.lcurve_writer, "open", lambda *args, **kwargs: curve
        )
        if training_fails:
            monkeypatch.setattr(
                trainer, "train_step", Mock(side_effect=RuntimeError("training failed"))
            )
        with pytest.raises(
            RuntimeError if training_fails else OSError,
            match="training failed" if training_fails else "curve close failed",
        ):
            trainer.run()
        assert real_curve.closed
        profiler.stop.assert_called_once()
        assert trainer.profiler is None
        tensorboard_writer.close.assert_called_once()
        assert trainer.tensorboard.writer is None


def test_tensorboard_close_preserves_training_error(
    training_config: dict,
    tensorboard_writer: Mock,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    training_config["training"].update(numb_steps=2, tensorboard=True)
    trainer = Trainer(training_config)
    tensorboard_writer.close.side_effect = OSError("flush failed")
    try:
        raise ValueError("handled by caller")
    except ValueError:
        with pytest.raises(OSError, match="flush failed"):
            trainer.run()
    monkeypatch.setattr(
        trainer, "train_step", Mock(side_effect=RuntimeError("training interrupted"))
    )
    with pytest.raises(RuntimeError, match="training interrupted"):
        trainer.run()
    assert trainer.tensorboard.writer is None
    assert "flush failed" in caplog.text


def test_chief_failure_is_synchronized_before_reraising() -> None:
    synchronized: list[bool] = []

    def fail() -> None:
        raise ValueError("invalid statistics")

    def synchronize(failed: bool) -> bool:
        synchronized.append(failed)
        return failed

    with pytest.raises(
        ValueError,
        match=r"invalid statistics\nRank 0 failed during statistics initialization",
    ):
        run_on_chief(
            fail,
            is_chief=True,
            synchronize_failure=synchronize,
            operation="statistics initialization",
        )

    assert synchronized == [True]

    with pytest.raises(RuntimeError, match="Rank 0 failed during statistics"):
        run_on_chief(
            fail,
            is_chief=False,
            synchronize_failure=lambda _: synchronized.pop(),
            operation="statistics initialization",
        )


@pytest.mark.parametrize(
    ("optimizer", "optimizer_class", "schedule"),
    [
        ("AdamW", torch.optim.AdamW, "cosine"),
        ("HybridMuon", HybridMuonOptimizer, "wsd"),
    ],
)
def test_zero_start_warmup(
    water: dict, optimizer: str, optimizer_class: type, schedule: str
) -> None:
    """Zero-rate warmup advances optimization without moving the parameters."""
    water["training"]["numb_steps"] = 4
    water["optimizer"] = {"type": optimizer}
    water["learning_rate"] = {
        "type": schedule,
        "start_lr": 1e-3,
        "stop_lr": 1e-5,
        "warmup_steps": 1,
    }
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    assert isinstance(trainer.optimizer, optimizer_class)
    assert trainer.lr_schedule.value(0) == 0
    assert trainer.learning_rate == 0
    task = trainer.select_task()
    before = [p.detach().clone() for p in trainer.wrapper.parameters()]
    result = trainer.train_step(task, 0)
    assert result.step_applied and result.learning_rate == 0
    assert trainer.optimizer.state
    for old, new in zip(before, trainer.wrapper.parameters(), strict=True):
        torch.testing.assert_close(old, new, atol=0, rtol=0)
    assert trainer.learning_rate == 1e-3
    trainer.close()


def test_invalid_training_options(water: dict) -> None:
    water["model"] = se_a_water_model()
    config, _ = resolve_training(water)
    config["training"]["neighbor_graph_method"] = "nv"
    with pytest.raises(ValueError, match="full-neighborhood model"):
        Trainer(copy.deepcopy(config))
    config["training"]["neighbor_graph_method"] = "dense"
    config["optimizer"] = {"type": "unknown"}
    with pytest.raises(ValueError, match="Unsupported optimizer type: unknown"):
        Trainer(config)


@pytest.mark.parametrize("family", ["se", "dpa4"])
def test_force_paths_follow_neighbors(water: dict, family: str) -> None:
    """Disconnecting a center preserves its parameters, clocks and previous moments."""
    _create_small_system("data", natoms_o=1, natoms_h=2, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[2.2, 0, 0, 0, 0, 0, 1, 0, 0]])
    model = dpa4_model_config() if family == "dpa4" else se_a_water_model()
    model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model, force=True)
    config["training"]["numb_steps"] = 3
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        atomic = task.model.atomic_model
        batch = trainer.next_batch()
        with patch.object(trainer, "next_batch", return_value=batch):
            assert trainer.train_step(task, 0).step_applied
            parameter = (
                atomic.descriptor.type_embedding.adam_type_embedding
                if family == "dpa4"
                else atomic.fitting_net.nets[0].layers[0].w
            )
            state = trainer.optimizer.state[parameter]
            before = parameter[0].detach().clone()
            saved = copy.deepcopy(state)
            batch.inputs["coord"].reshape(-1, 3)[0, 0] = 10
            assert trainer.train_step(task, 1).step_applied
            assert torch.equal(parameter[0], before)
            for name, tensor in saved.items():
                current = state[name]
                if family == "dpa4":
                    assert torch.equal(current[0], tensor[0])
                else:
                    assert torch.equal(current, tensor)
            batch.inputs["coord"].reshape(-1, 3)[2, 0] = -10
            assert not trainer.train_step(task, 2).step_applied


def test_progress_after_losses_and_final_checkpoint(
    training_config: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """A nonperiodic final checkpoint still follows all validation reads."""
    training_config["training"].update(numb_steps=3, disp_freq=1, save_freq=2)
    trainer = Trainer(training_config)
    events = Mock()
    with (
        patch.object(
            trainer, "evaluate_validation", wraps=trainer.evaluate_validation
        ) as validate,
        caplog.at_level("INFO", logger="deepmd.train"),
        patch.object(trainer, "save_checkpoint", wraps=trainer.save_checkpoint) as save,
    ):
        events.attach_mock(validate, "validate")
        events.attach_mock(save, "save")
        trainer.run()
    assert [call[0] for call in events.mock_calls] == [
        "validate",
        "validate",
        "save",
        "validate",
        "save",
    ]
    assert [call.args[0] for call in save.call_args_list] == [2, 3]
    messages = [record.message for record in caplog.records]
    display = [message for message in messages if message.startswith("Batch       2:")]
    assert [segment.split(":")[1].strip().split(" ")[0] for segment in display] == [
        "trn",
        "val",
        "total",
    ]
    assert any(message.startswith("average training time:") for message in messages)


def test_reader_closed_when_validation_setup_fails(training_config: dict) -> None:
    reader = Mock()
    with (
        patch(
            "deepmd.train.sampling.plan.sources.DataSelection.open",
            side_effect=[reader, OSError("reader failed")],
        ),
        pytest.raises(OSError, match="reader failed"),
    ):
        Trainer(training_config, compute_neighbor_stats=False)
    reader.close.assert_called_once_with()


def test_teardown_when_learning_curve_open_fails(
    tmp_path: Path, training_config: dict[str, Any], tensorboard_writer: Mock
) -> None:
    training_config["training"]["disp_file"] = str(tmp_path / "missing" / "curve.out")
    training_config["training"]["tensorboard"] = True
    trainer = Trainer(training_config)
    with pytest.raises(FileNotFoundError):
        trainer.run()
    tensorboard_writer.close.assert_called_once_with()
    assert trainer.tensorboard.writer is None


def test_no_grad_training(training_config: dict[str, Any]) -> None:
    """A host's gradient mode must not silently disable optimization."""
    training_config["training"].update(numb_steps=1)
    with torch.no_grad(), closing(Trainer(training_config)) as trainer:
        before = [p.detach().clone() for p in trainer.wrapper.parameters()]
        result = trainer.run()
        assert not torch.is_grad_enabled()
    assert result.batches_consumed == result.updates_applied == 1
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, trainer.wrapper.parameters(), strict=True)
    )


def test_empty_budget(training_config: dict[str, Any]) -> None:
    """An empty budget has no learning-rate evaluation or warmup phase."""
    training_config["training"].update(numb_steps=0)
    training_config["learning_rate"]["warmup_steps"] = 1
    with closing(Trainer(training_config)) as trainer:
        result = trainer.run()
    assert result.batches_consumed == result.updates_applied == 0
    assert result.final_checkpoint is None
