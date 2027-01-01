# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training cadence, rejected updates and validation cursor isolation."""

from __future__ import (
    annotations,
)

import math
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.data.progress import (
    collect_training_data_progress,
)
from deepmd.execution.programs.graph import (
    forward_graph,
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
    training_readers,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ...cases.data.lmdb import (
    training_array,
    training_frame,
    write_mixed_lmdb,
)
from ...cases.training.config import (
    normalize_model,
    se_a_water_model,
)
from ...cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from ...cases.training.restart import (
    _config,
    _write_directory,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


@pytest.mark.parametrize("average", [False, True])
def test_skipped_display_step(
    tmp_path: Path, training_config: dict[str, Any], average: bool
) -> None:
    """Only applied steps contribute, while validation keeps its own clock."""
    training_config["training"].update(
        numb_steps=6, disp_freq=3, disp_avg=average, save_freq=2
    )
    trainer = Trainer(training_config)
    events = []

    def train_step(task: TrainingTask, step: int) -> TrainStepResult:
        return TrainStepResult(
            task.key,
            step,
            learning_rate=1e-3,
            train_results=dict.fromkeys(task.loss.training_metrics, 3.0)
            if step == 1
            else None,
            step_applied=step == 1,
        )

    finish = trainer._finish_step

    def finish_step(step: int) -> None:
        events.append(("finish", step))
        finish(step)

    with (
        patch.object(trainer, "train_step", side_effect=train_step) as steps,
        patch.object(
            trainer,
            "evaluate_validation",
            side_effect=[{"rmse": (i, 1.0)} for i in (1, 2, 3)],
        ),
        patch.object(trainer, "_finish_step", side_effect=finish_step),
        patch.object(
            trainer, "save_checkpoint", side_effect=lambda i: events.append(("save", i))
        ),
    ):
        trainer.run()

    rows = [
        line.split()
        for line in (tmp_path / "lcurve.out").read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [float(row[1]) for row in rows] == [1.0, 2.0, 3.0]
    assert steps.call_count == 6
    assert events == [
        ("finish", 1),
        ("finish", 2),
        ("save", 2),
        ("finish", 3),
        ("finish", 4),
        ("save", 4),
        ("finish", 5),
        ("finish", 6),
        ("save", 6),
    ]
    first, middle, last = (float(row[2]) for row in rows)
    assert math.isnan(first) and math.isnan(last)
    assert middle == 3.0 if average else math.isnan(middle)


@pytest.mark.parametrize(
    ("average", "validation_failure"),
    [(False, None), (True, None), (True, math.inf), (True, math.nan)],
)
def test_display_checks_only_observed_metrics(
    training_config: dict[str, Any], average: bool, validation_failure: float | None
) -> None:
    """A skipped update exempts only its training metrics, even with silent logs."""
    training_config["training"].update(numb_steps=3, disp_freq=1, disp_avg=average)
    failure = (
        "Infinity detected"
        if validation_failure is not None and math.isinf(validation_failure)
        else "NaN detected"
    )
    trainer = Trainer(training_config)
    skipped = TrainStepResult("Default", 0, 1e-3, step_applied=False)
    if validation_failure is not None:
        second = TrainStepResult("Default", 1, 1e-3, step_applied=False)
        trainer.evaluate_validation = Mock(
            side_effect=[
                {"rmse": (0.0, 1.0)},
                {"mae": (validation_failure, 1.0)},
            ]
        )
    else:
        metrics = dict.fromkeys(trainer.tasks["Default"].loss.training_metrics, 0.0)
        metrics["rmse_f"] = math.nan
        second = TrainStepResult("Default", 1, 1e-3, train_results=metrics)
    trainer.train_step = Mock(side_effect=[skipped, second])
    with (
        patch.object(trainer.lcurve_writer, "log_results"),
        pytest.raises(RuntimeError, match=failure),
    ):
        trainer.run()
    assert trainer.train_step.call_count == 2


@pytest.mark.usefixtures("deterministic_reductions")
def test_missing_labels_and_zero_residual(
    training_config: dict[str, Any],
) -> None:
    """Force supervision excludes a constant bias, a zero energy residual includes it."""
    training_config["model"] = normalize_model(se_a_water_model())
    training_config["training"].update(
        enable_ema=True, ema_decay=0.5, disp_training=False
    )
    training_config["optimizer"].update(type="AdamW", weight_decay=0.5)
    with closing(Trainer(training_config)) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        batch = trainer.next_batch()
        bias = task.model.get_fitting_net().nets[0][-1].b
        name = next(name for name, p in task.model.named_parameters() if p is bias)
        shadow = trainer.model_ema.shadow_params[name]
        before = bias.detach().clone()
        energy = torch.zeros(batch.frames, dtype=torch.bool, device=bias.device)
        force = torch.zeros_like(energy)
        labels = {**batch.labels, "find_energy": energy, "find_force": force}
        with patch.object(
            trainer, "next_batch", return_value=Batch(batch.inputs, labels)
        ):
            assert not trainer.train_step(task, 0).step_applied
            assert not trainer.optimizer.state and trainer.clock.updates_applied == 0
            force.fill_(True)
            labels["force"] = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )["force"].detach()
            assert trainer.train_step(task, 1).step_applied
            projection = task.model.get_fitting_net().nets[0].output_layer.w
            assert projection in trainer.optimizer.state
            torch.testing.assert_close(
                projection.grad, torch.zeros_like(projection), atol=0, rtol=0
            )
            assert bias.grad is None and bias not in trainer.optimizer.state
            torch.testing.assert_close(bias, before, atol=0, rtol=0)
            torch.testing.assert_close(shadow, before, atol=0, rtol=0)

            output = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )
            labels["energy"] = output["energy"].detach()
            energy.fill_(True)
            force.fill_(False)
            fitted = trainer.train_step(task, 2)
            assert fitted.step_applied and trainer.clock.updates_applied == 2
            torch.testing.assert_close(
                bias.grad, torch.zeros_like(bias), atol=0, rtol=0
            )
            torch.testing.assert_close(bias, before * (1 - 0.5 * fitted.learning_rate))
            torch.testing.assert_close(shadow, (before + bias) * 0.5)


@pytest.mark.parametrize("activation", ["tanh", "linear"])
def test_shared_readouts_follow_labeled_species(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activation: str
) -> None:
    """A force-only species uses hidden weights but no additive energy bias."""
    monkeypatch.chdir(tmp_path)
    config = _make_multitask_config(
        _descriptor_se_e2_a, numb_steps=2, share_fitting=True
    )
    config["model"]["shared_dict"]["my_fitting"]["activation_function"] = activation
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    config["training"]["disp_training"] = False
    for model in config["model"]["model_dict"].values():
        model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    for observed, task in enumerate(config["training"]["data_dict"].values()):
        frames = []
        for species in range(2):
            frame = training_frame(2, species)
            frame.update(
                atom_types=training_array(np.full(2, species, dtype=np.int64)),
                atom_numbs=[2, 0] if species == 0 else [0, 2],
                coords=training_array(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
            )
            if species != observed:
                del frame["energies"]
                if observed == 1:
                    del frame["forces"]
            frames.append(frame)
        path = tmp_path / f"{observed}.lmdb"
        write_mixed_lmdb(path, [2, 2], frames)
        task["training_data"].update(systems=str(path), batch_size=2)
        task.pop("validation_data")
    with closing(Trainer(*resolve_training(config))) as trainer:
        trainer.on_train_begin()
        first, second = trainer.tasks.values()
        nets = first.model.get_fitting_net().nets
        oxygen, hydrogen = nets[0], nets[1]
        assert (
            oxygen.output_layer.b
            is second.model.get_fitting_net().nets[0].output_layer.b
        )
        # Hydrogen has forces but no energy. Its constant bias has no
        # derivative path, despite being materialized by the shared readout.
        assert trainer.train_step(first, 0).step_applied
        bias = hydrogen.output_layer.b
        assert bias.grad is None and bias not in trainer.optimizer.state
        for layer in hydrogen.layers:
            assert layer.w.grad is not None
            constant = layer is hydrogen.output_layer or activation == "linear"
            assert (layer.b.grad is None) == constant
        # The second task observes only hydrogen. Neither decay nor existing
        # moments may move any part of the oxygen network.
        before = {
            p: (p.detach().clone(), deepcopy(trainer.optimizer.state[p]))
            for p in oxygen.parameters()
        }
        assert trainer.train_step(second, 1).step_applied
        assert bias.grad is not None and bias in trainer.optimizer.state
        for parameter, (weight, state) in before.items():
            assert parameter.grad is None
            torch.testing.assert_close(parameter, weight, atol=0, rtol=0)
            torch.testing.assert_close(
                trainer.optimizer.state[parameter], state, atol=0, rtol=0
            )


def test_sampled_validation_missing_zero_and_nonfinite_in_training_loop(
    tmp_path: Path,
    training_config: dict[str, Any],
    tensorboard_writer: Mock,
) -> None:
    """Sampled validation keeps real counts across missing, zero and non-finite batches."""
    training_config["training"].update(
        numb_steps=1,
        disp_freq=1,
        save_freq=0,
        tensorboard=True,
    )
    training_config["training"]["validation_data"]["numb_btch"] = 2

    def make_batches(trainer: Any, mode: str) -> list[Batch]:
        raw = [trainer.next_batch(is_train=False), trainer.next_batch(is_train=False)]
        task = trainer.tasks["Default"]
        natoms = [int((batch.inputs["atype"] >= 0).sum()) for batch in raw]
        assert all(count > 0 for count in natoms)
        outputs: list[dict[str, torch.Tensor]] = []
        if mode == "zero":
            for batch in raw:
                outputs.append(
                    forward_graph(
                        task.model,
                        **batch.inputs,
                        request=frozenset(("energy", "force")),
                    )
                )

        batches: list[Batch] = []
        for idx, batch in enumerate(raw):
            labels = {
                k: v.clone() if torch.is_tensor(v) else v
                for k, v in batch.labels.items()
            }
            if mode == "missing":
                labels["energy"] = torch.full_like(labels["energy"], math.nan)
                labels["force"] = torch.full_like(labels["force"], math.nan)
                labels["find_energy"] = 0.0
                labels["find_force"] = 0.0
            elif mode == "zero":
                if idx == 0:
                    labels["energy"] = outputs[idx]["energy"].detach().clone()
                    labels["find_energy"] = 1.0
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_force"] = 0.0
                else:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["find_energy"] = 0.0
                    labels["force"] = outputs[idx]["force"].detach().clone()
                    labels["find_force"] = 1.0
            elif mode == "nonfinite":
                if idx == 0:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_energy"] = 0.0
                    labels["find_force"] = 0.0
                else:
                    labels["energy"] = torch.full_like(labels["energy"], math.nan)
                    labels["find_energy"] = 1.0
                    labels["force"] = torch.full_like(labels["force"], math.nan)
                    labels["find_force"] = 0.0
            batches.append(Batch(batch.inputs, labels))
        return batches

    trainer = Trainer(training_config)
    missing_batches = make_batches(trainer, "missing")
    trainer.train_step = Mock(
        return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
    )
    with (
        patch.object(trainer, "next_batch", side_effect=missing_batches),
        patch.object(trainer, "save_checkpoint"),
    ):
        trainer.run()
    rows = [
        line.split()
        for line in (tmp_path / "lcurve.out").read_text().splitlines()
        if not line.startswith("#")
    ]
    assert len(rows) == 1
    assert all(math.isnan(float(cell)) for cell in rows[0][1:-1])
    assert {call.args[0] for call in tensorboard_writer.add_scalar.call_args_list} == {
        "train/learning_rate",
        "train/interval_seconds",
    }

    # Mixed missing + real-zero batches retain real effective counts and log 0.0.
    tensorboard_writer.reset_mock()
    trainer = Trainer(training_config)
    try:
        trainer.wrapper.eval()
        zero_batches = make_batches(trainer, "zero")
        n_frames_0 = zero_batches[0].inputs["atype"].shape[0]
        n_atoms_0 = int((zero_batches[0].inputs["atype"] >= 0).sum())
        n_atoms_1 = int((zero_batches[1].inputs["atype"] >= 0).sum())
        with patch.object(trainer, "next_batch", side_effect=zero_batches):
            stats = trainer.evaluate_validation(trainer.tasks["Default"], 1e-3)
        assert stats is not None
        assert stats["rmse_e"] == (0.0, float(n_frames_0))
        assert stats["rmse_f"] == (0.0, float(3 * n_atoms_1))
        assert stats["rmse"] == (0.0, float(n_atoms_0 + n_atoms_1))
        trainer.train_step = Mock(
            return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
        )
        with patch.object(trainer, "next_batch", side_effect=zero_batches):
            trainer.run()
        written = {
            call.args[0]: call.args[1]
            for call in tensorboard_writer.add_scalar.call_args_list
            if "/validation/" in call.args[0]
        }
        assert written == {
            "Default/validation/rmse_e": 0.0,
            "Default/validation/rmse_f": 0.0,
            "Default/validation/rmse": 0.0,
        }
    finally:
        trainer.close()

    training_config["training"]["save_dir"] = "invalid"
    trainer = Trainer(training_config)
    tensorboard_writer.reset_mock()
    bad_batches = make_batches(trainer, "nonfinite")
    trainer.train_step = Mock(
        return_value=TrainStepResult("Default", 0, 1e-3, step_applied=False)
    )
    with (
        patch.object(trainer, "next_batch", side_effect=bad_batches),
        pytest.raises(RuntimeError, match="NaN detected at batch 1: validation RMSE"),
    ):
        trainer.run()
    tensorboard_writer.add_scalar.assert_not_called()
    assert not (tmp_path / "invalid" / "model.ckpt-1.pt").exists()


@pytest.mark.parametrize("full", [False, True], ids=["sampled", "full"])
def test_validation_identifies_the_observed_source_frame(
    tmp_path: Path, training_config: dict[str, Any], full: bool
) -> None:
    """Diagnostic rows survive sampling, atom-count groups and masked placeholders."""
    database = tmp_path / "valid.lmdb"
    sizes = [3, 4, 3, 4, 3, 4]
    rows = [training_frame(size, i) for i, size in enumerate(sizes)]
    for i in (0, 4):
        rows[i]["forces"] = training_array(np.full((sizes[i], 3), np.nan))
    rows[0]["find_force"] = 0
    write_mixed_lmdb(database, sizes, rows)
    training = training_config["training"]
    training.update(numb_steps=1, disp_training=not full, disp_freq=1)
    systems = [str(database)]
    if full:
        systems.insert(0, str(tmp_path / "data"))
        training_config["validating"].update(
            full_validation=True, validation_freq=1, full_val_start=0.0
        )
    training["validation_data"].update(systems=systems, batch_size=1, numb_btch=6)
    with (
        closing(Trainer(training_config)) as trainer,
        pytest.raises(RuntimeError) as err,
    ):
        trainer.run()
    message = str(err.value)
    assert (
        f"Rank 0, task 'Default', source {int(full)} ({database}), frame 4" in message
    )
    assert "MAE_F" in message if full else "RMSE_F" in message
    assert not list(tmp_path.glob("*.pt"))


def test_omitted_property_metrics_still_validate_observations(
    tmp_path: Path, training_config: dict[str, Any]
) -> None:
    """A hidden column cannot turn an observed invalid value into a missing label."""
    for directory in (tmp_path / "data").glob("set.*"):
        np.save(directory / "gap.npy", np.arange(2, dtype=np.float64))
    rows = [training_frame(3, i) for i in range(2)]
    for row in rows:
        row["gap"] = training_array(np.array([np.nan]))
    rows[0]["frame_mask"] = 0
    write_mixed_lmdb("gap.lmdb", [3, 3], rows)
    model = se_a_water_model()
    model["fitting_net"] = {
        "type": "property",
        "property_name": "gap",
        "neuron": [4],
    }
    training_config["model"] = normalize_model(model)
    training_config["loss"] = {"type": "property", "metric": []}
    training = training_config["training"]
    training.update(numb_steps=1, disp_freq=1)
    training["validation_data"].update(systems=["gap.lmdb"], batch_size=2)
    with (
        closing(Trainer(training_config)) as trainer,
        pytest.raises(RuntimeError, match=r"gap.lmdb\), frame 1, gap"),
    ):
        trainer.run()
    assert not list(tmp_path.glob("*.pt"))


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
            "deepmd.data.sources.DataSelection.open",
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


def test_multitask_display_preserves_shared_training_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation uses a shared reader without moving either training cursor."""
    monkeypatch.chdir(tmp_path)
    _write_directory(tmp_path / "data")
    config = _config(tmp_path / "data", mode="directory")
    config["training"].update(numb_steps=1, disp_avg=False)
    trainer = Trainer(config)
    active = trainer.tasks["first"]
    active.validation_data = active.training_data
    result = trainer.train_step(active, 0)
    before = collect_training_data_progress(training_readers(trainer.tasks))
    try:
        train, valid = trainer.collect_display_results(result)
        assert before == collect_training_data_progress(training_readers(trainer.tasks))
        assert train["first"]["rmse"] == float(result.display_metrics()["rmse"])
        assert math.isnan(train["second"]["rmse"])
        assert all(math.isfinite(values["rmse"]) for values in valid.values())
    finally:
        trainer.close()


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
