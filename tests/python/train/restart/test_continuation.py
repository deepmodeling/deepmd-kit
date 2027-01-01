# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import json
import platform
from collections.abc import (
    Iterator,
)
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)
from shutil import (
    copytree,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deepmd import (
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.checkpoint import (
    read,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    Computation,
    DirectValues,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    EnergyModel,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.metrics.reduction import (
    MetricTotal,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train import (
    run,
)
from deepmd.train.progress.checkpoint import (
    EMA_CHECKPOINT_KEY,
    TrainingSource,
)
from deepmd.train.progress.sampling import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    collect_training_data_progress,
    model_rng_state,
    restore_training_data_progress,
)
from deepmd.train.sampling.delivery.batch import (
    next_training_batch,
)
from deepmd.train.sampling.lmdb.stream import (
    LmdbDataSystem,
)
from deepmd.train.sampling.plan import rng as sampling_rng
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    training_readers,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    _create_lmdb,
    _create_lmdb_with_system_ids,
)
from tests.cases.training.config import (
    _DESCRIPTOR_DPA1_NO_ATTN,
    _MODEL_DPA4,
)
from tests.cases.training.restart import (
    _config,
    _write_directory,
    _write_lmdb,
)
from tests.support.training.restart import (
    _assert_records_equal,
    _record_training,
    _snapshot_update,
)


def _resume(config: dict, checkpoint: str | Path) -> Trainer:
    """Resolve a fresh input for each restart of the same training experiment."""
    source = TrainingSource.load(restart_model=str(checkpoint))
    return Trainer(*resolve_training(deepcopy(config), source))


@pytest.mark.usefixtures("preserve_data_rng")
def test_mixed_batch_selected_computation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A custom computation pays for padding before the LMDB pass is planned."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = _create_lmdb_with_system_ids(
        str(tmp_path / "data.lmdb"), [1, 1], natoms=[2, 3], type_map=["O", "H"]
    )
    config = _config(path, mode="ragged", multitask=False)
    config["training"]["training_data"]["batch_size"] = "mix:6"
    config["training"]["validation_data"]["batch_size"] = "mix:5"
    config["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
    selections = []

    class Twice(EnergyModel):
        def select_computation(
            self, direct_outputs: tuple[str, ...], features: tuple[str, ...]
        ) -> Computation:
            selections.append(self.training)
            selected = super().select_computation(direct_outputs, features)

            def compute(*args: Any, **kwargs: Any) -> DirectValues:
                values = selected.compute(*args, **kwargs)
                values.outputs["energy"] = 2 * values.outputs["energy"]
                return values

            return replace(selected, compute=compute)

    monkeypatch.setitem(BaseModel._plugins, "ener", Twice)
    with closing(Trainer(config)) as trainer:
        inputs, labels = trainer.next_batch()
        types = inputs["atype"]
        assert types.shape == (2, 3) and "n_node" not in inputs
        labels["find_force"] = (types >= 0).sum(1) == 2
        loss, *_ = trainer.wrapper(**inputs, label=labels, cur_lr=1e-3)

        # The smaller budget gives the same supervised frame without padding.
        singles = [trainer.next_batch(is_train=False) for _ in range(2)]
        singles.sort(key=lambda batch: batch.inputs["atype"].shape[1])
        assert [batch.inputs["atype"].shape for batch in singles] == [(1, 2), (1, 3)]
        reference, *_ = trainer.wrapper(
            **singles[0].inputs, label=singles[0].labels, cur_lr=1e-3
        )
        torch.testing.assert_close(loss, reference)
        parameters = tuple(p for p in trainer.wrapper.parameters() if p.requires_grad)
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        assert any(g is not None and g.count_nonzero() for g in gradients)
        torch.testing.assert_close(
            gradients, torch.autograd.grad(reference, parameters, allow_unused=True)
        )
        trainer.wrapper.eval()
        valid, *_ = trainer.wrapper(
            **singles[0].inputs, label=singles[0].labels, cur_lr=1e-3
        )
        torch.testing.assert_close(valid, reference.detach())
        assert selections == [True, False]


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize(
    ("mode", "seed", "sampling"),
    [
        ("directory", 19, "synchronized"),
        ("lmdb", 19, "independent"),
        ("ragged", 19, "synchronized"),
        ("hessian", 19, "synchronized"),
        ("grouped", None, "independent"),
    ],
)
def test_restart_matches_uninterrupted_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    seed: int | None,
    sampling: str,
) -> None:
    """Real training matches across passes, display, validation and setup."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / ("data" if mode in {"directory", "grouped"} else "data.lmdb")
    if mode in {"directory", "grouped"}:
        _write_directory(path)
    else:
        _write_lmdb(path, mixed=mode in {"ragged", "hessian"})
    source_mode = {"grouped": "directory", "hessian": "ragged"}.get(mode, mode)
    config = _config(path, mode=source_mode, task_sampling=sampling)
    config["training"]["seed"] = seed
    if mode in {"ragged", "hessian"}:
        first = config["loss_dict"]["first"]
        first.update(start_pref_h=0.01, limit_pref_h=0.01)
        if mode == "ragged":
            first["hvp"] = {"num_probes": 2}
        else:
            first.update(
                start_pref_e=0.0, limit_pref_e=0.0, start_pref_f=0.0, limit_pref_f=0.0
            )
    if mode == "grouped":
        lmdb_paths = [tmp_path / f"part_{index}.lmdb" for index in range(2)]
        for index, lmdb_path in enumerate(lmdb_paths):
            _write_lmdb(lmdb_path, mixed=False, seed=24 + index)
        for task in config["training"]["data_dict"].values():
            task["training_data"] = [
                {"systems": [str(path)], "batch_size": 1, "prob": 0.4},
                {
                    "systems": [str(item) for item in lmdb_paths],
                    "batch_size": "mix:7",
                    "auto_prob": "prob_uniform",
                    "prob": 0.6,
                },
            ]
    sampling_rng.seed(19)
    uninterrupted = Trainer(deepcopy(config))
    if mode in {"ragged", "hessian"}:
        for key, task in uninterrupted.tasks.items():
            packed = key == "second" or mode == "ragged"
            assert task.training_data.ragged_batches == packed
            layout = task.training_evaluator.frame_requirements.layout
            assert layout == ("packed" if packed else "padded")
    expected = _record_training(uninterrupted)
    checkpoint = tmp_path / "model.ckpt-5.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    # Restart construction and fresh validation readers may consume different
    # random draws; none may leak into the resumed training stream.
    sampling_rng.seed(9876)
    config["training"]["save_dir"] = "replay"
    restarted = _resume(config, checkpoint)
    assert restarted.start_step == 5
    actual = _record_training(restarted)
    _assert_records_equal(expected[5:], actual)
    assert restarted.learning_rate == uninterrupted.learning_rate
    torch.testing.assert_close(
        restarted.optimizer.state_dict()["state"],
        uninterrupted.optimizer.state_dict()["state"],
        rtol=1e-12,
        atol=1e-12,
    )
    for key, value in uninterrupted.wrapper.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, restarted.wrapper.state_dict()[key], rtol=1e-12, atol=1e-12
            )


@pytest.mark.usefixtures("preserve_data_rng")
def test_restart_frozen_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A restart preserves the recorded residual updates of a frozen descriptor."""
    from tests.cases.model_inputs.dpa3 import (
        descriptor_dpa3,
    )

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["model"]["descriptor"] = {**descriptor_dpa3, "trainable": False, "seed": 1}
    config["training"].update(numb_steps=3, save_freq=1)
    config = normalize(config)
    Trainer(deepcopy(config)).run()
    first = torch.load("model.ckpt-1.pt", weights_only=True)
    second = torch.load("model.ckpt-2.pt", weights_only=True)
    slots = first["optimizer_parameters"]
    residuals = [i for i, (names, _) in enumerate(slots) if "_residual." in names[0]]
    assert residuals
    for index in residuals:
        names, trainable = slots[index]
        assert not trainable
        assert torch.equal(first["model"][names[0]], second["model"][names[0]])

    # The archived optimizer includes every residual even if a particular
    # batch supplies no gradient and therefore creates no Adam state for it.
    for index in residuals:
        slots[index] = (slots[index][0], True)
    torch.save(first, "trainable_residuals.pt")
    config["training"]["save_dir"] = "trainable"
    _resume(config, "trainable_residuals.pt").run()
    assert "trainable=False" in caplog.text
    resumed = torch.load("trainable/model.ckpt-2.pt", weights_only=True)
    assert resumed["optimizer_parameters"] == slots
    assert any(
        not torch.equal(first["model"][name], resumed["model"][name])
        for index in residuals
        for name in slots[index][0]
    )

    # A missing parameter table is ambiguous even when Adam has moments.
    expected = torch.load("trainable/model.ckpt-3.pt", weights_only=True)
    assert any(index in resumed["optimizer"]["state"] for index in residuals)
    resumed.pop("optimizer_parameters")
    torch.save(resumed, "no_flags.pt")
    with pytest.raises(ValueError, match=r"optimizer_parameters.*--init-model"):
        _resume(config, "no_flags.pt")
    config["training"]["save_dir"] = "replay"
    _resume(config, "trainable/model.ckpt-2.pt").run()
    actual = torch.load("replay/model.ckpt-3.pt", weights_only=True)
    assert actual["optimizer_parameters"] == slots
    torch.testing.assert_close(
        actual["optimizer"], expected["optimizer"], rtol=0, atol=0
    )
    for index in residuals:
        for name in slots[index][0]:
            assert torch.equal(actual["model"][name], expected["model"][name])

    # A partial change does not match either valid optimizer layout.
    slots[residuals[0]] = (slots[residuals[0]][0], False)
    torch.save(first, "partial.pt")
    config["training"]["save_dir"] = "partial"
    with pytest.raises(ValueError, match="trainability"):
        _resume(config, "partial.pt")


@pytest.mark.usefixtures("preserve_data_rng")
def test_restart_preserves_spin_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart compares the effective spin inputs on every task."""
    from tests.cases.compositions.native_spin import (
        _native_spin_config,
    )
    from tests.cases.model_inputs.se_a import (
        se_a_water_model,
    )

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    for folder in path.glob("set.*"):
        np.save(folder / "spin.npy", np.ones((2, 9)))
    config = _config(path, mode="directory", model=se_a_water_model())
    tasks = config["model"]["model_dict"]
    tasks["first"]["spin"] = {"use_spin": ["O"], "virtual_scale": [0.314]}
    tasks["second"] = _native_spin_config("dpa4c", [False, True])
    tasks["second"]["type_map"] = ["O", "H"]
    config["training"].update(numb_steps=1, save_freq=1)
    config = normalize(config)
    Trainer(deepcopy(config)).run()
    checkpoint = str(tmp_path / "model.ckpt-1.pt")

    tasks = config["model"]["model_dict"]
    tasks["first"]["spin"].update(use_spin=[0], virtual_scale=[0.314, 0.5])
    tasks["second"]["spin"]["use_spin"] = ["H"]
    resumed = _resume(config, checkpoint)
    resumed.close()
    assert resumed.start_step == 1
    for task, change in (
        ("first", {"use_spin": ["H"]}),
        ("first", {"virtual_scale": 0.25}),
        ("second", {"use_spin": [True, False]}),
    ):
        changed = deepcopy(config)
        changed["model"]["model_dict"][task]["spin"].update(change)
        with pytest.raises(ValueError, match=rf"{task}.*spin\.use_spin"):
            _resume(changed, checkpoint)


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.cuda_ci
@pytest.mark.skipif(default_device().type != "cuda", reason="CUDA training precision")
def test_hessian_precision_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only tasks overriding the starting precision appear in the startup notice."""
    if torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 requires compute capability 7.0")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True)
    config = _config(path, mode="ragged")
    config["loss_dict"]["first"].update(start_pref_h=1.0, limit_pref_h=1.0)
    config["training"].update(
        enable_amp="fp16:0.5", enable_tf32=True, numb_steps=2, save_freq=1
    )
    caplog.set_level("INFO", logger="deepmd.train")
    Trainer(deepcopy(config)).run()
    (notice,) = [m for m in caplog.messages if "Hessian supervision" in m]
    assert "AMP autocast" in notice and "TF32" in notice
    assert "first" in notice and "second" not in notice

    caplog.clear()
    config["training"]["save_dir"] = "replay"
    resumed = _resume(config, tmp_path / "model.ckpt-1.pt")
    try:
        assert resumed.start_step == resumed.training_amp.cutoff_step
        assert "Hessian supervision" not in caplog.text
    finally:
        resumed.close()


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("explicit_best_dir", [False, True])
def test_best_validation_checkpoint_resumes_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_best_dir: bool
) -> None:
    """The real full-validation callback writes a restartable snapshot."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=6, save_freq=0, enable_ema=True, save_dir=str(tmp_path / "models")
    )
    config["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "full_val_start": 3,
        "validation_freq": 3,
        "save_best": True,
        "max_best_ckpt": 2,
    }
    directory = tmp_path / ("best" if explicit_best_dir else "models")
    if not explicit_best_dir:
        directory /= Path(config["training"]["save_ckpt"]).name + ".best"
    if explicit_best_dir:
        config["validating"]["save_best_dir"] = str(directory)

    def snapshot(trainer: Trainer, result: TrainStepResult) -> dict:
        if result.step != 3:
            return {}
        update = _snapshot_update(trainer, result)
        # Each run assigns independent publication IDs to its validation ranking.
        update["ema"] = update["ema"]["model"]
        return update

    def resume_point(trainer: Trainer) -> tuple[list, dict]:
        records = _record_training(trainer, snapshot=snapshot)
        (update,) = (state for _, _, state in records if state)
        return [(task, batch) for task, batch, _ in records], update

    expected, update = resume_point(Trainer(deepcopy(config)))
    if not explicit_best_dir:
        retained = {p: p.read_bytes() for p in directory.glob("*.pt")}
        assert any(p.name.startswith("best_ema") for p in retained)
        other = deepcopy(config)
        other["training"]["save_ckpt"] = "second.ckpt"
        for save_best in (True, False):
            other["validating"]["save_best"] = save_best
            Trainer(deepcopy(other)).close()
            assert all(p.read_bytes() == contents for p, contents in retained.items())
    (checkpoint,) = directory.glob("best.ckpt.*-3.t-*.pt")
    config["training"]["save_dir"] = "replay"
    config["validating"]["save_best_dir"] = str(directory)
    restarted = _resume(config, checkpoint)
    assert restarted.start_step == 3
    for validator in (restarted.full_validator, restarted.ema_full_validator):
        (record,) = validator.topk_records
        assert record.step == 3
    actual, resumed = resume_point(restarted)
    _assert_records_equal(expected[3:], actual)
    torch.testing.assert_close(resumed, update, rtol=1e-12, atol=1e-12)


@pytest.mark.usefixtures("preserve_data_rng")
def test_progress_omission_during_restart_init_and_finetune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only a restart restores progress; deployment snapshots omit it."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3, save_freq=3, enable_ema=True, reset_data_progress=True
    )
    trainer = Trainer(deepcopy(config))
    assert trainer.start_step == 0
    trainer.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    ema_state = torch.load(tmp_path / "model_ema.ckpt-3.pt", weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY not in ema_state
    assert "optimizer" not in ema_state
    assert "optimizer_parameters" not in ema_state
    incomplete = tmp_path / "reference.pt"
    for key in (
        "training_version",
        "training_plan",
        "scheduler_step",
        DATA_PROGRESS_CHECKPOINT_KEY,
        "grad_scaler",
        EMA_CHECKPOINT_KEY,
        "training_metrics",
        "validation_progress",
    ):
        torch.save(
            {name: value for name, value in state.items() if name != key}, incomplete
        )
        with pytest.raises(
            ValueError, match=r"v4 training checkpoint|Missing training state"
        ):
            _resume(config, incomplete)
    with pytest.raises(ValueError, match="version 3 checkpoint"):
        _resume(config, REFERENCE / "pt_expt" / "trained.pt")
    with pytest.raises(ValueError, match="v4 training checkpoint"):
        _resume(config, tmp_path / "model_ema.ckpt-3.pt")
    torch.save(state["model"], incomplete)
    with pytest.raises(ValueError, match="v4 training checkpoint"):
        _resume(config, incomplete)
    incomplete_state = deepcopy(state)
    incomplete_state["optimizer"]["state"].popitem()
    torch.save(incomplete_state, incomplete)
    with pytest.raises(ValueError, match="Incomplete optimizer slots"):
        _resume(config, incomplete)
    torch.save({**state, "scheduler_step": 2}, incomplete)
    with pytest.raises(ValueError, match="Optimizer step"):
        _resume(config, incomplete)
    incomplete_state = deepcopy(state)
    del incomplete_state[DATA_PROGRESS_CHECKPOINT_KEY]["ranks"][0]["model_rng"]
    torch.save(incomplete_state, incomplete)
    with pytest.raises(ValueError, match="model RNG state"):
        _resume(config, incomplete)

    incomplete_state = deepcopy(state)
    cursor = incomplete_state[DATA_PROGRESS_CHECKPOINT_KEY]["ranks"][0]["tasks"][
        "Default"
    ]
    del cursor["systems"][0]["next_position"]
    torch.save(incomplete_state, incomplete)
    with pytest.raises(ValueError, match="Damaged training data progress"):
        _resume(config, incomplete)
    shorter = deepcopy(config)
    shorter["training"]["numb_steps"] = 2
    with pytest.raises(ValueError, match="already consumed 3"):
        _resume(shorter, checkpoint)

    # Parameter shapes cannot distinguish reordered element rows, even if
    # the caller discards the data cursors.
    for reset in (False, True):
        reordered = deepcopy(config)
        reordered["model"]["type_map"].reverse()
        reordered["training"]["reset_data_progress"] = reset
        with pytest.raises(ValueError, match="type_map"):
            _resume(reordered, checkpoint)
    # A different exclusion mask can have exactly the stored parameter shapes.
    changed = deepcopy(config)
    changed["model"]["descriptor"]["exclude_types"] = [[0, 1]]
    with pytest.raises(ValueError, match="exclusions"):
        _resume(changed, checkpoint)

    # Even complete optimizer slots cannot establish the order of two species.
    missing = tmp_path / "without_model.pt"
    metadata = state["model"]["_extra_state"].pop("model_params")
    torch.save(state, missing)
    state["model"]["_extra_state"]["model_params"] = metadata
    for mode in ("restart", "init", "finetune"):
        with pytest.raises(ValueError, match=r"missing '_extra_state\.model_params'"):
            TrainingSource.from_path(str(missing), mode=mode)

    # A deliberately unsupported version proves these paths do not restore it.
    state[DATA_PROGRESS_CHECKPOINT_KEY] = {"version": -1}
    torch.save(state, checkpoint)
    config["training"]["save_ckpt"] = "fresh/model.ckpt"
    fresh = Trainer(
        *resolve_training(
            deepcopy(config), TrainingSource.load(init_model=str(checkpoint))
        )
    )
    assert fresh.start_step == 0
    fresh.close()

    source = TrainingSource.load(finetune_model=str(checkpoint))
    tuned = Trainer(*resolve_training(config, source))
    assert tuned.start_step == 0
    tuned.close()
    assert "training.reset_data_progress is true" not in caplog.text


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("mode", ["directory", "lmdb"])
def test_relocated_restart_can_reset_only_data_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    """Resetting data after a move or a seed change preserves optimizer and EMA."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    if mode == "lmdb":
        path = tmp_path / "data.lmdb"
        _write_lmdb(path, mixed=False)
    else:
        path = tmp_path / "data"
        _write_directory(path)
    system = str(path)
    config = _config(system, mode=mode)
    config["training"].update(numb_steps=3, save_freq=3, enable_ema=True)
    # The configured seed isolates every data format from the caller's RNG.
    sampling_rng.seed(1)
    probe = Trainer(deepcopy(config))
    first = collect_training_data_progress(training_readers(probe.tasks))
    probe.close()
    sampling_rng.seed(999)
    original = Trainer(deepcopy(config))
    assert collect_training_data_progress(training_readers(original.tasks)) == first
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    changed = deepcopy(config)
    changed["training"]["seed"] = 12
    with pytest.raises(ValueError, match=r"training.seed changed"):
        _resume(changed, checkpoint)
    # A seed change invalidates sampled validation even on the same files.
    changed["training"]["reset_data_progress"] = True
    with closing(_resume(changed, checkpoint)) as resumed:
        for task in resumed.tasks.values():
            assert task.validation_data is not None
            resumed.next_batch(is_train=False, task_key=task.key)
    caplog.clear()

    state = torch.load(checkpoint, weights_only=True)
    checkpoint_optimizer = state["optimizer"]["state"]
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    relocated = path.with_name("relocated" + path.suffix)
    copytree(path, relocated)
    system = str(relocated)
    config = _config(system, mode=mode)
    config["training"].update(numb_steps=5, save_freq=3, enable_ema=True)
    assert config["training"]["reset_data_progress"] is False
    with pytest.raises(ValueError, match=r"[Pp]rogress"):
        _resume(config, checkpoint)
    assert "training.reset_data_progress is true" not in caplog.text

    config["training"]["seed"] = 12
    sampling_rng.seed(9876)
    config["training"]["save_dir"] = "reference"
    # A fresh reader supplies the independent reference for the reset streams.
    with closing(Trainer(deepcopy(config))) as fresh:
        fresh_progress = fresh._collect_data_progress()
    fresh_progress["ranks"][0]["model_rng"] = state[DATA_PROGRESS_CHECKPOINT_KEY][
        "ranks"
    ][0]["model_rng"]
    reference_path = tmp_path / "fresh_sampling.pt"
    torch.save({**state, DATA_PROGRESS_CHECKPOINT_KEY: fresh_progress}, reference_path)
    reference = _resume(config, reference_path)
    expected_lr = reference.learning_rate
    expected_optimizer = deepcopy(reference.optimizer.state_dict())
    expected_progress = collect_training_data_progress(
        training_readers(reference.tasks)
    )
    expected = _record_training(reference)
    sampling_rng.seed(9876)
    config["training"]["reset_data_progress"] = True
    config["training"]["save_dir"] = "reset"
    reset = _resume(config, checkpoint)
    assert "training.reset_data_progress is true" in caplog.text
    assert "batches may repeat" in caplog.text
    assert "Rank-local cursors cannot be remapped" not in caplog.text
    assert reset.start_step == reference.start_step == 3
    assert reset._collect_data_progress()["ranks"][0]["configured_seed"] == 12
    assert reset.learning_rate == expected_lr
    assert torch.equal(
        torch.get_rng_state(), fresh_progress["ranks"][0]["model_rng"]["cpu"]
    )
    actual_progress = collect_training_data_progress(training_readers(reset.tasks))
    assert actual_progress == expected_progress
    torch.testing.assert_close(reset.optimizer.state_dict(), expected_optimizer)
    torch.testing.assert_close(
        reset.optimizer.state_dict()["state"], checkpoint_optimizer
    )
    saved_ema = state[EMA_CHECKPOINT_KEY].copy()
    assert reset.checkpoints.ema_validation_state == saved_ema.pop("validation_state")
    torch.testing.assert_close(reset.model_ema.state_dict(), saved_ema)
    for key, value in state["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, reset.wrapper.state_dict()[key])
    _assert_records_equal(expected, _record_training(reset))
    assert reset.learning_rate == reference.learning_rate
    torch.testing.assert_close(
        reset.optimizer.state_dict(), reference.optimizer.state_dict()
    )
    torch.testing.assert_close(
        reset.model_ema.state_dict(), reference.model_ema.state_dict()
    )
    for key, value in reference.wrapper.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, reset.wrapper.state_dict()[key], rtol=1e-12, atol=1e-12
            )


@pytest.mark.usefixtures("preserve_data_rng")
def test_partial_rng_state_cannot_advance_any_rank() -> None:
    saved = torch.Generator().manual_seed(82).get_state()
    progress = {
        "world_size": 2,
        "ranks": [
            {"model_rng": {"cpu": saved, "cuda": torch.zeros(16, dtype=torch.uint8)}},
            {"model_rng": {"cpu": saved}},
        ],
    }
    before = torch.get_rng_state()
    for rank in (0, 1):
        with pytest.raises(ValueError, match="cuda model RNG state for rank 1"):
            model_rng_state(progress["ranks"], torch.device("cpu"), rank=rank)
        assert torch.equal(before, torch.get_rng_state())


@pytest.mark.usefixtures("preserve_data_rng")
def test_ddp_warmup_preserves_training_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the warmup body on CPU without invoking a compiler or NCCL."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    trainer = Trainer(_config(path, mode="directory"))
    before = collect_training_data_progress(training_readers(trainer.tasks))

    clamp = ContactClamp(["O"], support=1)
    trainer._contact_clamps = [clamp]
    contacts, edges = clamp.contacts.clone(), clamp.edges.clone()
    rng = torch.get_rng_state()
    observed = []

    def observe(module: torch.nn.Module, inputs: tuple) -> None:
        torch.rand(1)
        clamp.adopt(torch.full_like(contacts, 0.1))
        observed.append(clamp.edges.clone())

    trainer.wrapper.register_forward_pre_hook(observe)

    trainer.enable_compile = True
    with (
        patch.object(trainer, "next_batch", wraps=trainer.next_batch) as next_batch,
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "all_reduce"),
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist.distributed_c10d, "_get_default_store") as store,
    ):
        store.return_value.multi_get.return_value = [b"ready", b"ready"]
        trainer._precompile_outside_collectives()
        assert [call.kwargs["task_key"] for call in next_batch.call_args_list] == list(
            trainer.tasks
        )
        store.return_value.multi_get.return_value = [b"ready", b"failed"]
        with pytest.raises(RuntimeError, match="failed on ranks"):
            trainer._precompile_outside_collectives()
    assert observed and not torch.equal(observed[0], edges)
    torch.testing.assert_close(clamp.contacts, contacts)
    torch.testing.assert_close(clamp.edges, edges)
    assert torch.equal(torch.get_rng_state(), rng)
    assert collect_training_data_progress(training_readers(trainer.tasks)) == before
    trainer.close()


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("save_best", [True, False])
def test_full_validation_collects_training_rng_only_for_selected_live_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_best: bool
) -> None:
    """Only a selected live checkpoint requires rank-local training cursors."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"]["enable_ema"] = True
    config["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "full_val_start": 0.0,
        "validation_freq": 2,
        "save_best": save_best,
    }
    trainer = Trainer(config)
    before = collect_training_data_progress(training_readers(trainer.tasks))
    evaluations = []
    cpu_rng = torch.get_rng_state()

    reads = []

    class Batches:
        def __iter__(self) -> Iterator[object]:
            sampling_rng.random(30)
            torch.rand(1)
            reads.append(object())
            yield reads[-1]

    def compare(batch: object) -> dict[str, MetricTotal]:
        evaluations.append(batch)
        return {"mae_e_per_atom": MetricTotal(float(len(evaluations)), 1.0)}

    batches = Batches()
    for validator in (trainer.full_validator, trainer.ema_full_validator):
        monkeypatch.setattr(validator, "batches", batches)
        monkeypatch.setattr(validator, "compare", compare)
    with patch.object(
        trainer, "_collect_data_progress", wraps=trainer._collect_data_progress
    ) as collect:
        for step in (1, 2, 4):
            trainer._finish_step(step)
            assert collect.call_count == int(save_best and step >= 2)
            assert sampling_rng.get_state() == before["rng"]
            assert torch.equal(cpu_rng, torch.get_rng_state())
    assert len(reads) == 2
    assert evaluations == [reads[0], reads[0], reads[1], reads[1]]
    if save_best:
        (live_path,) = tmp_path.glob("best.ckpt.*-2.t-1.pt")
        checkpoint = torch.load(live_path, weights_only=True)
        progress = checkpoint[DATA_PROGRESS_CHECKPOINT_KEY]
        assert progress["ranks"][0].pop("cursor_digest")
        saved_rng = progress["ranks"][0].pop("model_rng")
        assert torch.equal(saved_rng["cpu"], torch.get_rng_state())
        if default_device().type == "cuda":
            assert torch.equal(
                saved_rng["cuda"], torch.cuda.get_rng_state(default_device())
            )
        assert progress == {
            "version": 2,
            "task_sampling": "synchronized",
            "world_size": 1,
            "task_rng": trainer._task_rng.bit_generator.state,
            "ranks": [{**before, "configured_seed": config["training"]["seed"]}],
        }
        (ema_path,) = tmp_path.glob("best_ema.ckpt.*-2.t-1.pt")
        ema = torch.load(ema_path, weights_only=True)
        assert DATA_PROGRESS_CHECKPOINT_KEY not in ema
    else:
        assert not list(tmp_path.glob("best*.pt"))
    trainer.close()


@pytest.mark.usefixtures("preserve_data_rng")
def test_filtered_rank_progress_restores_its_own_cursor(tmp_path: Path) -> None:
    """Local filter retries make rank zero's cursor wrong for another rank."""
    path = _create_lmdb(str(tmp_path / "filtered.lmdb"), nframes=12, natoms=2)

    def make_rank(rank: int) -> LmdbDataSystem:
        data = LmdbDataSystem(
            path,
            ["O", "H"],
            batch_size=1,
            seed=7,
            num_workers=0,
            rank=rank,
            world_size=2,
        )
        data.add_data_requirements(
            [
                DataRequirementItem(
                    "pair_margin", 1, default=2.0, source_policy="derived"
                )
            ]
        )
        return data

    def read(data: LmdbDataSystem) -> np.ndarray:
        batch = next_training_batch(data, filter_enabled=True, task_key="Default")
        return batch["coord"]

    progress = []
    for rank in range(2):
        with closing(make_rank(rank)) as data:
            read(data)
            local = collect_training_data_progress({"Default": data})
            expected = [read(data) for _ in range(4)]
        with closing(make_rank(rank)) as restored:
            restore_training_data_progress({"Default": restored}, local)
            for want in expected:
                np.testing.assert_array_equal(want, read(restored))
        progress.append(local["tasks"])
    assert progress[0] != progress[1]


@pytest.mark.usefixtures("preserve_data_rng")
def test_restart_validates_padded_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarted full validation normalizes padded non-periodic frames by real atoms."""
    from tests.cases.sources.npy import (
        write_system,
    )

    monkeypatch.chdir(tmp_path)
    # Four slots per frame force the two padded frames into separate test chunks.
    monkeypatch.setenv("DP_TEST_CHUNK_ATOMS", "4")
    data = tmp_path / "data"
    _write_directory(data)

    padded = tmp_path / "padded"
    coords = np.array(
        [
            [0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 5.0, 5.0, 5.0, -5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.2, 0.0, 6.0, 6.0, 6.0],
        ],
        dtype=np.float64,
    )
    types = np.array([[0, 1, -1, -1], [0, 1, 1, -1]], dtype=np.int32)
    ref_energy = np.array([[10.0], [12.0]], dtype=np.float64)
    # Sentinel forces on vacant slots verify that padded atoms do not enter F metrics.
    ref_force = np.zeros((2, 4, 3), dtype=np.float64)
    ref_force[0, 2:, :] = 9999.0
    ref_force[1, 3:, :] = 9999.0
    write_system(
        padded,
        np.array([0, 1, 0, 1]),
        [
            {
                "coord": coords,
                "real_atom_types": types,
                "energy": ref_energy,
                "force": ref_force.reshape(2, 12),
            }
        ],
        type_map=["O", "H"],
    )
    (padded / "nopbc").touch()

    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    config["training"]["validation_data"] = {
        "systems": [str(padded)],
        "batch_size": 2,
        "numb_btch": 1,
    }
    config["validating"] = {
        "full_validation": True,
        "full_val_start": 3,
        "validation_freq": 1,
        "validation_metric": "F:MAE",
        "save_best": True,
        "max_best_ckpt": 1,
    }
    Trainer(deepcopy(config)).run()
    log = Path("val.log")
    initial_rows = {
        int(parts[0]): parts
        for line in log.read_text().splitlines()
        if (parts := line.split()) and parts[0].isdigit()
    }
    (best,) = tmp_path.glob("best.ckpt.*-3.t-*.pt")
    prior_log = "# step E F\n3 500 1\n"
    log.write_text(prior_log)
    config["training"]["numb_steps"] = 5
    source_bytes = best.read_bytes()
    continued = _resume(config, best)
    continued.run()
    assert best.read_bytes() == source_bytes

    text = log.read_text()
    assert text.startswith(prior_log)
    assert text.count("E is the energy per included atom.") == 1
    resumed_rows = {
        int(parts[0]): parts
        for line in text[len(prior_log) :].splitlines()
        if (parts := line.split()) and parts[0].isdigit()
    }
    assert set(resumed_rows) == {4, 5}
    (record,) = continued.full_validator.topk_records
    (selected,) = tmp_path.glob(f"best.ckpt.{record.file_id}-*.pt")
    selected_step = record.step
    candidates = {**initial_rows, **resumed_rows}
    row = candidates[selected_step]
    assert float(row[3]) == min(float(cols[3]) for cols in candidates.values())

    # Compare the logged metrics against unpadded evaluation of the selected model.
    energy_errors = []
    force_errors = []
    with infer.open_session(selected) as model:
        for i, atom_types in enumerate(types):
            real = atom_types >= 0
            frame = AtomicFrames(
                coords[i].reshape(-1, 3)[real], atom_types[real], type_map=("O", "H")
            )
            prediction = model.predict(frame, outputs=("energy", "force"))
            error = prediction["energy"].item() - ref_energy[i, 0]
            energy_errors.append(abs(error) / real.sum())
            force_errors.append(np.abs(prediction["force"][0] - ref_force[i, real]))
    energy_per_atom = np.asarray(energy_errors) * 1000.0
    force_components = np.concatenate(force_errors) * 1000.0
    assert float(row[1]) == pytest.approx(float(np.mean(energy_per_atom)), rel=2e-4)
    assert float(row[2]) == pytest.approx(
        float(np.sqrt(np.mean(energy_per_atom**2))), rel=2e-4
    )
    assert float(row[3]) == pytest.approx(float(np.mean(force_components)), rel=2e-4)
    assert float(row[4]) == pytest.approx(
        float(np.sqrt(np.mean(force_components**2))), rel=2e-4
    )
    assert row[5] == "nan" and row[6] == "nan"

    config["training"]["save_dir"] = "replay"
    selected_trainer = _resume(config, selected)
    try:
        assert selected_trainer.start_step == selected_step
    finally:
        selected_trainer.close()


@pytest.mark.usefixtures("preserve_data_rng")
@pytest.mark.parametrize("nested", [False, True])
def test_restart_preserves_best_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    training = config["training"]
    training.update(numb_steps=3, save_freq=3)
    directory = Path("runs") if nested else tmp_path
    if nested:
        training.update(save_ckpt="runs/model.ckpt", save_dir="")
    config["validating"] = {
        "full_validation": True,
        "full_val_start": 3,
        "validation_freq": 3,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    Trainer(deepcopy(config)).run()
    (best,) = directory.glob("best.ckpt.*-3.t-*.pt")
    saved = best.read_bytes()
    training["numb_steps"] = 6 if nested else 4
    if not nested:
        training["save_dir"] = str(tmp_path / "new")
        config["validating"]["save_best_dir"] = str(tmp_path)
    resumed = _resume(config, best)
    assert resumed.start_step == 3
    assert resumed.full_validator.store.directory.resolve() == directory.resolve()
    resumed.run()
    (record,) = resumed.full_validator.topk_records
    (selected,) = directory.glob(f"best.ckpt.{record.file_id}-*.pt")
    assert set(directory.glob("best.ckpt.*.pt")) == {best, selected}
    assert not (directory / "model.ckpt.best").exists()
    assert best.read_bytes() == saved


@pytest.mark.usefixtures("preserve_data_rng")
def test_sampled_validation_stream(training_config: dict, tmp_path: Path) -> None:
    """Interleaved displays resume the same source and frame order as one sweep."""
    other = tmp_path / "other"
    _write_directory(other)
    validation = training_config["training"]["validation_data"]
    validation["systems"].append(str(other))
    validation["numb_btch"] = 1

    def draws(trainer: Trainer, count: int, *, split: bool) -> list[tuple[int, float]]:
        reader = trainer.tasks["Default"].validation_data
        read = reader.get_batch
        observed = []

        def record() -> dict:
            batch = read()
            observed.append((batch["sid"], float(batch["energy"].item())))
            return batch

        with patch.object(reader, "get_batch", record):
            for _ in range(count):
                if split:
                    trainer._validation_metrics(trainer.learning_rate)
                else:
                    trainer.next_batch(is_train=False)
        return observed

    with closing(Trainer(deepcopy(training_config))) as reference:
        expected = draws(reference, 12, split=False)
    assert {sid for sid, _ in expected} == {0, 1}
    with closing(Trainer(deepcopy(training_config))) as trainer:
        before = sampling_rng.get_state()
        assert draws(trainer, 7, split=True) == expected[:7]
        assert before == sampling_rng.get_state()
        trainer.save_checkpoint(0)
    with closing(_resume(training_config, "model.ckpt-0.pt")) as resumed:
        assert draws(resumed, 5, split=True) == expected[7:]


def test_restart_uses_checkpoint_reference_conditions(training_config: dict) -> None:
    """Moving an energy table preserves the isolated states and next update."""
    config = training_config
    model = config["model"] = copy.deepcopy(_MODEL_DPA4)
    model["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0, 1])
    model["fitting_net"].update(vacuum_ref=True, neuron=[16])
    table = Path("atoms.json")
    entries = {"O": {"value": -2.0, "charge": 0, "multiplicity": 3}, "H": -1.0}
    table.write_text(json.dumps(entries))
    model["preset_out_bias"] = {"energy": str(table)}
    config["training"].update(numb_steps=2, save_freq=1)
    with pytest.raises(ValueError, match="conflicts with input"):
        run(copy.deepcopy(config), output=str(table))
    assert json.loads(table.read_text()) == entries
    continuous = Trainer(*resolve_training(copy.deepcopy(config)))
    continuous.run()

    source = TrainingSource.load(restart_model="model.ckpt-1.pt")
    table.rename("moved.json")
    config["training"]["save_dir"] = "replay"
    resumed = Trainer(*resolve_training(copy.deepcopy(config), source))
    resumed.run()
    torch.testing.assert_close(
        resumed.tasks["Default"].model.state_dict(),
        continuous.tasks["Default"].model.state_dict(),
    )
    torch.testing.assert_close(
        resumed.optimizer.state_dict()["state"],
        continuous.optimizer.state_dict()["state"],
    )
    entries["O"]["multiplicity"] = 5
    model["preset_out_bias"] = {"energy": entries}
    with pytest.raises(ValueError, match="preset_out_bias differs"):
        resolve_training(config, source)


def test_bounded_neighbors_persist_across_restart(water: dict) -> None:
    """Automatic search honors the explicit limit recorded by a bounded descriptor."""
    water["model"] = se_a_water_model()
    water["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
    config, _ = resolve_training(water)
    with patch(
        "deepmd.execution.search.nvalchemi_availability.is_nv_available",
        return_value=False,
    ):
        trainer = Trainer(copy.deepcopy(config))
    task = trainer.tasks["Default"]
    assert task.model.neighbor_graph_method == "dense"
    descriptor = task.model.atomic_model.descriptor
    assert descriptor.uses_full_neighbors()
    descriptor.select_ranked_neighbors()
    trainer.run()

    config["training"].update(numb_steps=2, save_freq=2)
    resumed = Trainer(
        *resolve_training(config, TrainingSource.load(restart_model="model.ckpt.pt"))
    )
    model = resumed.tasks["Default"].model
    assert not model.atomic_model.descriptor.uses_full_neighbors()
    assert model.neighbor_graph_method == "auto"
    resumed.run()
    assert Path("model.ckpt-2.pt").is_file()


def _logged_steps(path: str = "lcurve.out") -> list[int]:
    with open(path) as curve:
        return [int(line.split()[0]) for line in curve if not line.startswith("#")]


def test_checkpoint_retention_and_ema_restart(water: dict) -> None:
    """Only live weights resume training. The EMA alias points to a deployment model."""
    directory = Path("ckpts")
    directory.mkdir()
    for step in (900, 1000):
        (directory / f"model.ckpt-{step}.pt").touch()
    water["training"].update(
        numb_steps=3,
        save_dir=str(directory),
        ckpt_keep_ratio=0.5,
        disp_freq=1,
        enable_ema=True,
        ema_decay=0.9,
        neighbor_graph_method="dense",
    )
    config, _ = resolve_training(water)
    trainer = Trainer(copy.deepcopy(config))
    assert trainer.tasks["Default"].model.neighbor_graph_method == "dense"
    trainer.run()
    for prefix in ("model", "model_ema"):
        steps = {2, 3, 900, 1000} if prefix == "model" else {2, 3}
        assert set(directory.glob(f"{prefix}.ckpt-*.pt")) == {
            directory / f"{prefix}.ckpt-{step}.pt" for step in steps
        }
        alias = Path(f"{prefix}.ckpt.pt")
        assert alias.is_file()
        if platform.system() != "Windows":
            assert alias.resolve() == directory.resolve() / f"{prefix}.ckpt-3.pt"
    saved = directory / "model.ckpt-3.pt"
    live = read(saved, include_progress=True)
    deployment = read("model_ema.ckpt.pt", include_progress=True)
    assert live.progress is not None and "ema" in live.progress
    assert deployment.progress == {}
    assert any(
        not torch.equal(value, live.state[key])
        for key, value in deployment.state.items()
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value)
    )
    # A replacement under a recorded name belongs to a different writer.
    replaced = directory / "model.ckpt-2.pt"
    identical = replaced.read_bytes()
    replacement = directory / "other.pt"
    replacement.write_bytes(identical)
    replacement.replace(replaced)
    config["training"]["numb_steps"] = 4
    resumed = Trainer(
        *resolve_training(
            copy.deepcopy(config), TrainingSource.load(restart_model=str(saved))
        )
    )
    assert resumed.start_step == 3
    assert resumed.learning_rate == pytest.approx(
        resumed.lr_schedule.value(3), abs=1e-10
    )
    torch.testing.assert_close(
        resumed.model_ema.shadow_params, trainer.model_ema.shadow_params, atol=0, rtol=0
    )
    resumed.run()
    assert _logged_steps() == [1, 2, 3, 4]
    assert replaced.read_bytes() == identical
    assert saved.is_file()
    assert not (directory / "model_ema.ckpt-2.pt").exists()
    assert (directory / "model_ema.ckpt-3.pt").is_file()

    config["training"].update(numb_steps=1, max_ckpt_keep=1, ckpt_keep_ratio=None)
    with pytest.raises(ValueError, match="conflicts with a checkpoint"):
        Trainer(
            *resolve_training(
                copy.deepcopy(config), TrainingSource.load(init_model=str(saved))
            )
        )
    initial = Path("initial.pt")
    initial.write_bytes(saved.read_bytes())
    fresh = Trainer(
        *resolve_training(config, TrainingSource.load(init_model=str(initial)))
    )
    assert fresh.start_step == 0
    assert not fresh.optimizer.state
    existing = set(directory.glob("model.ckpt-*.pt"))
    fresh.run()
    assert _logged_steps() == [1]
    assert set(directory.glob("model.ckpt-*.pt")) == existing | {
        directory / "model.ckpt-1.pt"
    }


def test_compiled_restart(water: dict) -> None:
    """Resume eager weights with compilation, reload the result and continue."""
    water["model"] = se_a_water_model()
    water["training"].update(numb_steps=3, disp_freq=1, save_freq=1)
    config, _ = resolve_training(water)
    reference = copy.deepcopy(config)
    reference["training"].update(save_ckpt="eager", disp_file="eager.out")
    Trainer(reference).run()
    config["training"]["enable_compile"] = True
    for step, checkpoint in enumerate(("eager-1.pt", "first-2.pt"), start=1):
        prefix = "first" if step == 1 else "second"
        config["training"].update(save_ckpt=prefix, disp_file=f"{prefix}.out")
        source = TrainingSource.load(restart_model=checkpoint)
        trainer = Trainer(*resolve_training(copy.deepcopy(config), source))
        task = trainer.tasks["Default"]
        assert task.model is trainer.wrapper.model[task.key]
        assert trainer.start_step == step
        assert trainer.learning_rate == pytest.approx(
            trainer.lr_schedule.value(step), abs=1e-10
        )
        trainer.run()
        assert task.executor._graphs
        assert _logged_steps(f"{prefix}.out") == list(range(step + 1, 4))
        expected = torch.load(
            f"eager-{step + 1}.pt", map_location="cpu", weights_only=True
        )
        actual = torch.load(
            f"{prefix}-{step + 1}.pt", map_location="cpu", weights_only=True
        )
        for key, tensor in expected["model"].items():
            if isinstance(tensor, torch.Tensor):
                torch.testing.assert_close(
                    actual["model"][key], tensor, rtol=1e-10, atol=1e-10
                )
        torch.testing.assert_close(
            actual["optimizer"]["state"],
            expected["optimizer"]["state"],
            rtol=1e-10,
            atol=1e-10,
        )
    reference["training"].update(save_ckpt="reload/eager", disp_file="reload/eager.out")
    with closing(Trainer(reference)) as eager:
        eager.wrapper.load_state_dict(actual["model"], strict=True)
