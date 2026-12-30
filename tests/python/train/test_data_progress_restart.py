# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training-stream continuity through checkpoint restoration."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from shutil import (
    copyfile,
    copytree,
)
from typing import (
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import h5py
import numpy as np
import pytest
import torch
import torch.distributed as dist

from deepmd.data.batch import (
    next_training_batch,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.data.lmdb.system import (
    LmdbDataSystem,
)
from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    collect_training_data_progress,
    restore_training_data_progress,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train import run as training_module
from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.prepare.finetune import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.progress.storage import (
    EMA_CHECKPOINT_KEY,
)
from deepmd.train.run import (
    Trainer,
)
from deepmd.train.tasks import (
    TrainingTask,
    training_readers,
)
from deepmd.train.workflow import (
    get_trainer,
)
from deepmd.utils import random as dp_random
from deepmd.utils.argcheck import (
    normalize,
)

from ...cases.lmdb import (
    _create_lmdb,
)
from ...cases.restart import (
    _assert_records_equal,
    _config,
    _record_training,
    _write_directory,
    _write_lmdb,
)


def _write_hdf5(path: Path) -> None:
    """Store the directory fixture in a single HDF5 system."""
    directory = path.with_suffix("")
    _write_directory(directory)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("system/type.raw", data=[0, 1, 1])
        handle.create_dataset("system/type_map.raw", data=[b"O", b"H"])
        for array in directory.glob("set.*/*.npy"):
            handle.create_dataset(
                "system/" + array.relative_to(directory).as_posix(), data=np.load(array)
            )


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
        for lmdb_path in lmdb_paths:
            _write_lmdb(lmdb_path, mixed=False)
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
    dp_random.seed(19)
    uninterrupted = get_trainer(deepcopy(config))
    if mode in {"ragged", "hessian"}:
        sources = training_readers(uninterrupted.tasks)
        assert sources["first"]._reader.ragged_batches == (mode == "ragged")
        assert sources["second"]._reader.ragged_batches
    expected = _record_training(uninterrupted)
    checkpoint = tmp_path / "model.ckpt-5.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    # Restart construction and fresh validation readers may consume different
    # random draws; none may leak into the resumed training stream.
    dp_random.seed(9876)
    restarted = get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert restarted.start_step == 5
    actual = _record_training(restarted)
    _assert_records_equal(expected[5:], actual)
    assert restarted.scheduler.get_last_lr() == uninterrupted.scheduler.get_last_lr()
    torch.testing.assert_close(
        restarted.optimizer.state_dict()["state"],
        uninterrupted.optimizer.state_dict()["state"],
        rtol=1e-12,
        atol=1e-12,
    )
    for key, value in uninterrupted._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, restarted._unwrapped.state_dict()[key], rtol=1e-12, atol=1e-12
            )


def test_restart_frozen_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A restart preserves the recorded residual updates of a frozen descriptor."""
    from ...cases.multitask import (
        _descriptor_dpa3,
    )

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["model"]["descriptor"] = {**_descriptor_dpa3, "trainable": False, "seed": 1}
    config["training"].update(numb_steps=3, save_freq=1)
    config = normalize(config)
    get_trainer(deepcopy(config)).run()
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
    torch.save(first, "legacy.pt")
    get_trainer(deepcopy(config), restart_model="legacy.pt").run()
    assert "trainable=False" in caplog.text
    resumed = torch.load("model.ckpt-2.pt", weights_only=True)
    assert resumed["optimizer_parameters"] == slots
    assert any(
        not torch.equal(first["model"][name], resumed["model"][name])
        for index in residuals
        for name in slots[index][0]
    )

    # Checkpoints without explicit gradient flags still carry Adam moments.
    # Continuing from them must produce the same next update on active slots.
    expected = torch.load("model.ckpt-3.pt", weights_only=True)
    assert any(index in resumed["optimizer"]["state"] for index in residuals)
    resumed.pop("optimizer_parameters")
    torch.save(resumed, "no_flags.pt")
    get_trainer(deepcopy(config), restart_model="no_flags.pt").run()
    actual = torch.load("model.ckpt-3.pt", weights_only=True)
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
    with pytest.raises(ValueError, match="trainability"):
        get_trainer(deepcopy(config), restart_model="partial.pt")


def test_restart_preserves_spin_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart compares the effective spin inputs on every task."""
    from ...cases.finetune import (
        _native_spin_config,
    )

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    for folder in path.glob("set.*"):
        np.save(folder / "spin.npy", np.ones((2, 9)))
    config = _config(path, mode="directory")
    tasks = config["model"]["model_dict"]
    tasks["first"]["spin"] = {"use_spin": ["O"], "virtual_scale": [0.314]}
    tasks["second"] = _native_spin_config("dpa4c", [False, True])
    tasks["second"]["type_map"] = ["O", "H"]
    config["training"].update(numb_steps=1, save_freq=1)
    config = normalize(config, multi_task=True)
    get_trainer(deepcopy(config)).run()
    checkpoint = str(tmp_path / "model.ckpt-1.pt")

    tasks = config["model"]["model_dict"]
    tasks["first"]["spin"].update(use_spin=[0], virtual_scale=[0.314, 0.5])
    tasks["second"]["spin"]["use_spin"] = ["H"]
    resumed = get_trainer(deepcopy(config), restart_model=checkpoint)
    resumed._close_data_systems()
    assert resumed.start_step == 1
    for task, change in (
        ("first", {"use_spin": ["H"]}),
        ("first", {"virtual_scale": 0.25}),
        ("second", {"use_spin": [True, False]}),
    ):
        changed = deepcopy(config)
        changed["model"]["model_dict"][task]["spin"].update(change)
        with pytest.raises(ValueError, match=rf"{task}.*spin\.use_spin"):
            get_trainer(changed, restart_model=checkpoint)


@pytest.mark.skipif(DEVICE.type != "cuda", reason="CUDA training precision")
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
    caplog.set_level("INFO", logger=training_module.__name__)
    get_trainer(deepcopy(config)).run()
    (notice,) = [m for m in caplog.messages if "Hessian supervision" in m]
    assert "AMP autocast" in notice and "TF32" in notice
    assert "first" in notice and "second" not in notice

    caplog.clear()
    resumed = get_trainer(config, restart_model=str(tmp_path / "model.ckpt-1.pt"))
    try:
        assert resumed.start_step == resumed.training_amp.cutoff_step
        assert "Hessian supervision" not in caplog.text
    finally:
        resumed._close_data_systems()


@pytest.mark.parametrize("explicit_best_dir", [False, True])
def test_best_validation_checkpoint_resumes_training(
    tmp_path, monkeypatch, explicit_best_dir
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
    original = get_trainer(deepcopy(config))
    expected = _record_training(original)
    if not explicit_best_dir:
        retained = {p: p.read_bytes() for p in directory.glob("*.pt")}
        assert any(p.name.startswith("best_ema") for p in retained)
        other = deepcopy(config)
        other["training"]["save_ckpt"] = "second.ckpt"
        for save_best in (True, False):
            other["validating"]["save_best"] = save_best
            get_trainer(deepcopy(other))._close_data_systems()
            assert all(p.read_bytes() == contents for p, contents in retained.items())
    checkpoint = next(directory.glob("best.ckpt-3.t-*.pt"))
    restarted = get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert restarted.start_step == 3
    _assert_records_equal(expected[3:], _record_training(restarted))


def test_legacy_init_finetune_and_deployment(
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
    trainer = get_trainer(deepcopy(config))
    assert trainer.start_step == 0
    trainer.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    ema_state = torch.load(tmp_path / "model_ema.ckpt-3.pt", weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY not in ema_state
    assert "optimizer" not in ema_state
    assert "optimizer_parameters" not in ema_state
    legacy = tmp_path / "legacy.pt"
    state.pop(DATA_PROGRESS_CHECKPOINT_KEY)
    state.pop("optimizer_parameters")
    torch.save(state, legacy)
    restarted = get_trainer(deepcopy(config), restart_model=str(legacy))
    assert restarted.start_step == 3
    restarted._close_data_systems()
    # Parameter shapes cannot distinguish reordered element rows. Even an
    # absent or intentionally discarded data cursor must preserve this check.
    for source_path, reset in ((legacy, False), (checkpoint, True)):
        reordered = deepcopy(config)
        reordered["model"]["type_map"].reverse()
        reordered["training"]["reset_data_progress"] = reset
        with pytest.raises(ValueError, match="type_map"):
            get_trainer(reordered, restart_model=str(source_path))
    # A deliberately unsupported version proves these paths do not restore it.
    state[DATA_PROGRESS_CHECKPOINT_KEY] = {"version": -1}
    torch.save(state, checkpoint)
    fresh = get_trainer(deepcopy(config), init_model=str(checkpoint))
    assert fresh.start_step == 0
    fresh._close_data_systems()

    source = TrainingSource.load(finetune_model=str(checkpoint))
    config["model"], links = get_finetune_rules(source, config["model"])
    tuned = get_trainer(config, source=source, finetune_links=links)
    assert tuned.start_step == 0
    tuned._close_data_systems()
    assert "training.reset_data_progress is true" not in caplog.text


@pytest.mark.parametrize("mode", ["directory", "hdf5", "lmdb"])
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
    elif mode == "hdf5":
        path = tmp_path / "data.h5"
        _write_hdf5(path)
    else:
        path = tmp_path / "data"
        _write_directory(path)
    system = str(path) + ("#/system" if mode == "hdf5" else "")
    config_mode = "lmdb" if mode == "lmdb" else "directory"
    config = _config(system, mode=config_mode)
    config["training"].update(numb_steps=3, save_freq=3, enable_ema=True)
    # The configured seed isolates every data format from the caller's RNG.
    dp_random.seed(1)
    probe = get_trainer(deepcopy(config))
    first = collect_training_data_progress(training_readers(probe.tasks))
    probe._close_data_systems()
    dp_random.seed(999)
    original = get_trainer(deepcopy(config))
    assert collect_training_data_progress(training_readers(original.tasks)) == first
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    changed = deepcopy(config)
    changed["training"]["seed"] = 12
    with pytest.raises(ValueError, match=r"training.seed changed"):
        get_trainer(changed, restart_model=str(checkpoint))

    state = torch.load(checkpoint, weights_only=True)
    checkpoint_optimizer = state["optimizer"]["state"]
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    legacy_state = deepcopy(state)
    del legacy_state[DATA_PROGRESS_CHECKPOINT_KEY]
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy_state, legacy_path)

    relocated = path.with_name("relocated" + path.suffix)
    if mode == "hdf5":
        copyfile(path, relocated)
    else:
        copytree(path, relocated)
    system = str(relocated) + ("#/system" if mode == "hdf5" else "")
    config = _config(system, mode=config_mode)
    config["training"].update(numb_steps=5, save_freq=3, enable_ema=True)
    assert config["training"]["reset_data_progress"] is False
    with pytest.raises(ValueError, match=r"[Pp]rogress"):
        get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert "training.reset_data_progress is true" not in caplog.text

    config["training"]["seed"] = 12
    dp_random.seed(9876)
    legacy = get_trainer(deepcopy(config), restart_model=str(legacy_path))
    expected_lr = legacy.scheduler.get_last_lr()
    expected_optimizer = deepcopy(legacy.optimizer.state_dict())
    expected_progress = collect_training_data_progress(training_readers(legacy.tasks))
    expected = _record_training(legacy)
    dp_random.seed(9876)
    config["training"]["reset_data_progress"] = True
    reset = get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert "training.reset_data_progress is true" in caplog.text
    assert "Batches may repeat" in caplog.text
    assert "exact data-order continuation is unavailable" in caplog.text
    assert reset.start_step == legacy.start_step == 3
    assert reset._collect_data_progress()["configured_seed"] == 12
    assert reset.scheduler.get_last_lr() == expected_lr
    actual_progress = collect_training_data_progress(training_readers(reset.tasks))
    assert actual_progress == expected_progress
    torch.testing.assert_close(reset.optimizer.state_dict(), expected_optimizer)
    torch.testing.assert_close(
        reset.optimizer.state_dict()["state"], checkpoint_optimizer
    )
    torch.testing.assert_close(reset.model_ema.state_dict(), state[EMA_CHECKPOINT_KEY])
    for key, value in state["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, reset._unwrapped.state_dict()[key])
    _assert_records_equal(expected, _record_training(reset))
    assert reset.scheduler.get_last_lr() == legacy.scheduler.get_last_lr()
    torch.testing.assert_close(
        reset.optimizer.state_dict(), legacy.optimizer.state_dict()
    )
    torch.testing.assert_close(
        reset.model_ema.state_dict(), legacy.model_ema.state_dict()
    )
    for key, value in legacy._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, reset._unwrapped.state_dict()[key], rtol=1e-12, atol=1e-12
            )


def test_changed_world_size_retains_legacy_optimizer_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A changed topology keeps native restart state, but not saved data order."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    original = get_trainer(deepcopy(config))
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    state = torch.load(checkpoint, weights_only=True)
    checkpoint_optimizer = state["optimizer"]["state"]
    progress = state.pop(DATA_PROGRESS_CHECKPOINT_KEY)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(state, legacy_path)
    # Exercise the topology fallback at the native checkpoint-load boundary.
    progress.update(world_size=2, ranks=progress["ranks"] * 2)
    state[DATA_PROGRESS_CHECKPOINT_KEY] = progress
    changed_path = tmp_path / "changed-world.pt"
    torch.save(state, changed_path)
    config["training"]["numb_steps"] = 6

    dp_random.seed(9876)
    legacy = get_trainer(deepcopy(config), restart_model=str(legacy_path))
    expected_lr = legacy.scheduler.get_last_lr()
    expected = _record_training(legacy)
    dp_random.seed(9876)
    changed = get_trainer(deepcopy(config), restart_model=str(changed_path))
    assert "world size changed from 2 to 1" in caplog.text
    assert "exact data-order continuation is unavailable" in caplog.text
    assert changed.start_step == 3
    assert changed.scheduler.get_last_lr() == expected_lr
    torch.testing.assert_close(
        changed.optimizer.state_dict()["state"], checkpoint_optimizer
    )
    for key, value in state["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, changed._unwrapped.state_dict()[key])
    _assert_records_equal(expected, _record_training(changed))
    for key, value in legacy._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, changed._unwrapped.state_dict()[key])


def test_ddp_warmup_preserves_training_progress(tmp_path, monkeypatch) -> None:
    """Exercise the warmup body on CPU without invoking a compiler or NCCL."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    trainer = get_trainer(_config(path, mode="directory"))
    before = collect_training_data_progress(training_readers(trainer.tasks))

    class DDPWrapper:
        def __init__(self, module):
            self.module = module

    trainer.wrapper = DDPWrapper(trainer.wrapper)
    trainer.enable_compile = True
    with (
        patch.object(torch.nn.parallel, "DistributedDataParallel", DDPWrapper),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist.distributed_c10d, "_get_default_store") as store,
    ):
        store.return_value.add.return_value = 2
        trainer._precompile_outside_collectives()
    assert collect_training_data_progress(training_readers(trainer.tasks)) == before
    trainer._close_data_systems()


@pytest.mark.parametrize("rank", [0, 1])
def test_every_rank_joins_periodic_final_and_bias_saves(
    tmp_path, monkeypatch, rank
) -> None:
    """Run the native loop; only checkpoint boundaries gather rank cursors."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3,
        save_freq=2,
        disp_training=False,
        change_bias_after_training=True,
        enable_ema=True,
    )
    trainer = get_trainer(config)
    trainer.is_distributed = True
    trainer.rank = rank
    trainer.world_size = 2
    trainer._change_bias_after_training = Mock()
    gathered = []
    collectives = []

    def gather(ranks, local):
        if isinstance(local, bool):
            collectives.append("preflight")
        else:
            collectives.append("progress")
            gathered.append(deepcopy(local))
        ranks[:] = [deepcopy(local), deepcopy(local)]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(trainer, "_broadcast_value_from_rank0", lambda value: value)
    steps = []
    save = trainer.save_checkpoint

    def record_save(step):
        steps.append(step)
        save(step)

    trainer.save_checkpoint = record_save
    trainer.run()
    assert steps == [2, 3, 3]
    assert len(gathered) == 3  # No per-batch or EMA-snapshot gather.
    assert collectives == ["preflight", "progress"] * 3
    trainer._change_bias_after_training.assert_called_once()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    assert checkpoint.exists() == (rank == 0)
    if rank == 0:
        progress = torch.load(checkpoint, weights_only=True)[
            DATA_PROGRESS_CHECKPOINT_KEY
        ]
        model_rng = gathered[-1].pop("model_rng")
        for local in progress["ranks"]:
            torch.testing.assert_close(local.pop("model_rng"), model_rng)
        assert progress == {
            "version": 1,
            "world_size": 2,
            "configured_seed": config["training"]["seed"],
            "task_rng": trainer._task_rng.bit_generator.state,
            "ranks": [gathered[-1]] * 2,
        }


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
    trainer = get_trainer(config)
    before = collect_training_data_progress(training_readers(trainer.tasks))
    evaluations = []

    def evaluate() -> dict[str, float]:
        dp_random.random(30)
        evaluations.append(len(evaluations) + 1)
        return {"mae_e_per_atom": float(evaluations[-1])}

    for validator in (trainer.full_validator, trainer.ema_full_validator):
        monkeypatch.setattr(validator, "evaluate_all_systems", evaluate)
    with patch.object(
        trainer, "_collect_data_progress", wraps=trainer._collect_data_progress
    ) as collect:
        for step in (1, 2, 4):
            trainer.run_full_validation(display_step=step)
            assert collect.call_count == int(save_best and step >= 2)
            assert dp_random.get_state() == before["rng"]
    assert len(evaluations) == 4
    if save_best:
        checkpoint = torch.load("best.ckpt-2.t-1.pt", weights_only=True)
        progress = checkpoint[DATA_PROGRESS_CHECKPOINT_KEY]
        saved_rng = progress["ranks"][0].pop("model_rng")
        assert torch.equal(saved_rng["cpu"], torch.get_rng_state())
        if DEVICE.type == "cuda":
            assert torch.equal(saved_rng["cuda"], torch.cuda.get_rng_state(DEVICE))
        assert progress == {
            "version": 1,
            "world_size": 1,
            "configured_seed": config["training"]["seed"],
            "task_rng": trainer._task_rng.bit_generator.state,
            "ranks": [before],
        }
        ema = torch.load("best_ema.ckpt-2.t-1.pt", weights_only=True)
        assert DATA_PROGRESS_CHECKPOINT_KEY not in ema
    else:
        assert not list(tmp_path.glob("best*.pt"))
    trainer._close_data_systems()


def _progress_trainer(
    *,
    world_size: int,
    rank: int = 0,
    sampling: str = "synchronized",
    seed: int = 19,
    readers: dict[str, Any] | None = None,
) -> Trainer:
    """Isolate rank-local checkpoint restoration from statistics and prefetch."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = rank
    trainer.world_size = world_size
    trainer.is_distributed = world_size > 1
    trainer.task_sampling = sampling
    trainer._configured_data_seed = seed
    trainer._task_rng = np.random.default_rng(seed)
    trainer.tasks = {
        key: TrainingTask(key, torch.nn.Module(), EnergyLoss(1.0), training_data=data)
        for key, data in (readers or {}).items()
    }
    return trainer


def test_filtered_rank_progress_restores_its_own_cursor(tmp_path, monkeypatch) -> None:
    """Local filter retries make rank zero's cursor wrong for another rank."""
    path = _create_lmdb(str(tmp_path / "filtered.lmdb"), nframes=12, natoms=2)

    def make_rank(rank):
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
        trainer = _progress_trainer(
            world_size=2, rank=rank, seed=7, readers={"Default": data}
        )
        return trainer, data

    def read(data):
        return next_training_batch(data, filter_enabled=True, task_key="Default")

    originals = [make_rank(rank) for rank in range(2)]
    for _, data in originals:
        read(data)
    progress = [
        collect_training_data_progress(training_readers(trainer.tasks))
        for trainer, _ in originals
    ]
    assert progress[0]["tasks"] != progress[1]["tasks"]

    def gather(ranks, local):
        ranks[:] = deepcopy(progress)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    checkpoint = tmp_path / "progress.pt"
    torch.save(originals[0][0]._collect_data_progress(), checkpoint)
    envelope = torch.load(checkpoint, weights_only=True)
    for rank, (_, data) in enumerate(originals):
        expected = [read(data)["coord"] for _ in range(4)]
        restored, restored_data = make_rank(rank)
        local_progress = restored._prepare_data_progress(envelope)
        restore_training_data_progress(training_readers(restored.tasks), local_progress)
        actual = [read(restored_data)["coord"] for _ in range(4)]
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(want, got)
        data.close()
        restored_data.close()


@pytest.mark.parametrize("saved_size,current_size,rank", [(1, 2, 0), (2, 3, 2)])
def test_changed_world_size_leaves_data_and_rng_untouched(
    caplog, saved_size, current_size, rank
) -> None:
    """Topology fallback neither remaps a cursor nor restores another rank's RNG."""
    source = Mock()
    source.state_dict.return_value = {"cursor": 11}
    readers = {"Default": source}
    trainer = _progress_trainer(
        world_size=current_size, rank=rank, seed=7, readers=readers
    )
    task_rng_state = deepcopy(trainer._task_rng.bit_generator.state)
    local = collect_training_data_progress(readers)
    local["tasks"]["Default"] = {"cursor": 99}
    progress = {"version": 1, "world_size": saved_size, "ranks": [local] * saved_size}
    dp_random.random(5)
    before = collect_training_data_progress(readers)
    with patch("deepmd.train.run.prepare_training_data_schedule") as restore:
        trainer._prepare_data_progress(progress)
    restore.assert_not_called()
    source.load_state_dict.assert_not_called()
    assert collect_training_data_progress(readers) == before
    assert trainer._task_rng.bit_generator.state == task_rng_state
    assert ("Checkpoint world size changed" in caplog.text) == (rank == 0)


@pytest.mark.parametrize("rank", [0, 1])
def test_explicit_reset_leaves_every_task_and_rng_untouched(caplog, rank) -> None:
    """An explicit reset does not even invoke a task or shared RNG restore."""
    sources = {"first": Mock(), "second": Mock()}
    for index, source in enumerate(sources.values()):
        source.state_dict.return_value = {"cursor": index + 10}
    trainer = _progress_trainer(world_size=2, rank=rank, seed=7, readers=sources)
    task_rng_state = deepcopy(trainer._task_rng.bit_generator.state)
    dp_random.seed(42)
    local = collect_training_data_progress(sources)
    for task in local["tasks"]:
        local["tasks"][task] = {"cursor": 99}
    progress = {"version": 1, "world_size": 2, "ranks": [local, local]}
    dp_random.random(5)
    before = collect_training_data_progress(sources)
    with (
        patch("deepmd.train.run.prepare_training_data_schedule") as restore,
        patch.object(dp_random, "set_state") as set_rng,
    ):
        trainer._prepare_data_progress(progress, reset=True)
    restore.assert_not_called()
    set_rng.assert_not_called()
    for source in sources.values():
        source.load_state_dict.assert_not_called()
    assert collect_training_data_progress(sources) == before
    assert trainer._task_rng.bit_generator.state == task_rng_state
    assert ("training.reset_data_progress is true" in caplog.text) == (rank == 0)
    assert "Checkpoint world size changed" not in caplog.text


@pytest.mark.parametrize(
    ("changed", "world_size", "reset"),
    [
        ({"version": 2}, 2, False),
        ({"world_size": 3}, 2, True),
        ({"world_size": 0}, 1, False),
        ({"world_size": True}, 2, False),
        ({"world_size": 2.0}, 2, True),
        ({"ranks": {}}, 1, True),
        ({"ranks": [None, None]}, 1, False),
    ],
)
def test_malformed_rank_envelope_is_rejected(
    changed: dict, world_size: int, caplog: pytest.LogCaptureFixture, reset: bool
) -> None:
    """Validate the rank envelope before applying topology or reset policies."""
    trainer = _progress_trainer(world_size=world_size)
    local = collect_training_data_progress({})
    progress = {"version": 1, "world_size": 2, "ranks": [local, local]}
    with pytest.raises(ValueError, match=r"[Dd]ata-progress"):
        trainer._prepare_data_progress(progress | changed, reset=reset)
    assert "Checkpoint world size changed" not in caplog.text
    assert "training.reset_data_progress is true" not in caplog.text
    trainer._prepare_data_progress(None, reset=reset)
    assert "training.reset_data_progress is true" not in caplog.text


@pytest.mark.parametrize(
    ("saved_mode", "current_size"), [("synchronized", 2), ("independent", 1)]
)
def test_task_sampling_mode_change_requires_reset(
    saved_mode: str, current_size: int
) -> None:
    """A restart cannot silently switch the meaning of its saved task stream."""
    sampling = "independent" if saved_mode == "synchronized" else "synchronized"
    trainer = _progress_trainer(world_size=current_size, sampling=sampling)
    before = deepcopy(trainer._task_rng.bit_generator.state)
    progress = {
        **(
            {"format": "per_rank_task_rng"}
            if saved_mode == "independent"
            else {"version": 1}
        ),
        "task_sampling": saved_mode,
        "configured_seed": 19,
        "world_size": 1,
        "task_rng": np.random.default_rng(91).bit_generator.state,
        "ranks": [{}],
    }
    with patch("deepmd.train.run.prepare_training_data_schedule") as restore:
        with pytest.raises(ValueError, match="Task sampling changed"):
            trainer._prepare_data_progress(progress)
        trainer._prepare_data_progress(progress, reset=True)
    restore.assert_not_called()
    assert trainer._task_rng.bit_generator.state == before


@pytest.mark.parametrize("missing_rank", [0, 1])
def test_independent_restart_requires_every_rank_rng(missing_rank) -> None:
    """Do not fall back to the chief's RNG when another rank's state is absent."""
    trainer = _progress_trainer(world_size=2, sampling="independent")
    rng = np.random.default_rng(19).bit_generator.state
    ranks = [{"task_rng": rng}, {"task_rng": rng}]
    ranks[missing_rank] = {}
    with pytest.raises(ValueError, match="every rank's RNG state"):
        trainer._prepare_data_progress(
            {
                "format": "per_rank_task_rng",
                "task_sampling": "independent",
                "configured_seed": 19,
                "world_size": 2,
                "task_rng": rng,
                "ranks": ranks,
            }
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
        get_trainer(deepcopy(config))
    # The normal configuration path must reject the option too, before any I/O.
    from dargs.dargs import (
        ArgumentError,
    )

    with pytest.raises((ValueError, ArgumentError), match="task_sampling"):
        normalize(config, multi_task=multitask)


@pytest.mark.parametrize("mode", ["directory", "lmdb"])
def test_task_sampling_does_not_change_within_task_batches(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / ("data" if mode == "directory" else "data.lmdb")
    if mode == "directory":
        _write_directory(path)
    else:
        _write_lmdb(path, mixed=False)
    records = []
    for sampling in ("synchronized", "independent"):
        trainer = get_trainer(_config(path, mode=mode, task_sampling=sampling))
        batches = []
        try:
            for _ in range(5):
                # Task draws must not perturb the task-local data streams.
                for _ in range(17):
                    trainer.select_task()
                for key in trainer.tasks:
                    inputs, labels = trainer.get_data(task_key=key)
                    batches.append((inputs["coord"].clone(), labels["energy"].clone()))
        finally:
            trainer._close_data_systems()
        records.append(batches)
    for first, second in zip(*records, strict=True):
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_independent_topology_change_resets_all_progress(caplog) -> None:
    trainer = _progress_trainer(world_size=1, sampling="independent")
    before = deepcopy(trainer._task_rng.bit_generator.state)
    trainer._prepare_data_progress(
        {
            "format": "per_rank_task_rng",
            "task_sampling": "independent",
            "world_size": 2,
            "ranks": [{}, {}],
        }
    )
    assert trainer._task_rng.bit_generator.state == before
    assert "Checkpoint world size changed" in caplog.text


def test_restart_validates_padded_frames(tmp_path, monkeypatch):
    from types import (
        SimpleNamespace,
    )

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    config["validating"] = {
        "full_validation": True,
        "full_val_start": 3,
        "validation_freq": 1,
        "validation_metric": "F:MAE",
        "save_best": True,
        "max_best_ckpt": 1,
    }
    get_trainer(deepcopy(config)).run()
    best = next(tmp_path.glob("best.ckpt-3.t-*.pt"))
    log = Path("val.log")
    legacy = "# step E F\n3 500 1\n"
    log.write_text(legacy)
    config["training"]["numb_steps"] = 5
    resumed = get_trainer(config, restart_model=str(best))
    frame = {
        "type": np.array([[0, 1, -1, -1]]),
        "coord": np.zeros((1, 12)),
        "energy": np.zeros((1, 1)),
        "force": np.zeros((1, 12)),
        "find_energy": 1.0,
        "find_force": 1.0,
    }
    system = SimpleNamespace(pbc=False, iter_test=lambda *, chunk_atoms: (frame,))
    batches = resumed.full_validator.batches
    monkeypatch.setattr(batches, "validation_data", system)
    predictions = iter(
        [
            {"energy": np.array([[2.0]]), "force": np.zeros((1, 12))},
            {"energy": np.zeros((1, 1)), "force": np.ones((1, 12))},
        ]
    )
    monkeypatch.setattr(batches, "_predict_outputs", lambda **kwargs: next(predictions))
    resumed.run()
    text = log.read_text()
    assert text.startswith(legacy)
    assert text.count("real atom counts") == 1
    row = next(
        line.split() for line in text.splitlines() if line.strip().startswith("4 ")
    )
    assert float(row[1]) == pytest.approx(1000)
    (selected,) = tmp_path.glob("best.ckpt-*.pt")
    assert selected.name.startswith("best.ckpt-4.t-")
    assert get_trainer(config, restart_model=str(selected)).start_step == 4


def test_restart_preserves_legacy_best_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    config["validating"] = {
        "full_validation": True,
        "full_val_start": 3,
        "validation_freq": 3,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    get_trainer(deepcopy(config)).run()
    best = next(tmp_path.glob("best.ckpt-3.t-*.pt"))
    saved = best.read_bytes()
    config["training"].update(numb_steps=4, save_dir=str(tmp_path / "new"))
    config["validating"]["save_best_dir"] = str(tmp_path)
    resumed = get_trainer(config, restart_model=str(best))
    assert resumed.start_step == 3
    resumed.run()
    assert best.read_bytes() == saved


def test_empty_save_dir_preserves_best_on_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    config = _config(data, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3, save_freq=3, save_ckpt="runs/model.ckpt", save_dir=""
    )
    config["validating"] = {
        "full_validation": True,
        "full_val_start": 3,
        "validation_freq": 3,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    get_trainer(deepcopy(config)).run()
    best = next(Path("runs").glob("best.ckpt-3.t-*.pt"))
    config["training"]["numb_steps"] = 6
    resumed = get_trainer(config, restart_model=str(best))
    assert resumed.default_best_dir == Path("runs")
    resumed.run()
    assert len(list(Path("runs").glob("best.ckpt-*.pt"))) == 1
    assert not Path("runs/model.ckpt.best").exists()
