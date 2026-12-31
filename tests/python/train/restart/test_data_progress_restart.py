# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training-stream continuity through checkpoint restoration."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    closing,
)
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
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deepmd.config.input import (
    normalize,
)
from deepmd.data import random as dp_random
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
from deepmd.execution.neighbor.contact_clamp import (
    ContactClamp,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.progress import (
    EMA_CHECKPOINT_KEY,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.progress.sampling import (
    restore_model_rng,
    validate_task_rng_checkpoint,
)
from deepmd.train.run import (
    Trainer,
    TrainStepResult,
)
from deepmd.train.tasks import (
    TrainingTask,
    training_readers,
)
from deepmd.train.workflow import (
    get_trainer,
    resolve_training,
)

from ....cases.data.lmdb import (
    _create_lmdb,
)
from ....cases.training.restart import (
    _assert_records_equal,
    _config,
    _record_training,
    _write_directory,
    _write_lmdb,
)
from ...support.sampling import preserve_data_rng as preserve_data_rng

pytestmark = pytest.mark.usefixtures("preserve_data_rng")


def _resume(config: dict, checkpoint: str | Path) -> Trainer:
    """Resolve a fresh input for each restart of the same training experiment."""
    source = TrainingSource.load(restart_model=str(checkpoint))
    return get_trainer(*resolve_training(deepcopy(config), source))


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
    restarted = _resume(config, checkpoint)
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
    from ....cases.models.bounded_descriptors import (
        descriptor_dpa3,
    )

    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["model"]["descriptor"] = {**descriptor_dpa3, "trainable": False, "seed": 1}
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
    torch.save(first, "trainable_residuals.pt")
    _resume(config, "trainable_residuals.pt").run()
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
    _resume(config, "no_flags.pt").run()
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
        _resume(config, "partial.pt")


def test_restart_preserves_spin_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restart compares the effective spin inputs on every task."""
    from ....cases.training.finetune import (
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
    caplog.set_level("INFO", logger="deepmd.train")
    get_trainer(deepcopy(config)).run()
    (notice,) = [m for m in caplog.messages if "Hessian supervision" in m]
    assert "AMP autocast" in notice and "TF32" in notice
    assert "first" in notice and "second" not in notice

    caplog.clear()
    resumed = _resume(config, tmp_path / "model.ckpt-1.pt")
    try:
        assert resumed.start_step == resumed.training_amp.cutoff_step
        assert "Hessian supervision" not in caplog.text
    finally:
        resumed.close()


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

    def resume_point(trainer: Trainer) -> tuple[list, dict]:
        # The first step after validation must use the same moments and
        # live weights even when a separate EMA ranking is also active.
        update = {}
        train_step = trainer.train_step

        def capture(task: TrainingTask, step: int) -> TrainStepResult:
            result = train_step(task, step)
            if step == 3:
                assert result.step_applied
                update["weights"] = deepcopy(trainer._unwrapped.state_dict())
                update["weights"].pop("_extra_state")
                update["gradients"] = deepcopy(
                    [p.grad for p in trainer.wrapper.parameters()]
                )
                update["optimizer"] = deepcopy(trainer.optimizer.state_dict()["state"])
                update["lr"] = result.learning_rate
                update["ema"] = trainer.model_ema.state_dict()["model"]
            return result

        trainer.train_step = capture
        records = _record_training(trainer)
        assert update
        return records, update

    expected, update = resume_point(get_trainer(deepcopy(config)))
    if not explicit_best_dir:
        retained = {p: p.read_bytes() for p in directory.glob("*.pt")}
        assert any(p.name.startswith("best_ema") for p in retained)
        other = deepcopy(config)
        other["training"]["save_ckpt"] = "second.ckpt"
        for save_best in (True, False):
            other["validating"]["save_best"] = save_best
            get_trainer(deepcopy(other)).close()
            assert all(p.read_bytes() == contents for p, contents in retained.items())
    (checkpoint,) = directory.glob("best.ckpt.*-3.t-*.pt")
    restarted = _resume(config, checkpoint)
    assert restarted.start_step == 3
    for validator in (restarted.full_validator, restarted.ema_full_validator):
        (record,) = validator.topk_records
        assert record.step == 3
    actual, resumed = resume_point(restarted)
    _assert_records_equal(expected[3:], actual)
    torch.testing.assert_close(resumed, update, rtol=1e-12, atol=1e-12)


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
    incomplete = tmp_path / "without_progress_and_slots.pt"
    state.pop(DATA_PROGRESS_CHECKPOINT_KEY)
    state.pop("optimizer_parameters")
    torch.save(state, incomplete)
    restarted = _resume(config, incomplete)
    assert restarted.start_step == 3
    restarted.close()
    # Parameter shapes cannot distinguish reordered element rows. Even an
    # absent or intentionally discarded data cursor must preserve this check.
    for source_path, reset in ((incomplete, False), (checkpoint, True)):
        reordered = deepcopy(config)
        reordered["model"]["type_map"].reverse()
        reordered["training"]["reset_data_progress"] = reset
        with pytest.raises(ValueError, match="type_map"):
            _resume(reordered, source_path)
    # A different exclusion mask can have exactly the stored parameter shapes.
    changed = deepcopy(config)
    changed["model"]["descriptor"]["exclude_types"] = [[0, 1]]
    with pytest.raises(ValueError, match="exclusions"):
        _resume(changed, checkpoint)

    # A deliberately unsupported version proves these paths do not restore it.
    state[DATA_PROGRESS_CHECKPOINT_KEY] = {"version": -1}
    torch.save(state, checkpoint)
    config["training"]["save_ckpt"] = "fresh/model.ckpt"
    fresh = get_trainer(
        *resolve_training(
            deepcopy(config), TrainingSource.load(init_model=str(checkpoint))
        )
    )
    assert fresh.start_step == 0
    fresh.close()

    source = TrainingSource.load(finetune_model=str(checkpoint))
    tuned = get_trainer(*resolve_training(config, source))
    assert tuned.start_step == 0
    tuned.close()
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
        _write_directory(path, group="system")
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
    probe.close()
    dp_random.seed(999)
    original = get_trainer(deepcopy(config))
    assert collect_training_data_progress(training_readers(original.tasks)) == first
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    changed = deepcopy(config)
    changed["training"]["seed"] = 12
    with pytest.raises(ValueError, match=r"training.seed changed"):
        _resume(changed, checkpoint)

    state = torch.load(checkpoint, weights_only=True)
    checkpoint_optimizer = state["optimizer"]["state"]
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    without_progress_state = deepcopy(state)
    del without_progress_state[DATA_PROGRESS_CHECKPOINT_KEY]
    without_progress_path = tmp_path / "without_data_progress.pt"
    torch.save(without_progress_state, without_progress_path)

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
        _resume(config, checkpoint)
    assert "training.reset_data_progress is true" not in caplog.text

    config["training"]["seed"] = 12
    dp_random.seed(9876)
    without_progress = _resume(config, without_progress_path)
    expected_lr = without_progress.scheduler.get_last_lr()
    expected_optimizer = deepcopy(without_progress.optimizer.state_dict())
    expected_progress = collect_training_data_progress(
        training_readers(without_progress.tasks)
    )
    expected = _record_training(without_progress)
    dp_random.seed(9876)
    config["training"]["reset_data_progress"] = True
    reset = _resume(config, checkpoint)
    assert "training.reset_data_progress is true" in caplog.text
    assert "batches may repeat" in caplog.text
    assert "Rank-local cursors cannot be remapped" not in caplog.text
    assert reset.start_step == without_progress.start_step == 3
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
    assert reset.scheduler.get_last_lr() == without_progress.scheduler.get_last_lr()
    torch.testing.assert_close(
        reset.optimizer.state_dict(), without_progress.optimizer.state_dict()
    )
    torch.testing.assert_close(
        reset.model_ema.state_dict(), without_progress.model_ema.state_dict()
    )
    for key, value in without_progress._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, reset._unwrapped.state_dict()[key], rtol=1e-12, atol=1e-12
            )


def test_changed_world_size_preserves_optimizer_without_progress(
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
    without_progress_path = tmp_path / "without_data_progress.pt"
    torch.save(state, without_progress_path)
    # Exercise the topology fallback at the native checkpoint-load boundary.
    progress.update(world_size=2, ranks=progress["ranks"] * 2)
    state[DATA_PROGRESS_CHECKPOINT_KEY] = progress
    changed_path = tmp_path / "changed-world.pt"
    torch.save(state, changed_path)
    config["training"]["numb_steps"] = 6

    dp_random.seed(9876)
    without_progress = _resume(config, without_progress_path)
    expected_lr = without_progress.scheduler.get_last_lr()
    expected = _record_training(without_progress)
    dp_random.seed(9876)
    source = TrainingSource.load(restart_model=str(changed_path))
    initial_slots = deepcopy(source.progress.optimizer["state"])
    changed = get_trainer(*resolve_training(deepcopy(config), source))
    assert "world size changed from 2 to 1" in caplog.text
    assert "Rank-local cursors cannot be remapped" in caplog.text
    assert changed.start_step == 3
    assert changed.scheduler.get_last_lr() == expected_lr
    torch.testing.assert_close(
        changed.optimizer.state_dict()["state"], checkpoint_optimizer
    )
    for key, value in state["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, changed._unwrapped.state_dict()[key])
    _assert_records_equal(expected, _record_training(changed))
    torch.testing.assert_close(
        source.progress.optimizer["state"], initial_slots, atol=0, rtol=0
    )
    for key, value in without_progress._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, changed._unwrapped.state_dict()[key])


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
            restore_model_rng(progress, torch.device("cpu"), rank=rank, world_size=2)
        assert torch.equal(before, torch.get_rng_state())


def test_ddp_warmup_preserves_training_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the warmup body on CPU without invoking a compiler or NCCL."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    trainer = get_trainer(_config(path, mode="directory"))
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

    class DDPWrapper:
        def __init__(self, module: torch.nn.Module) -> None:
            self.module = module

    trainer.wrapper = DDPWrapper(trainer.wrapper)
    trainer.enable_compile = True
    with (
        patch.object(trainer, "get_data", wraps=trainer.get_data) as get_data,
        patch.object(torch.nn.parallel, "DistributedDataParallel", DDPWrapper),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", return_value=2),
        patch.object(dist.distributed_c10d, "_get_default_store") as store,
    ):
        store.return_value.multi_get.return_value = [b"ready", b"ready"]
        trainer._precompile_outside_collectives()
        assert [call.kwargs["task_key"] for call in get_data.call_args_list] == list(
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

    class Batches:
        def __iter__(self) -> Iterator[dict[str, tuple[float, float]]]:
            dp_random.random(30)
            evaluations.append(len(evaluations) + 1)
            yield {"mae_e_per_atom": (float(evaluations[-1]), 1.0)}

    for validator in (trainer.full_validator, trainer.ema_full_validator):
        monkeypatch.setattr(validator, "batches", Batches())
    with patch.object(
        trainer, "_collect_data_progress", wraps=trainer._collect_data_progress
    ) as collect:
        for step in (1, 2, 4):
            trainer.run_full_validation(display_step=step)
            assert collect.call_count == int(save_best and step >= 2)
            assert dp_random.get_state() == before["rng"]
    assert len(evaluations) == 4
    if save_best:
        (live_path,) = tmp_path.glob("best.ckpt.*-2.t-1.pt")
        checkpoint = torch.load(live_path, weights_only=True)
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
        (ema_path,) = tmp_path.glob("best_ema.ckpt.*-2.t-1.pt")
        ema = torch.load(ema_path, weights_only=True)
        assert DATA_PROGRESS_CHECKPOINT_KEY not in ema
    else:
        assert not list(tmp_path.glob("best*.pt"))
    trainer.close()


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


def test_rank_validation_precedes_reset_and_topology_change() -> None:
    progress = {"version": 1, "world_size": 2, "ranks": [{}]}
    for reset in (True, False):
        with pytest.raises(ValueError, match="every rank"):
            validate_task_rng_checkpoint(progress, sampling="synchronized", reset=reset)


@pytest.mark.parametrize("saved_mode", ["synchronized", "independent"])
def test_task_sampling_mode_change_requires_reset(saved_mode: str) -> None:
    """A restart cannot silently switch the meaning of its saved task stream."""
    sampling = "independent" if saved_mode == "synchronized" else "synchronized"
    progress = {
        **(
            {"format": "per_rank_task_rng"}
            if saved_mode == "independent"
            else {"version": 1}
        ),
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
        get_trainer(deepcopy(config))


def test_restart_validates_padded_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarted full validation normalizes padded non-periodic frames by real atoms."""
    from deepmd.infer import (
        DeepEval,
    )

    from ....cases.data.columns import (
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
    get_trainer(deepcopy(config)).run()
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
    _resume(config, best).run()

    text = log.read_text()
    assert text.startswith(prior_log)
    assert text.count("E is the energy per included atom.") == 1
    resumed_rows = {
        int(parts[0]): parts
        for line in text[len(prior_log) :].splitlines()
        if (parts := line.split()) and parts[0].isdigit()
    }
    assert set(resumed_rows) == {4, 5}
    (selected,) = tmp_path.glob("best.ckpt.*.pt")
    selected_step = int(selected.name.split("-")[1].split(".")[0])
    candidates = {**initial_rows, **resumed_rows}
    row = candidates[selected_step]
    assert float(row[3]) == min(float(cols[3]) for cols in candidates.values())

    # Compare the logged metrics against unpadded evaluation of the selected model.
    with DeepEval(str(selected)) as model:
        e0, f0, _ = model.eval(coords[0:1, :6].reshape(1, 2, 3), None, [0, 1])
        e1, f1, _ = model.eval(coords[1:2, :9].reshape(1, 3, 3), None, [0, 1, 1])
    energy_per_atom = (
        np.array([abs(float(e0[0, 0]) - 10.0) / 2.0, abs(float(e1[0, 0]) - 12.0) / 3.0])
        * 1000.0
    )
    force_components = np.concatenate([np.abs(f0).ravel(), np.abs(f1).ravel()]) * 1000.0
    assert float(row[1]) == pytest.approx(float(np.mean(energy_per_atom)), rel=2e-4)
    assert float(row[2]) == pytest.approx(
        float(np.sqrt(np.mean(energy_per_atom**2))), rel=2e-4
    )
    assert float(row[3]) == pytest.approx(float(np.mean(force_components)), rel=2e-4)
    assert float(row[4]) == pytest.approx(
        float(np.sqrt(np.mean(force_components**2))), rel=2e-4
    )
    assert row[5] == "nan" and row[6] == "nan"

    selected_trainer = _resume(config, selected)
    try:
        assert selected_trainer.start_step == selected_step
    finally:
        selected_trainer.close()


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
    get_trainer(deepcopy(config)).run()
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
    assert len(list(directory.glob("best.ckpt.*.pt"))) == 1
    assert not (directory / "model.ckpt.best").exists()
    if not nested:
        assert best.read_bytes() == saved
