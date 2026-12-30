# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training-stream continuity through native pt_expt checkpoints."""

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
import lmdb
import msgpack
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepmd.config.compat import (
    update_deepmd_input,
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
    preserve_training_data_progress,
    restore_training_data_progress,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel.loss.ener import (
    EnergyLoss,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.dpmodel.stats.samples import (
    make_stat_input,
)
from deepmd.dpmodel.train import (
    RankContext,
)
from deepmd.dpmodel.train.data import (
    next_training_batch,
)
from deepmd.dpmodel.train.ema import (
    EMA_CHECKPOINT_KEY,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.execution.graph import (
    forward_graph,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train import training as training_module
from deepmd.pt_expt.train.batches import (
    to_device,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
)
from deepmd.pt_expt.train.finetune import (
    get_finetune_rules,
)
from deepmd.pt_expt.train.training import (
    Trainer,
)
from deepmd.utils import random as dp_random
from deepmd.utils.argcheck import (
    normalize,
)

from ..common.dpmodel.test_lmdb_data import (
    _create_lmdb,
)
from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)


def _write_directory(path: Path) -> None:
    path.mkdir()
    np.savetxt(path / "type.raw", [0, 1, 1], fmt="%d")
    (path / "type_map.raw").write_text("O H\n")
    rng = np.random.RandomState(24)
    for index in range(2):
        target = path / f"set.{index:03d}"
        target.mkdir()
        np.save(target / "coord.npy", rng.uniform(0.5, 2.5, (2, 9)))
        np.save(target / "box.npy", np.tile(np.eye(3).reshape(1, 9) * 8, (2, 1)))
        np.save(target / "energy.npy", np.arange(index * 2, index * 2 + 2) * 0.01)
        np.save(target / "force.npy", rng.normal(size=(2, 9)) * 0.01)


def _write_lmdb(path: Path, *, mixed: bool, periodic: bool = True) -> None:
    def encode(array: np.ndarray) -> dict:
        return {
            "nd": None,
            "type": str(array.dtype),
            "kind": "",
            "shape": list(array.shape),
            "data": array.tobytes(),
        }

    nlocs = [3, 4, 3, 4, 3, 4] if mixed else [3] * 4
    rng = np.random.RandomState(24)
    with lmdb.open(str(path), map_size=10 * 1024 * 1024) as env:
        with env.begin(write=True) as txn:
            txn.put(
                b"__metadata__",
                msgpack.packb(
                    {
                        "nframes": len(nlocs),
                        "frame_idx_fmt": "012d",
                        "frame_nlocs": nlocs,
                        "type_map": ["O", "H"],
                        "system_info": {"natoms": [1, 2], "nframes": len(nlocs)},
                    },
                    use_bin_type=True,
                ),
            )
            for index, nloc in enumerate(nlocs):
                frame = {
                    "atom_numbs": [1, nloc - 1],
                    "atom_names": ["O", "H"],
                    "atom_types": encode(np.array([0] + [1] * (nloc - 1))),
                    "orig": encode(np.zeros(3)),
                    "coords": encode(rng.uniform(0.5, 2.5, (nloc, 3))),
                    "energies": encode(np.array(index * 0.01)),
                    "forces": encode(rng.normal(size=(nloc, 3)) * 0.01),
                }
                if periodic:
                    frame["cells"] = encode(np.eye(3) * 8)
                if mixed:
                    frame["virials"] = encode(np.eye(3) * 0.05)
                    frame["hessian"] = encode(
                        np.eye(nloc * 3, dtype=np.float32).ravel()
                    )
                txn.put(
                    f"{index:012d}".encode(),
                    msgpack.packb(frame, use_bin_type=True),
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


def _config(
    path: str | Path,
    *,
    mode: str,
    multitask: bool = True,
    task_sampling: str | None = None,
) -> dict:
    descriptor = {
        "type": "se_e2_a",
        "sel": [4, 4],
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 2,
        "seed": 1,
    }
    if mode == "ragged":
        descriptor.update(type="dpa1", sel=8, attn_layer=0)
    model = {
        "type_map": ["O", "H"],
        "descriptor": descriptor,
        "fitting_net": {"neuron": [4], "seed": 1},
        "data_stat_nbatch": 1,
    }
    loss = {
        "type": "ener",
        "start_pref_e": 1,
        "limit_pref_e": 1,
        "start_pref_f": 1,
        "limit_pref_f": 1,
        "start_pref_v": 0,
        "limit_pref_v": 0,
    }
    dataset = {
        "systems": [str(path)] if mode == "directory" else str(path),
        "batch_size": "mix:7" if mode == "ragged" else 1,
    }
    task_data = {
        "training_data": deepcopy(dataset),
        "validation_data": {**dataset, "numb_btch": 2},
    }
    training = {
        "numb_steps": 20,
        "seed": 19,
        "disp_freq": 3,
        "save_freq": 10,
    }
    if task_sampling is not None:
        training["task_sampling"] = task_sampling
    config = {
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-3,
            "stop_lr": 1e-5,
            "decay_steps": 5,
        },
        "training": training,
    }
    if multitask:
        keys = ["first", "second"]
        config["model"] = {"model_dict": {key: deepcopy(model) for key in keys}}
        config["loss_dict"] = {key: deepcopy(loss) for key in keys}
        training["data_dict"] = {key: deepcopy(task_data) for key in keys}
        training["model_prob"] = {"first": 0.5, "second": 0.5}
    else:
        config.update(model=model, loss=loss)
        training.update(task_data)
    return normalize(update_deepmd_input(config, warning=False), multi_task=multitask)


def _record_training(trainer: Trainer, *, data_rng_draws: int = 0) -> list:
    """Record real optimizer inputs, excluding diagnostic reads of the data."""
    records = []
    get_data = trainer.get_data
    train_step = trainer.train_step
    in_train_step = False

    def record_data(is_train: bool = True, task_key: str = "Default") -> tuple:
        inputs, labels = get_data(is_train=is_train, task_key=task_key)
        if is_train and in_train_step:
            if data_rng_draws:
                dp_random.random(data_rng_draws)
            records.append(
                (
                    task_key,
                    {
                        key: value.detach().cpu().clone()
                        for key, value in (
                            inputs | {"hvp_probe": labels.get("hvp_probe")}
                        ).items()
                        if torch.is_tensor(value)
                    },
                    labels["energy"].detach().cpu().clone(),
                )
            )
        return inputs, labels

    def record_step(task, step):
        nonlocal in_train_step
        in_train_step = True
        try:
            return train_step(task, step)
        finally:
            in_train_step = False

    trainer.get_data = record_data
    trainer.train_step = record_step
    trainer.run()
    return records


def _assert_records_equal(expected: list, actual: list) -> None:
    assert len(expected) == len(actual)
    for (task, inputs, energy), (other_task, other_inputs, other_energy) in zip(
        expected, actual, strict=True
    ):
        assert task == other_task
        assert inputs.keys() == other_inputs.keys()
        for key, value in inputs.items():
            torch.testing.assert_close(value, other_inputs[key], rtol=0, atol=0)
        torch.testing.assert_close(energy, other_energy, rtol=0, atol=0)


@pytest.mark.parametrize("force_set", [0, 1])
def test_mixed_set_statistics_and_force_gradient(
    tmp_path: Path, force_set: int
) -> None:
    """Each label contributes exactly once regardless of which set is read first."""
    (tmp_path / "type.raw").write_text("0\n")
    (tmp_path / "nopbc").touch()
    for index in range(2):
        folder = tmp_path / f"set.{index:03d}"
        folder.mkdir()
        if index == force_set:
            np.save(folder / "coord.npy", [[1.0, 0.0, 0.0]])
            np.save(folder / "force.npy", [[3.0, 3.0, 3.0]])
        else:
            np.save(folder / "coord.npy", [[4.0, 0.0, 0.0]])
            np.save(folder / "energy.npy", [[7.0]])

    loss = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    data = DeepmdDataSystem([str(tmp_path)], "mixed:2", 1, trn_all_set=True)
    data.add_data_requirements(loss.label_requirement)
    with preserve_training_data_progress({"statistics": data}):
        samples = make_stat_input(data, nbatches=2)
        bias, _ = compute_output_stats(samples, 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[7.0]])

    inputs, labels = to_device(next_training_batch(data))
    coord = inputs["coord"]
    weight = coord.new_tensor(1.0, requires_grad=True)
    model = {
        "energy": torch.full_like(labels["energy"], 7.0),
        "force": (coord[:, :1] * weight).expand(-1, 3),
        "mask": inputs["atype"] >= 0,
    }
    value, metrics = loss(1.0, 1, model, labels)
    value.backward()
    # Only x = 1 carries force labels. The objective is (w - 3)^2.
    assert value.item() == 4.0
    assert metrics["rmse_f"].item() == 2.0
    assert weight.grad.item() == -4.0


@pytest.mark.parametrize("mode", ["directory", "hdf5", "grouped"])
def test_setup_statistics_preserve_training_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Fresh setup statistics consume samples without consuming training state."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ("data.h5" if mode == "hdf5" else "data")
    if mode == "hdf5":
        _write_hdf5(path)
    else:
        _write_directory(path)
    system = str(path) + ("#/system" if mode == "hdf5" else "")
    config = _config(system, mode="directory")
    if mode == "grouped":
        second = tmp_path / "second"
        _write_directory(second)
        for task in config["training"]["data_dict"].values():
            task["training_data"] = [
                {"systems": [system], "batch_size": 1, "prob": 0.4},
                {"systems": [str(second)], "batch_size": 1, "prob": 0.6},
            ]
    for model in config["model"]["model_dict"].values():
        model["data_stat_nbatch"] = 3
    snapshots = []
    from deepmd.dpmodel.stats import samples as model_stat

    make_stat_input = model_stat.make_stat_input

    def record_statistics(data: Any, nbatches: int, filter_enabled: bool) -> list[dict]:
        before = collect_training_data_progress({"statistics": data})
        assert "statistics" in before["tasks"]
        sampled = make_stat_input(data, nbatches, filter_enabled)
        assert collect_training_data_progress({"statistics": data}) != before
        snapshots.append((data, before))
        return sampled

    monkeypatch.setattr(model_stat, "make_stat_input", record_statistics)
    trainer = get_trainer(config)
    try:
        assert len(snapshots) == len(trainer.training_data_by_task)
        for data, expected in snapshots:
            assert collect_training_data_progress({"statistics": data}) == expected
    finally:
        trainer._close_data_systems()


@pytest.mark.parametrize(
    ("mode", "seed"),
    [
        ("directory", 19),
        ("lmdb", 19),
        ("ragged", 19),
        ("hessian", 19),
        ("grouped", 19),
        ("grouped", None),
    ],
)
def test_restart_matches_uninterrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, seed: int | None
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
    config = _config(path, mode=source_mode)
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
        sources = uninterrupted.training_data_by_task
        assert sources["first"]._reader.ragged_batches == (mode == "ragged")
        assert sources["second"]._reader.ragged_batches
    expected = _record_training(uninterrupted)
    checkpoint = tmp_path / "model.ckpt-10.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert DATA_PROGRESS_CHECKPOINT_KEY in state
    # Restart construction and fresh validation readers may consume different
    # random draws; none may leak into the resumed training stream.
    dp_random.seed(9876)
    restarted = get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert restarted.start_step == 10
    actual = _record_training(restarted)
    _assert_records_equal(expected[10:], actual)
    for key, value in uninterrupted._unwrapped.state_dict().items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                value, restarted._unwrapped.state_dict()[key], rtol=1e-12, atol=1e-12
            )


def test_restart_frozen_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A restart preserves the recorded residual updates of a frozen descriptor."""
    from .test_multitask import (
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
    from .test_finetune import (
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


def _mixed_hessian_config(path: Path, *, mode: str) -> dict:
    """Supervise only second derivatives on a batch of three- and four-atom frames."""
    _write_lmdb(path, mixed=True)
    config = _config(path, mode=mode, multitask=False)
    config["training"]["numb_steps"] = 1
    config["training"]["training_data"]["batch_size"] = "mix:24"
    config["loss"].update(
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
    )
    return config


@pytest.mark.parametrize("method", ["exact", "finite_difference"])
def test_molecular_hvp_dropout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A uniform translation has zero curvature for every fixed dropout mask."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True, periodic=False)
    config = _config(path, mode="ragged", multitask=False)
    config["loss"].update(start_pref_h=1.0, limit_pref_h=1.0, hvp={"method": method})
    molecule = {
        "type": "unimol",
        "encoder_layers": 1,
        "encoder_embed_dim": 8,
        "encoder_ffn_embed_dim": 8,
        "encoder_attention_heads": 2,
        "single_precision_basis": False,
        "seed": 17,
    }
    model = config["model"]
    local = model["descriptor"]
    model["descriptor"] = molecule
    if method == "finite_difference":
        config["loss"]["hvp"]["displacement"] = 1e-3
        with pytest.raises(ValueError, match="attention_dropout, dropout, emb_dropout"):
            get_trainer(normalize(config))
        molecule.update(
            dropout=0.0, emb_dropout=0.0, attention_dropout=0.0, activation_dropout=0.1
        )
        model["descriptor"] = {"type": "hybrid", "list": [local, molecule]}
        with pytest.raises(ValueError, match="activation_dropout"):
            get_trainer(normalize(config))
        molecule["activation_dropout"] = 0.0

    trainer = get_trainer(normalize(config))
    try:
        batch = trainer.get_data()
        batch.labels["hvp_probe"].fill_(1.0)
        batch.labels["hvp"].zero_()
        _, metrics, _ = trainer.wrapper(**batch.inputs, label=batch.labels, cur_lr=1e-3)
        assert metrics["rmse_hvp"] < 1e-8
    finally:
        trainer._close_data_systems()


def test_bounded_hvp_reselects_displaced_neighbors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each force evaluation must select its own nearest neighbor."""
    from deepmd.pt_expt.model.batch_graph import (
        use_batch_graph,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _mixed_hessian_config(tmp_path / "data.lmdb", mode="lmdb")
    config["model"]["descriptor"]["sel"] = [0, 1]
    h = 0.01
    config["loss"]["hvp"] = {"method": "finite_difference", "displacement": h}
    trainer = get_trainer(config)
    try:
        model = trainer.model
        batch = trainer.get_data()
        coord, atype = batch.inputs["coord"], batch.inputs["atype"]
        assert (atype < 0).any()
        # The central O switches between the H atoms at -1 and +1 angstrom.
        coord.zero_()
        coord[..., 0] = coord.new_tensor([0.001, -1.0, 1.0, 3.5])
        probe = batch.labels["hvp_probe"][..., 0]
        probe[:] = (atype >= 0)[..., None]
        probe[:, 0, 0] = -1
        batch.labels["hvp"].zero_()
        minus = model(coord - h * probe, atype, box=batch.inputs["box"])["force"]
        plus = model(coord + h * probe, atype, box=batch.inputs["box"])["force"]
        assert (minus[:, 0, 0] * plus[:, 0, 0] < 0).all()
        dof = 3 * (atype >= 0).sum(dim=1)
        product = (minus - plus) / (2 * h)
        expected = (product.square().sum(dim=(1, 2)) / dof.square()).mean()
        with use_batch_graph(model, batch.geometry(model)):
            actual, _, _ = trainer.wrapper(
                **batch.inputs, label=batch.labels, cur_lr=1e-3
            )
        torch.testing.assert_close(actual, expected)
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        torch.testing.assert_close(
            torch.autograd.grad(actual, parameters, allow_unused=True),
            torch.autograd.grad(expected, parameters, allow_unused=True),
        )
    finally:
        trainer._close_data_systems()


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("mode", ["ragged", "lmdb"])
def test_compiled_mixed_hessian_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Compilation preserves Hessians, their projections and parameter gradients."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _mixed_hessian_config(tmp_path / "data.lmdb", mode=mode)
    if mode == "lmdb":
        # Each species network receives one vacancy and a dynamic number
        # of occupied rows, including zero when no edge of that type wins.
        config["model"]["descriptor"].update(
            sel=[1, 1], neuron=[2], type_one_side=False
        )
    config["training"]["enable_compile"] = True
    trainer = get_trainer(config)
    try:
        inputs, labels = trainer.get_data()
        assert (inputs["atype"] < 0).any()
        model = trainer.model
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        with trainer._training_context("Default"):
            expected = forward_graph(model, **inputs, compute_hessian=True)["hessian"]
            loss, metrics, _ = trainer.wrapper(**inputs, cur_lr=1e-3, label=labels)
            executor = trainer.wrapper.executors["Default"]
            assert executor._graphs
            result = executor(
                **inputs,
                compute_hessian=True,
                request=trainer.losses["Default"].required_outputs,
            )
            probes = (
                torch.randint(
                    2,
                    (*inputs["atype"].shape, 3, 2),
                    generator=torch.Generator().manual_seed(19),
                ).to(expected)
                * 2
                - 1
            )
            products = forward_graph(
                model,
                **inputs,
                probes=probes,
                request=frozenset({"hvp"}),
                executor=executor,
            )["hvp"]
            assert any(key.num_probes == probes.shape[-1] for key in executor._graphs)
        torch.testing.assert_close(result["hessian"], expected)
        projected = (expected @ probes.flatten(1, 2)).reshape_as(probes)
        torch.testing.assert_close(products, projected)
        residual = expected - labels["hessian"].reshape_as(expected)
        dof = 3 * (inputs["atype"] >= 0).sum(dim=1)
        ref_loss = (residual.square().sum(dim=(1, 2)) / dof.square()).mean()
        torch.testing.assert_close(loss, ref_loss)
        torch.testing.assert_close(metrics["rmse_h"], ref_loss.sqrt())
        for value, target, retain in (
            (loss, ref_loss, True),
            (products.square().sum(), projected.square().sum(), False),
        ):
            actual = torch.autograd.grad(value, parameters, allow_unused=True)
            reference = torch.autograd.grad(
                target, parameters, allow_unused=True, retain_graph=retain
            )
            for p, grad, ref in zip(parameters, actual, reference, strict=True):
                torch.testing.assert_close(
                    grad if grad is not None else torch.zeros_like(p),
                    ref if ref is not None else torch.zeros_like(p),
                )
    finally:
        trainer._close_data_systems()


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


@pytest.mark.parametrize("reset", [False, True])
def test_legacy_init_finetune_and_deployment(
    tmp_path, monkeypatch, caplog, reset
) -> None:
    """Only a restart restores progress; deployment snapshots omit it."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3, save_freq=3, enable_ema=True, reset_data_progress=reset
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
    reordered = deepcopy(config)
    reordered["model"]["type_map"].reverse()
    with pytest.raises(ValueError, match="type_map"):
        get_trainer(reordered, restart_model=str(checkpoint if reset else legacy))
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
    tmp_path, monkeypatch, caplog, mode
) -> None:
    """Opting out after a move has exactly the legacy restart semantics."""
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
    original = get_trainer(deepcopy(config))
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    state = torch.load(checkpoint, weights_only=True)
    # Native restart maps every optimizer tensor, including Adam's step.
    checkpoint_optimizer = torch.load(
        checkpoint, map_location=DEVICE, weights_only=True
    )["optimizer"]["state"]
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
    config["training"].update(numb_steps=9, save_freq=3, enable_ema=True)
    assert config["training"]["reset_data_progress"] is False
    with pytest.raises(ValueError, match=r"[Pp]rogress"):
        get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert "training.reset_data_progress is true" not in caplog.text

    dp_random.seed(9876)
    legacy = get_trainer(deepcopy(config), restart_model=str(legacy_path))
    expected_lr = legacy.scheduler.get_last_lr()
    expected_optimizer = deepcopy(legacy.optimizer.state_dict())
    expected_progress = collect_training_data_progress(legacy.training_data_by_task)
    expected = _record_training(legacy)
    dp_random.seed(9876)
    config["training"]["reset_data_progress"] = True
    reset = get_trainer(deepcopy(config), restart_model=str(checkpoint))
    assert "training.reset_data_progress is true" in caplog.text
    assert "Batches may repeat" in caplog.text
    assert "exact data-order continuation is unavailable" in caplog.text
    assert reset.start_step == legacy.start_step == 3
    assert reset.scheduler.get_last_lr() == expected_lr
    assert (
        collect_training_data_progress(reset.training_data_by_task) == expected_progress
    )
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


@pytest.mark.parametrize("mode", ["directory", "hdf5", "lmdb"])
def test_configured_seed_is_format_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Fresh streams are seeded consistently; exact restarts reject seed changes."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = (
        tmp_path / {"directory": "data", "hdf5": "data.h5", "lmdb": "data.lmdb"}[mode]
    )
    if mode == "lmdb":
        _write_lmdb(path, mixed=False)
    elif mode == "hdf5":
        _write_hdf5(path)
    else:
        _write_directory(path)
    system = str(path) + ("#/system" if mode == "hdf5" else "")
    config = _config(
        system, mode="lmdb" if mode == "lmdb" else "directory", multitask=False
    )
    config["training"].update(seed=7, numb_steps=1, save_freq=1)
    states = []
    for external_seed in (1, 999):
        dp_random.seed(external_seed)
        trainer = get_trainer(deepcopy(config))
        try:
            states.append(collect_training_data_progress(trainer.training_data_by_task))
        finally:
            trainer._close_data_systems()
    assert states[0] == states[1]

    original = get_trainer(deepcopy(config))
    original.run()
    checkpoint = str(tmp_path / "model.ckpt-1.pt")
    config["training"]["seed"] = 12
    with pytest.raises(ValueError, match=r"training.seed changed"):
        get_trainer(deepcopy(config), restart_model=checkpoint)
    config["training"]["reset_data_progress"] = True
    restarted = get_trainer(config, restart_model=checkpoint)
    try:
        assert restarted.start_step == 1
        assert restarted._collect_data_progress()["configured_seed"] == 12
    finally:
        restarted._close_data_systems()


@pytest.mark.parametrize("mode", ["directory", "lmdb"])
def test_changed_world_size_retains_legacy_optimizer_restart(
    tmp_path, monkeypatch, caplog, mode
) -> None:
    """A changed topology keeps native restart state, but not saved data order."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / ("data" if mode == "directory" else "data.lmdb")
    if mode == "directory":
        _write_directory(path)
    else:
        _write_lmdb(path, mixed=False)
    config = _config(path, mode=mode, multitask=False)
    config["training"].update(numb_steps=3, save_freq=3)
    original = get_trainer(deepcopy(config))
    original.run()
    checkpoint = tmp_path / "model.ckpt-3.pt"
    state = torch.load(checkpoint, weights_only=True)
    checkpoint_optimizer = torch.load(
        checkpoint, map_location=DEVICE, weights_only=True
    )["optimizer"]["state"]
    progress = state.pop(DATA_PROGRESS_CHECKPOINT_KEY)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(state, legacy_path)
    # Exercise the topology fallback at the native checkpoint-load boundary.
    # The real 1-to-2-rank integration case remains in TestDDPRestart.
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


def test_chief_display_preserves_training_progress(tmp_path, monkeypatch) -> None:
    """Chief-only inactive-task and validation reads cannot move rank cursors."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    trainer = get_trainer(_config(path, mode="directory"))
    active = trainer.training_tasks["first"]
    result = trainer.train_step(active, 0)
    before = collect_training_data_progress(trainer.training_data_by_task)
    trainer.collect_display_results(
        trainer.training_tasks, active_task=active, step=0, step_result=result
    )
    assert collect_training_data_progress(trainer.training_data_by_task) == before
    trainer._close_data_systems()


def test_ddp_warmup_preserves_training_progress(tmp_path, monkeypatch) -> None:
    """Exercise the warmup body on CPU without invoking a compiler or NCCL."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    trainer = get_trainer(_config(path, mode="directory"))
    before = collect_training_data_progress(trainer.training_data_by_task)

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
    assert collect_training_data_progress(trainer.training_data_by_task) == before
    trainer._close_data_systems()


def _set_mock_rank(trainer: Trainer, rank: int) -> None:
    trainer.is_distributed = True
    trainer.rank = rank
    trainer.world_size = 2
    trainer.rank_context = RankContext(rank=rank, world_size=2)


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
    _set_mock_rank(trainer, rank)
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
    before = collect_training_data_progress(trainer.training_data_by_task)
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
            trainer.run_full_validation(
                step=step - 1, display_step=step, learning_rate=1e-3
            )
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
        trainer = Trainer.__new__(Trainer)
        _set_mock_rank(trainer, rank)
        trainer._configured_data_seed = 7
        trainer._task_rng = np.random.default_rng(7)
        trainer.training_data_by_task = {"Default": data}
        return trainer, data

    def read(data):
        return next_training_batch(data, filter_enabled=True, task_key="Default")

    originals = [make_rank(rank) for rank in range(2)]
    for _, data in originals:
        read(data)
    progress = [
        collect_training_data_progress(trainer.training_data_by_task)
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
        restore_training_data_progress(restored.training_data_by_task, local_progress)
        actual = [read(restored_data)["coord"] for _ in range(4)]
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(want, got)
        data.close()
        restored_data.close()


@pytest.mark.parametrize(
    "saved_size,current_size,rank", [(1, 2, 0), (1, 2, 1), (2, 1, 0), (2, 3, 2)]
)
def test_changed_world_size_leaves_data_and_rng_untouched(
    caplog, saved_size, current_size, rank
) -> None:
    """Topology fallback neither remaps a cursor nor restores another rank's RNG."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = rank
    trainer.world_size = current_size
    trainer._task_rng = np.random.default_rng(7)
    task_rng_state = deepcopy(trainer._task_rng.bit_generator.state)
    source = Mock()
    source.state_dict.return_value = {"cursor": 11}
    trainer.training_data_by_task = {"Default": source}
    local = collect_training_data_progress(trainer.training_data_by_task)
    local["tasks"]["Default"] = {"cursor": 99}
    progress = {"version": 1, "world_size": saved_size, "ranks": [local] * saved_size}
    dp_random.random(5)
    before = collect_training_data_progress(trainer.training_data_by_task)
    with patch(
        "deepmd.pt_expt.train.training.prepare_training_data_schedule"
    ) as restore:
        trainer._prepare_data_progress(progress)
    restore.assert_not_called()
    source.load_state_dict.assert_not_called()
    assert collect_training_data_progress(trainer.training_data_by_task) == before
    assert trainer._task_rng.bit_generator.state == task_rng_state
    assert ("Checkpoint world size changed" in caplog.text) == (rank == 0)


@pytest.mark.parametrize("rank", [0, 1])
def test_explicit_reset_leaves_every_task_and_rng_untouched(caplog, rank) -> None:
    """An explicit reset does not even invoke a task or shared RNG restore."""
    trainer = Trainer.__new__(Trainer)
    _set_mock_rank(trainer, rank)
    trainer._task_rng = np.random.default_rng(7)
    task_rng_state = deepcopy(trainer._task_rng.bit_generator.state)
    sources = {"first": Mock(), "second": Mock()}
    for index, source in enumerate(sources.values()):
        source.state_dict.return_value = {"cursor": index + 10}
    trainer.training_data_by_task = sources
    dp_random.seed(42)
    local = collect_training_data_progress(sources)
    for task in local["tasks"]:
        local["tasks"][task] = {"cursor": 99}
    progress = {"version": 1, "world_size": 2, "ranks": [local, local]}
    dp_random.random(5)
    before = collect_training_data_progress(sources)
    with (
        patch(
            "deepmd.pt_expt.train.training.prepare_training_data_schedule"
        ) as restore,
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
        ({"world_size": -1}, 1, True),
        ({"world_size": True}, 2, False),
        ({"world_size": 2.0}, 2, True),
        ({"world_size": "2"}, 1, False),
        ({"ranks": []}, 2, False),
        ({"ranks": {}}, 1, True),
        ({"ranks": [None, None]}, 1, False),
    ],
)
def test_malformed_rank_envelope_is_rejected(
    changed: dict, world_size: int, caplog: pytest.LogCaptureFixture, reset: bool
) -> None:
    """Validate the rank envelope before applying topology or reset policies."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = 0
    trainer.world_size = world_size
    trainer.training_data_by_task = {}
    local = collect_training_data_progress({})
    progress = {"version": 1, "world_size": 2, "ranks": [local, local]}
    with pytest.raises(ValueError, match=r"[Dd]ata-progress"):
        trainer._prepare_data_progress(progress | changed, reset=reset)
    assert "Checkpoint world size changed" not in caplog.text
    assert "training.reset_data_progress is true" not in caplog.text
    trainer._prepare_data_progress(None, reset=reset)
    assert "training.reset_data_progress is true" not in caplog.text


@pytest.mark.parametrize("saved_mode", ["synchronized", "independent"])
@pytest.mark.parametrize("current_size", [1, 2])
@pytest.mark.parametrize("reset", [False, True])
def test_task_sampling_mode_change_requires_reset(
    saved_mode, current_size, reset
) -> None:
    """A restart cannot silently switch the meaning of its saved task stream."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = 0
    trainer.world_size = current_size
    trainer._configured_data_seed = 19
    trainer.task_sampling = (
        "independent" if saved_mode == "synchronized" else "synchronized"
    )
    trainer._task_rng = np.random.default_rng(19)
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
    with patch(
        "deepmd.pt_expt.train.training.prepare_training_data_schedule"
    ) as restore:
        if reset:
            trainer._prepare_data_progress(progress, reset=True)
        else:
            with pytest.raises(ValueError, match="Task sampling changed"):
                trainer._prepare_data_progress(progress)
    restore.assert_not_called()
    assert trainer._task_rng.bit_generator.state == before


@pytest.mark.parametrize("missing_rank", [0, 1])
def test_independent_restart_requires_every_rank_rng(missing_rank) -> None:
    """Do not fall back to the chief's RNG when another rank's state is absent."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = 0
    trainer.world_size = 2
    trainer._configured_data_seed = 19
    trainer.task_sampling = "independent"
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


@pytest.mark.parametrize("sampling", ["synchronized", "independent"])
@pytest.mark.parametrize("multitask", [False, True])
def test_explicit_task_sampling_requires_multiple_models(
    tmp_path, sampling, multitask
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


@pytest.mark.parametrize("seed", [19, None])
def test_single_process_independent_restart(tmp_path, monkeypatch, seed) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    _write_directory(tmp_path / "data")
    config = _config(tmp_path / "data", mode="directory", task_sampling="independent")
    config["training"]["seed"] = seed
    trainer = get_trainer(deepcopy(config))
    expected = _record_training(trainer)
    restarted = get_trainer(
        deepcopy(config), restart_model=str(tmp_path / "model.ckpt-10.pt")
    )
    actual = _record_training(restarted)
    _assert_records_equal(expected[10:], actual)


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
                    trainer.select_task(trainer.training_tasks)
                for key in trainer.training_tasks.keys:
                    inputs, labels = trainer.get_data(task_key=key)
                    batches.append((inputs["coord"].clone(), labels["energy"].clone()))
        finally:
            trainer._close_data_systems()
        records.append(batches)
    for first, second in zip(*records, strict=True):
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_independent_topology_change_resets_all_progress(caplog) -> None:
    trainer = Trainer.__new__(Trainer)
    trainer.rank = 0
    trainer.world_size = 1
    trainer.task_sampling = "independent"
    trainer._task_rng = np.random.default_rng(19)
    before = deepcopy(trainer._task_rng.bit_generator.state)
    trainer.training_data_by_task = {}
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


def _ddp_task_probability_worker(
    rank: int, directory: str, rendezvous: str, sampling: str, first_probability: float
) -> None:
    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        config = _config(root / "data", mode="directory", task_sampling=sampling)
        config["training"].update(
            model_prob={"first": first_probability, "second": 1 - first_probability},
            save_ckpt=str(root / "model.ckpt"),
            disp_file=str(root / "lcurve.out"),
        )
        config = normalize(config, multi_task=True)
        trainer = get_trainer(config)
        try:
            choices = [
                trainer.select_task(trainer.training_tasks).key for _ in range(10000)
            ]
            ranks = [None, None]
            dist.all_gather_object(ranks, choices)
            for sequence in ranks:
                assert set(sequence) == {"first", "second"}
                # At p=0.1 or 0.9, 0.02 exceeds six binomial standard errors.
                # Check each rank: pooled counts could hide a fixed task per rank.
                assert sequence.count("first") / len(sequence) == pytest.approx(
                    first_probability, abs=0.02
                )
            assert (ranks[0] == ranks[1]) == (sampling == "synchronized")
        finally:
            trainer._close_data_systems()
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_ci
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize(
    ("sampling", "first_probability"), [("synchronized", 0.9), ("independent", 0.1)]
)
def test_two_rank_task_sampling_honors_model_prob(
    tmp_path, monkeypatch, sampling, first_probability
) -> None:
    """Both sampling modes preserve asymmetric task probabilities on every rank."""
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    _write_directory(tmp_path / "data")
    mp.spawn(
        _ddp_task_probability_worker,
        args=(
            str(tmp_path),
            (tmp_path / "rendezvous").as_uri(),
            sampling,
            first_probability,
        ),
        nprocs=2,
        join=True,
    )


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
        if mode == "directory":
            unseeded_config = deepcopy(config)
            unseeded_config["training"]["seed"] = None
            unseeded = get_trainer(unseeded_config)
            choices = [
                unseeded.select_task(unseeded.training_tasks).key for _ in range(64)
            ]
            ranks = [None, None]
            dist.all_gather_object(ranks, choices)
            assert (ranks[0] == ranks[1]) == (sampling == "synchronized")
            unseeded._close_data_systems()
        if sampling == "independent" and seed is not None:
            sequences = []
            for _ in range(2):
                fresh = get_trainer(deepcopy(config))
                try:
                    sequences.append(
                        [fresh.select_task(fresh.training_tasks).key for _ in range(64)]
                    )
                finally:
                    fresh._close_data_systems()
            assert sequences[0] == sequences[1]
            ranks = [None, None]
            dist.all_gather_object(ranks, sequences[0])
            assert ranks[0] != ranks[1]
        dp_random.seed([rank, 19])
        trainer = get_trainer(deepcopy(config))
        with preserve_training_data_progress(trainer.training_data_by_task):
            first = next(iter(trainer.training_data_by_task.values()))
            frames = [np.asarray(first.get_batch()["coord"]).tolist() for _ in range(8)]
        ranks = [None, None]
        dist.all_gather_object(ranks, frames)
        assert ranks[0] != ranks[1]
        torch.manual_seed(17 + rank)
        expected = _record_training(trainer, data_rng_draws=rank + 1)
        expected_draw = torch.rand(8)
        dist.all_gather_object(ranks, [record[0] for record in expected])
        assert (ranks[0] == ranks[1]) == (sampling == "synchronized")
        dist.barrier()
        dp_random.seed([rank, 9876])
        restarted = get_trainer(
            deepcopy(config), restart_model=str(root / "model.ckpt-10.pt")
        )
        actual = _record_training(restarted, data_rng_draws=rank + 1)
        _assert_records_equal(expected[10:], actual)
        assert torch.equal(torch.rand(8), expected_draw)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_ci
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize(
    ("mode", "sampling", "seed"),
    [
        ("directory", "synchronized", 19),
        ("directory", "independent", None),
        ("lmdb", "synchronized", None),
        ("lmdb", "independent", 19),
    ],
)
def test_two_rank_restart_preserves_each_rank(
    tmp_path, monkeypatch, mode, sampling, seed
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
    validator = resumed.full_validator
    monkeypatch.setattr(validator, "_iter_validation_data_systems", lambda: [system])
    predictions = iter(
        [
            {"energy": np.array([[2.0]]), "force": np.zeros((1, 12))},
            {"energy": np.zeros((1, 1)), "force": np.ones((1, 12))},
        ]
    )
    monkeypatch.setattr(
        validator, "_predict_outputs", lambda **kwargs: next(predictions)
    )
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


def test_training_tensorboard_frequency(tmp_path, monkeypatch):
    accumulator = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(
        numb_steps=3,
        tensorboard=True,
        tensorboard_freq=2,
        tensorboard_log_dir="events",
        disp_freq=3,
    )
    trainer = get_trainer(config)
    trainer.run()
    assert trainer.writer is None
    log = accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in log.Scalars("train/learning_rate")] == [1, 2]
    validation_tag = next(tag for tag in log.Tags()["scalars"] if "/validation/" in tag)
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3]
    from torch.utils.tensorboard import (
        SummaryWriter,
    )

    with SummaryWriter("events") as writer:
        writer.add_scalar("train/learning_rate", -1.0, 4)
    config["training"]["numb_steps"] = 6
    restart = get_trainer(config, restart_model="model.ckpt.pt")
    restart.run()
    log.Reload()
    rates = log.Scalars("train/learning_rate")
    assert [e.step for e in rates] == [1, 2, 4, 6]
    assert all(e.value >= 0 for e in rates)
    from tensorboard.backend.event_processing import (
        plugin_event_accumulator,
    )

    plugin = plugin_event_accumulator.EventAccumulator("events").Reload()
    assert [e.step for e in plugin.Tensors("train/learning_rate")] == [1, 2, 4, 6]
    assert [e.step for e in log.Scalars(validation_tag)] == [1, 3, 6]


def _ddp_event_worker(rank, directory, rendezvous):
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

        def read(is_train=True, task_key="Default"):
            inputs, labels = get_data(is_train=is_train, task_key=task_key)
            if is_train and rank == 1:
                labels["find_force"] = False
            return inputs, labels

        trainer.get_data = read
        write_event = trainer._write_train_event

        def record(task_key, step, metrics, lr):
            write_event(task_key, step, {**metrics, "probe": 2.0 + 2 * rank}, lr)

        trainer._write_train_event = record
        trainer.run()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_tensorboard_chief_owns_event_stream(tmp_path, monkeypatch):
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


def test_tensorboard_close_preserves_training_error(tmp_path, monkeypatch, caplog):
    pytest.importorskip("tensorboard")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data"
    _write_directory(path)
    config = _config(path, mode="directory", multitask=False)
    config["training"].update(numb_steps=2, tensorboard=True)
    trainer = get_trainer(config)
    writer = Mock()
    writer.close.side_effect = OSError("flush failed")
    monkeypatch.setattr("torch.utils.tensorboard.SummaryWriter", lambda **kw: writer)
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
    assert trainer.writer is None
    assert "flush failed" in caplog.text
