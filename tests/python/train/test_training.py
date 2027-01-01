# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training, validation, compilation and checkpoint behavior."""

import copy
import json
import math
import platform
from contextlib import (
    closing,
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

from deepmd.checkpoint import (
    read,
)
from deepmd.data.distance import (
    compute_min_pair_margin_batch,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.tasks import (
    TaskModels,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.metrics.reduction import (
    MetricTotal,
)
from deepmd.structures import (
    AtomicFrames,
)
from deepmd.train import (
    run,
)
from deepmd.train.batches import (
    Batch,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.update.adam import (
    WeightedAdam,
)
from deepmd.train.update.distributed import (
    run_on_chief,
)
from deepmd.train.update.hybrid_muon import (
    HybridMuonOptimizer,
)
from deepmd.train.workflow import (
    resolve_training,
)

from ...cases.models.dpa4 import (
    dpa4_model_config,
)
from ...cases.models.energy import (
    energy_model_params,
)
from ...cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from ...cases.training.compiled import (
    assert_compiled_predictions_match,
    assert_compiled_training_matches_eager,
    compare_training_step,
    paired_trainers,
)
from ...cases.training.config import (
    _create_small_system,
    _make_config,
    se_a_water_model,
)
from ..support.stat_file import (
    assert_energy_stat_cache_round_trip,
)

_DESCRIPTOR_DPA1_NO_ATTN = {
    "type": "dpa1",
    "sel": 12,
    "rcut_smth": 0.50,
    "rcut": 3.00,
    "neuron": [8, 16],
    "axis_neuron": 4,
    "attn_layer": 0,
    "precision": "float64",
    "seed": 1,
}


_MODEL_DPA4 = {
    "type": "dpa4",
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4",
        "sel": 20,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [0],
        "seed": 1,
    },
    "data_stat_nbatch": 1,
}


@pytest.mark.parametrize("resume_kind", ["init_model", "restart_model"])
def test_property_resume_with_omitted_distinguish_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_kind: str
) -> None:
    """An omitted checkpoint setting preserves the configured property statistics mode."""
    monkeypatch.chdir(tmp_path)
    config = _make_config()
    config["model"]["fitting_net"] = {
        "type": "property",
        "property_name": "property",
        "task_dim": 1,
        "intensive": True,
        "neuron": [4],
        "seed": 1,
        "distinguish_types": True,
    }
    config["loss"] = {"type": "property"}
    named = copy.deepcopy(config)
    config = resolve_training(config)[0]

    stored_params = copy.deepcopy(config["model"])
    stored_params["fitting_net"]["distinguish_types"] = False
    model = build(copy.deepcopy(stored_params)).to(DEVICE)
    source = TaskModels(model, model_params=stored_params)
    saved_train_infos = {
        "lr": 0.001,
        "step": 3,
        "full_validation_metric": "e:mae",
        "full_validation_topk_records": [{"metric": 0.25, "step": 2}],
    }
    optimizer = WeightedAdam(source.parameters(), lr=saved_train_infos["lr"])
    table = model.atomic_model.descriptor.type_embedding.adam_type_embedding
    optimizer.selected_rows = {table: (0, 1)}
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=DEVICE
    )
    atype = torch.tensor([[0, 1]], device=DEVICE)
    for _ in range(saved_train_infos["step"]):
        optimizer.zero_grad(set_to_none=True)
        (forward_graph(model, coord, atype)["property"] - 1.0).square().sum().backward()
        optimizer.step()
    source.train_infos = copy.deepcopy(saved_train_infos)
    stored_state = source.state_dict()
    stored_state["_extra_state"]["model_params"]["fitting_net"].pop("distinguish_types")
    stored_path = tmp_path / "without_distinguish_types.pt"
    torch.save(
        {
            "model": stored_state,
            "optimizer": optimizer.state_dict(),
            "optimizer_parameters": optimizer_parameters(source),
        },
        stored_path,
    )

    record = TrainingSource.load(init_model=str(stored_path))
    if resume_kind == "restart_model":
        # An unversioned optimizer payload can only initialize a model. Use
        # the training writer to construct the full restart fixture.
        with pytest.raises(ValueError, match="v4 training checkpoint"):
            TrainingSource.load(restart_model=str(stored_path))
        with closing(Trainer(*resolve_training(config, record))) as writer:
            stored_path = tmp_path / "full.pt"
            writer.wrapper.train_infos = copy.deepcopy(saved_train_infos)
            writer.clock.updates_applied = saved_train_infos["step"]
            writer.checkpoints.write_restart_checkpoint(
                stored_path,
                step=saved_train_infos["step"],
                data_progress=writer._collect_data_progress(),
                snapshot=(stored_state, optimizer.state_dict()),
            )
        record = TrainingSource.load(restart_model=str(stored_path))
    if resume_kind == "init_model":
        # Named and unnamed Default share weight paths and the same legacy
        # statistics convention when neither input declares the mode.
        branch = named["model"]
        del branch["fitting_net"]["distinguish_types"]
        named["model"] = {"model_dict": {"Default": branch}}
        del named["loss"]
        named["loss_dict"] = {"Default": {"type": "property"}}
        training = named["training"]
        training["data_dict"] = {
            "Default": {
                key: training.pop(key) for key in ("training_data", "validation_data")
            }
        }
        resolved, _ = resolve_training(named, record)
        branch = resolved["model"]["model_dict"]["Default"]
        assert branch["fitting_net"]["distinguish_types"] is False
    trainer = Trainer(*resolve_training(config, record))
    expected_train_infos = (
        saved_train_infos if resume_kind == "restart_model" else {"lr": 0, "step": 0}
    )
    assert trainer.start_step == expected_train_infos["step"]
    moments = optimizer.state_dict()["state"] if resume_kind == "restart_model" else {}
    torch.testing.assert_close(trainer.optimizer.state_dict()["state"], moments)
    assert trainer.wrapper.train_infos == expected_train_infos
    trained = trainer.tasks["Default"].model
    assert trained.atomic_model.fitting_net.get_distinguish_types() is True
    assert trainer.wrapper.model_params["fitting_net"]["distinguish_types"] is True

    trainer.save_checkpoint(trainer.start_step)
    trainer.close()
    checkpoint_path = tmp_path / "model.ckpt.pt"
    saved = read(checkpoint_path)
    extra_state = saved.state["_extra_state"]
    assert extra_state["model_params"]["fitting_net"]["distinguish_types"] is True
    assert extra_state["train_infos"] == expected_train_infos

    restored = saved.restore().to(DEVICE)
    assert restored.get_fitting_net().get_distinguish_types() is True
    torch.testing.assert_close(restored.state_dict(), trained.state_dict())
    original = torch.load(stored_path, map_location="cpu", weights_only=True)
    assert (
        "distinguish_types"
        not in original["model"]["_extra_state"]["model_params"]["fitting_net"]
    )

    if resume_kind == "restart_model":
        # An omitted setting must keep its meaning after the first restart
        # writes the effective statistics mode into the checkpoint.
        input_config = copy.deepcopy(config)
        del input_config["model"]["fitting_net"]["distinguish_types"]
        path = stored_path
        for directory in ("first", "second"):
            input_config["training"]["save_dir"] = directory
            restart = TrainingSource.load(restart_model=str(path))
            resumed = Trainer(*resolve_training(copy.deepcopy(input_config), restart))
            fitting = resumed.tasks["Default"].model.get_fitting_net()
            assert fitting.get_distinguish_types() is False
            resumed.save_checkpoint(resumed.start_step)
            path = resumed.ckpt_store.path_for(resumed.start_step)
            resumed.close()


def test_missing_required_property_in_lmdb(water: dict) -> None:
    """A missing observation retains the original key and calibration context."""
    from ...cases.data.lmdb import (
        training_array,
        training_frame,
        write_mixed_lmdb,
    )

    rows = [training_frame(6, i) for i in range(2)]
    rows[0]["gap"] = training_array(np.zeros(1))
    write_mixed_lmdb("missing.lmdb", [6, 6], rows)
    water["model"] = se_a_water_model()
    water["model"]["fitting_net"] = {
        "type": "property",
        "property_name": "gap",
        "neuron": [4],
    }
    water["loss"] = {"type": "property"}
    water["training"]["training_data"].update(systems=["missing.lmdb"], batch_size=2)
    with pytest.raises(
        RuntimeError,
        match=(
            r"Required LMDB field 'gap'.*frame 1 of .*missing\.lmdb.*\n"
            r"Rank 0 failed during statistics initialization for task 'Default'"
        ),
    ):
        Trainer(*resolve_training(water))


def test_property_constant_statistics_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Constant property statistics keep unit scale, live gradients and warm-start scales."""
    from deepmd.dpmodel.array_api import (
        to_numpy_array,
    )

    monkeypatch.chdir(tmp_path)
    coords_a = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.1, 0.0]],
            [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.1, 0.9, 0.0]],
        ],
        dtype=np.float64,
    )
    coords_b = np.array(
        [[[0.0, 0.0, 0.0], [0.9, -0.1, 0.0], [-0.1, 1.2, 0.0]]],
        dtype=np.float64,
    )
    systems = []
    for name, coords, types, values in (
        ("sys_a", coords_a, [0, 1, 1], np.array([[3.2, 1.0], [3.2, 5.0]])),
        ("sys_b", coords_b, [0, 0, 1], np.array([[3.2, 1.0]])),
    ):
        root = tmp_path / name
        (root / "set.000").mkdir(parents=True)
        (root / "type_map.raw").write_text("O\nH\nC\n")
        (root / "type.raw").write_text("\n".join(map(str, types)) + "\n")
        (root / "nopbc").touch()
        np.save(root / "set.000" / "coord.npy", coords.reshape(len(coords), -1))
        np.save(root / "set.000" / "gap.npy", values)
        systems.append(str(root))

    config = _make_config(numb_steps=1)
    config["model"] = {
        "type_map": ["O", "H", "C"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "sel": [4, 4, 4],
            "neuron": [4, 8],
            "axis_neuron": 2,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "property",
            "property_name": "gap",
            "task_dim": 2,
            "intensive": True,
            "distinguish_types": True,
            "neuron": [8],
            "precision": "float64",
            "seed": 2,
        },
        "data_stat_nbatch": 1,
    }
    config["loss"] = {"type": "property", "loss_func": "mse"}
    config["training"].pop("validation_data")
    config["training"]["training_data"] = {"systems": systems, "batch_size": [2, 1]}
    config["training"]["change_bias_after_training"] = True

    trainer = Trainer(*resolve_training(config))
    model = trainer.tasks["Default"].model
    # Column 0 is constant across mixed compositions (roundoff-only residual)
    # and falls back to unit scale for all types including unsampled C.
    # Column 1 keeps its true residual standard deviation sqrt(8 / 3).
    expected_std = np.tile([1.0, np.sqrt(8.0 / 3.0)], (1, 3, 1))
    np.testing.assert_allclose(
        to_numpy_array(model.atomic_model.out_std), expected_std, rtol=1e-12, atol=1e-12
    )

    coord = torch.as_tensor(coords_a, device=DEVICE)
    atype = torch.tensor([[0, 1, 1], [0, 1, 1]], device=DEVICE)
    pred = forward_graph(model, coord, atype)["gap"]
    assert not torch.allclose(pred[0, 0], pred[1, 0])
    model.zero_grad(set_to_none=True)
    ((pred[:, 0] - 5.0).square().sum()).backward()
    for module in (model.get_fitting_net(), model.get_descriptor()):
        assert any(
            p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters()
        )
    model.zero_grad(set_to_none=True)

    # Post-training residual calibration preserves the trained output scale.
    trainer.run()
    np.testing.assert_allclose(
        to_numpy_array(model.atomic_model.out_std), expected_std, rtol=1e-12, atol=1e-12
    )

    # Warm-start change-by-statistic shifts predictions by the residual offset
    # without overwriting out_std even when residuals are constant.
    with torch.no_grad():
        before = forward_graph(model, coord, atype)["gap"].cpu().numpy()
    shifted = before + np.array([[10.0, -4.0]])
    shift_sample = {
        "coord": coords_a,
        "atype": np.array([[0, 1, 1], [0, 1, 1]], dtype=np.int64),
        "box": None,
        "natoms": np.tile([3, 3, 1, 2, 0], (2, 1)),
        "gap": shifted,
        "find_gap": np.float32(1.0),
    }
    model.change_out_bias([shift_sample], bias_adjust_mode="change-by-statistic")
    np.testing.assert_allclose(
        to_numpy_array(model.atomic_model.out_std), expected_std, rtol=1e-12, atol=1e-12
    )
    with torch.no_grad():
        after = forward_graph(model, coord, atype)["gap"].cpu().numpy()
    np.testing.assert_allclose(after, shifted, rtol=1e-10, atol=1e-10)

    # Single-frame set-by-statistic yields exact zero std and falls back to 1.0.
    one_frame = {
        "coord": coords_a[:1],
        "atype": np.array([[0, 1, 1]], dtype=np.int64),
        "box": None,
        "natoms": np.array([[3, 3, 1, 2, 0]]),
        "gap": np.array([[3.2, 1.0]]),
        "find_gap": np.float32(1.0),
    }
    model.change_out_bias([one_frame], bias_adjust_mode="set-by-statistic")
    np.testing.assert_array_equal(
        to_numpy_array(model.atomic_model.out_std), np.ones((1, 3, 2))
    )
    model.zero_grad(set_to_none=True)
    (
        (forward_graph(model, coord[:1], atype[:1])["gap"] - 5.0).square().sum()
    ).backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters()
    )

    # Reloading a saved record with zero out_std preserves its stored prediction.
    record = model.serialize()
    record["@variables"]["out_std"] = np.zeros((1, 3, 2))
    legacy = type(model).deserialize(record).to(DEVICE).eval()
    assert not legacy.atomic_model.out_std.any()
    torch.testing.assert_close(
        forward_graph(legacy, coord[:1], atype[:1])["gap"],
        coord.new_tensor([[3.2, 1.0]]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_torch_energy_cache_round_trip_uses_fitting_outputs_only(
    tmp_path: Path,
) -> None:
    assert_energy_stat_cache_round_trip(
        lambda: build(energy_model_params()),
        tmp_path / "stat.hdf5",
    )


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


@pytest.fixture
def water(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Isolate training outputs, including statistics and checkpoint aliases."""
    monkeypatch.chdir(tmp_path)
    return _make_config(numb_steps=1)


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


def test_ema_full_validation_selects_its_own_best(
    water: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live and averaged weights have independent rankings and validation logs."""
    monkeypatch.setenv("DP_TF32_INFER", "invalid")
    monkeypatch.setenv("DP_AMP_INFER", "invalid")
    water["training"].update(numb_steps=2, save_freq=100, enable_ema=True)
    water["loss"]["symm_virial"] = True
    water["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "validation_freq": 1,
        "validation_metric": "E:MAE",
        "full_val_start": 0.0,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    config, _ = resolve_training(water)
    trainer = Trainer(copy.deepcopy(config))

    class Scores:
        def __init__(self, *metrics: float) -> None:
            self.metrics = iter(metrics)

        def __call__(self, batch: object) -> dict[str, MetricTotal]:
            return {"mae_e_per_atom": MetricTotal(next(self.metrics), 1.0)}

    trainer.full_validator.batches = trainer.ema_full_validator.batches = (None,)
    trainer.full_validator.compare = Scores(1.0, 3.0)
    trainer.ema_full_validator.compare = Scores(2.0, 0.5)
    trainer.run()

    for path in (Path("val.log"), Path("val_ema.log")):
        assert len(np.loadtxt(path, ndmin=2)) == 2
    records = "full_validation_topk_records"
    (live_record,) = trainer.wrapper.train_infos[records]
    (ema_record,) = trainer.checkpoints.ema_validation_state[records]
    assert (live_record["metric"], live_record["step"]) == (1.0, 1)
    assert (ema_record["metric"], ema_record["step"]) == (0.5, 2)
    (ema_path,) = Path.cwd().glob("best_ema.ckpt.*.pt")
    (live_path,) = Path.cwd().glob("best.ckpt.*.pt")
    assert ema_path.name == f"best_ema.ckpt.{ema_record['file_id']}-2.t-1.pt"
    assert live_path.name == f"best.ckpt.{live_record['file_id']}-1.t-1.pt"
    progress = read(live_path, include_progress=True).progress
    assert progress is not None
    (first_ema,) = progress["ema"]["validation_state"][records]
    assert (first_ema["metric"], first_ema["step"]) == (2.0, 1)
    best_ema = read(ema_path, include_progress=True)
    periodic_ema = read("model_ema.ckpt.pt", include_progress=True)
    for saved_ema in (best_ema, periodic_ema):
        assert saved_ema.progress == {}
        info = saved_ema.state["_extra_state"]["train_infos"]
        assert info["step"] == 2 and info[records] == [ema_record]
    assert best_ema.state.keys() == periodic_ema.state.keys()
    for key, value in periodic_ema.state.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                best_ema.state[key], value, rtol=0, atol=0, msg=key
            )

    regular = TrainingSource.load(restart_model="model.ckpt-2.pt")
    replay = copy.deepcopy(config)
    replay["training"]["disp_freq"] = 7
    restored = Trainer(*resolve_training(replay, regular))
    try:
        for validator, saved in (
            (restored.full_validator, live_record),
            (restored.ema_full_validator, ema_record),
        ):
            assert validator.state_store[records] == [saved]
            (best,) = validator.topk_records
            assert best.metric == saved["metric"]
            assert best.step == saved["step"]
            assert best.file_id == saved["file_id"]
    finally:
        restored.close()

    # A different virial convention invalidates both rankings without
    # disowning the retained files from the original run.
    changed = copy.deepcopy(config)
    changed["loss"]["symm_virial"] = False
    alternate = Trainer(
        *resolve_training(changed, TrainingSource.load(restart_model="model.ckpt-2.pt"))
    )
    try:
        assert not alternate.full_validator.topk_records
        assert not alternate.ema_full_validator.topk_records
        assert live_path.is_file() and ema_path.is_file()
    finally:
        alternate.close()

    # The live snapshot predates eviction of the first EMA checkpoint. Its
    # missing record must leave a vacancy even for a worse validation score.
    saved_ema = ema_path.read_bytes()
    config["training"]["save_ckpt"] = "replay.ckpt"
    resumed = Trainer(
        *resolve_training(config, TrainingSource.load(restart_model=str(live_path)))
    )
    assert ema_path.read_bytes() == saved_ema
    assert resumed.wrapper.train_infos[records] == [{**live_record, "protected": True}]
    assert resumed.checkpoints.ema_validation_state[records] == []
    for validator in (resumed.full_validator, resumed.ema_full_validator):
        validator.batches = (None,)
        validator.compare = Scores(3.0)
    resumed.run()
    assert ema_path.read_bytes() == saved_ema
    (replacement,) = resumed.checkpoints.ema_validation_state[records]
    assert (replacement["metric"], replacement["step"]) == (3.0, 2)
    assert replacement["file_id"] != ema_record["file_id"]


def test_ema_validation_without_averaging(water: dict) -> None:
    water["validating"] = {
        "ema_full_validation": True,
        "validation_freq": 1,
        "full_val_start": 0.0,
    }
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    assert trainer.full_validator is None
    assert trainer.ema_full_validator is None
    trainer.close()


def test_dpa4_long_range_update(water: dict) -> None:
    """A periodic LES force loss updates the latent charge network."""
    water["model"] = copy.deepcopy(_MODEL_DPA4)
    water["model"]["long_range"] = {
        "type": "latent_charge",
        "channels": 1,
        "periodic": True,
        "charge_net": {"neuron": [8, 8], "seed": 1},
        "kernel": {"type": "les", "alpha": 0.8},
        "charge_constraint": {"source": "neutral"},
    }
    water["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    network = trainer.tasks["Default"].model.atomic_model.long_range.charge_net
    before = {
        name: param.detach().clone() for name, param in network.named_parameters()
    }
    trainer.run()
    assert any(
        not torch.equal(before[name], param)
        for name, param in network.named_parameters()
    )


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


_BRIDGED_MODEL = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 8,
        "lmax": 2,
        "n_radial": 8,
        "seed": 1,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
    "bridging_method": "zbl",
    "data_stat_nbatch": 1,
}


def test_compiled_bridge_records_contacts(water: dict) -> None:
    """The compiled composition records contacts outside its learned energy graph."""
    water["model"] = copy.deepcopy(_BRIDGED_MODEL)
    # The clamp needs contacts from three distinct frames to establish its edge.
    water["training"].update(numb_steps=3, enable_compile=True)
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    task = trainer.tasks["Default"]
    clamp = task.model.atomic_model.models[0].descriptor.contact_clamp
    with torch.no_grad():
        clamp.edges[:2, :2] = 10.0
    trainer.run()
    assert task.executor._graphs
    # Only O-H contacts fall below the covalent start in these water frames.
    assert torch.isfinite(clamp.contacts[0, 1]).all()
    assert (clamp.edges[:2, :2] < 10.0).all()
    torch.testing.assert_close(clamp.edges[0, 1], clamp.contacts[0, 1, -1])
    assert clamp.edges[0, 1] < 1.2


def _decay_config(model: dict, *, force: bool = False) -> dict:
    config = _make_config("data", "data", numb_steps=1, model=model)
    config["training"].pop("validation_data")
    config["training"].update(disp_training=False, enable_compile=False)
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    config["loss"].update(
        start_pref_e=int(not force),
        limit_pref_e=int(not force),
        start_pref_f=int(force),
        limit_pref_f=int(force),
    )
    return config


@pytest.mark.parametrize("family", ["dpa4", "se", "dos"])
def test_absent_center_state(water: dict, family: str) -> None:
    """Only H centers participate, including normalized vacant O slots."""
    _create_small_system("data", natoms_o=0, natoms_h=4, nframes=1)
    model = dpa4_model_config() if family == "dpa4" else se_a_water_model()
    model["descriptor"].update(precision="float64")
    model["fitting_net"].update(precision="float64")
    model["data_stat_nbatch"] = 1
    if family == "se":
        model["descriptor"]["type_one_side"] = False
    if family == "dos":
        np.save("data/set.000/atom_dos.npy", np.arange(12.0).reshape(1, 12))
        model["fitting_net"].update(type="dos", numb_dos=3)
    else:
        model["preset_out_bias"] = {"energy": [0.0, 0.0]}
    config = _decay_config(model)
    if family == "dos":
        config["loss"] = {
            "type": "dos",
            "start_pref_ados": 1,
            "limit_pref_ados": 1,
            "start_pref_dos": 0,
            "limit_pref_dos": 0,
        }
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        atomic = task.model.atomic_model
        descriptor = atomic.descriptor
        before = {p: p.detach().clone() for p in atomic.parameters()}
        assert trainer.train_step(task, 0).step_applied
        state = trainer.optimizer.state
        if family == "dpa4":
            for table in (
                descriptor.type_embedding.adam_type_embedding,
                descriptor.env_seed_embedding.env_type_embed.adam_type_embedding,
            ):
                assert state[table]["step"].tolist() == [0, 1, 0]
                assert torch.equal(table[0], before[table][0])
                assert not torch.equal(table[1], before[table][1])
        else:
            nets = descriptor.embeddings if family == "se" else atomic.fitting_net.nets
            absent = (0, 2) if family == "se" else (0,)
            for index in absent:
                for parameter in nets[index].parameters():
                    assert parameter not in state
                    assert torch.equal(parameter, before[parameter])
            assert nets[1].layers[0].w.grad.abs().max() > 0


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


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(
    ("distance", "force", "exact"),
    [(1.0, False, False), (2.5, True, False), (1.7, True, False), (1.7, True, True)],
)
def test_switch_participation(
    water: dict, distance: float, force: bool, exact: bool
) -> None:
    """The additive offset contributes to force only inside the switch."""
    _create_small_system("data", natoms_o=2, natoms_h=0, nframes=1)
    Path("data/nopbc").touch()
    np.save("data/set.000/coord.npy", [[0, 0, 0, distance, 0, 0]])
    np.save("data/set.000/force.npy", np.zeros((1, 6)))
    np.save("data/set.000/energy.npy", [7.0])
    radius = np.arange(1, 31) * 0.1
    table = np.column_stack((radius, (3 - radius[:, None]) ** 2 * np.arange(1, 7)))
    np.savetxt("pair.table", table)
    model = se_a_water_model()
    model.update(
        type_map=["O", "H", "B"],
        use_srtab="pair.table",
        sw_rmin=1.2,
        sw_rmax=2.2,
        smin_alpha=0.1,
        descriptor=copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
        preset_out_bias={"energy": [0.0] * 3},
    )
    model["fitting_net"]["precision"] = "float64"
    config = _decay_config(model, force=force)
    with closing(Trainer(*resolve_training(config))) as trainer:
        task = trainer.tasks["Default"]
        net = task.model.atomic_model.models[0].fitting_net.nets[0]
        bias = net.output_layer.b
        before = bias.detach().clone()
        trainer.on_train_begin()
        batch = trainer.next_batch()
        labels = dict(batch.labels)
        if exact:
            labels["force"] = forward_graph(
                task.model, **batch.inputs, request=frozenset(("energy", "force"))
            )["force"].detach()
        with patch.object(
            trainer, "next_batch", return_value=Batch(batch.inputs, labels)
        ):
            result = trainer.train_step(task, 0)
        assert result.step_applied == (distance > 1.2)
        if distance < 1.2:
            assert not trainer.optimizer.state
        if distance == 1.7:
            assert bias in trainer.optimizer.state
            if exact:
                assert torch.count_nonzero(bias.grad) == 0
                torch.testing.assert_close(
                    bias, before * (1 - 0.5 * result.learning_rate)
                )
            else:
                assert bias.grad.abs().max() > 0
        else:
            assert bias not in trainer.optimizer.state
            assert torch.equal(bias, before)


def test_compiled_zbl(water: dict) -> None:
    """Compiled switching derivatives and continuation use the archived table."""
    water["model"] = se_a_water_model()
    table = Path("water.table")
    table.write_bytes(Path(SYNTHETIC_THREE_TYPE_TABLE).read_bytes())
    water["model"].update(
        type_map=["O", "H", "B"],
        use_srtab=str(table),
        smin_alpha=0.1,
        sw_rmin=0.2,
        sw_rmax=1.3,
        descriptor=copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
    )
    water["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    water["training"].update(numb_steps=2, save_freq=1)
    with paired_trainers(water) as (eager, compiled):
        assert_compiled_training_matches_eager(
            compiled, eager, *eager.next_batch(), outputs=("energy", "force", "virial")
        )
        compiled.run()

    table.unlink()
    water["training"].update(
        enable_compile=True, save_ckpt="resume", disp_file="resume.out"
    )
    source = TrainingSource.load(restart_model="model.ckpt-1.pt")
    with closing(Trainer(*resolve_training(water, source))) as resumed:
        assert resumed.start_step == 1
        resumed.run()
        torch.testing.assert_close(
            resumed.tasks["Default"].model.state_dict(),
            compiled.tasks["Default"].model.state_dict(),
        )
        torch.testing.assert_close(
            resumed.optimizer.state_dict()["state"],
            compiled.optimizer.state_dict()["state"],
        )


def test_compiled_silu_validation(water: dict) -> None:
    """Validation preserves SiLU energy derivatives without retaining gradients."""
    water["model"] = se_a_water_model()
    water["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    water["model"]["descriptor"]["activation_function"] = "silu"
    water["model"]["fitting_net"]["activation_function"] = "silu"
    water["validating"] = {"compiled_infer": True}
    with paired_trainers(water) as (eager, compiled):
        eager.wrapper.eval()
        compiled.wrapper.eval()
        inputs, labels = eager.next_batch()
        reference = forward_graph(eager.tasks["Default"].model, **inputs)
        task = compiled.tasks["Default"]
        compiled.wrapper(**inputs, cur_lr=1.0, label=labels)
        evaluate = task.validation_evaluator
        assert evaluate.executor._graphs and not task.executor._graphs
        types = inputs["atype"]
        box = inputs.get("box")
        frames = AtomicFrames(
            inputs["coord"].reshape(*types.shape, 3),
            types,
            pbc=box is not None,
            cell=box.reshape(-1, 3, 3) if box is not None else None,
        )
        actual = evaluate(frames)
        assert not any(value.requires_grad for value in actual.values())
        assert_compiled_predictions_match(
            {name: value.reshape_as(reference[name]) for name, value in actual.items()},
            {name: reference[name] for name in actual},
            outputs=("energy", "force", "virial"),
        )


@pytest.mark.parametrize(
    "descriptor",
    [
        {"l_schedule": [1, 1]},
        {
            "rcut": [3.0, 4.0],
            "l_schedule": [1, 2],
            "mixing_layers": [1, 2],
            "density_floor": 8.0,
            "readout_norm": True,
            "parity": True,
        },
    ],
    ids=["dpa4", "dpa45"],
)
def test_compiled_dpa4_gradients(water: dict, descriptor: dict) -> None:
    """Compare both scalar readout and varying block schedules through the force loss."""
    model = copy.deepcopy(_MODEL_DPA4)
    model["descriptor"].update(descriptor, so3_readout="mlp", precision="float64")
    model["fitting_net"]["precision"] = "float64"
    water["model"] = model
    water["loss"].update(
        start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
    )
    with paired_trainers(water) as (eager, compiled):
        assert_compiled_training_matches_eager(compiled, eager, *eager.next_batch())


def test_epoch_length_and_training_batch(water: dict) -> None:
    """With one frame per step a partial epoch must cover the requested frames."""
    training = water["training"]
    del training["numb_steps"]
    training["numb_epoch"] = 1.0 / 3
    data = Path(training["training_data"]["systems"][0])
    nframes = len(np.load(data / "set.000" / "coord.npy"))
    config, _ = resolve_training(water)
    trainer = Trainer(config)
    assert trainer.num_steps == math.ceil(nframes / 3)
    inputs, labels = trainer.next_batch()
    coord = inputs["coord"]
    assert inputs["atype"].dtype in (torch.int32, torch.int64)
    assert labels["energy"].numel() == 1
    assert labels["force"].numel() == coord.numel()
    assert not coord.requires_grad
    trainer.wrapper(**inputs, label=labels, cur_lr=1e-3)
    trainer.close()
    assert not coord.requires_grad


def _filtered_trainer(water: dict, threshold: float) -> Trainer:
    script = copy.deepcopy(water)
    script["training"]["training_data"].update(batch_size=8, min_pair_dist=threshold)
    config, _ = resolve_training(script)
    return Trainer(config)


def test_min_pair_distance_filter(water: dict) -> None:
    """Derive a separating threshold from geometry and train on the retained frames."""
    probe = _filtered_trainer(water, 1e-3)
    inputs, labels = probe.next_batch()
    probe.close()
    assert labels["pair_margin"].numel() == 8
    distances = compute_min_pair_margin_batch(
        inputs["coord"].cpu().numpy(),
        inputs["box"].cpu().numpy(),
        inputs["atype"].cpu().numpy(),
        1.0,
    )
    threshold = float(np.median(distances))
    assert (distances < threshold).any()
    trainer = _filtered_trainer(water, threshold)
    inputs, labels = trainer.next_batch()
    kept = labels["pair_margin"].reshape(-1)
    assert (kept >= 1.0).all()
    assert 0 < kept.numel() < 8
    assert inputs["coord"].shape[0] == labels["energy"].shape[0] == kept.numel()
    _, validation = trainer.next_batch(is_train=False)
    assert "pair_margin" not in validation
    trainer.run()
    assert Path("model.ckpt-1.pt").is_file()
    water["training"]["save_dir"] = "filtered"
    with pytest.raises(RuntimeError, match="minimum pair distance filter"):
        _filtered_trainer(water, 100.0)


def test_bridge_filter_is_opt_in(water: dict) -> None:
    """Only the dataset can discard a configuration for short contacts."""
    water["model"] = _BRIDGED_MODEL
    for threshold in (0.0, 0.9):
        trainer = _filtered_trainer(water, threshold)
        try:
            _, labels = trainer.next_batch()
            assert ("pair_margin" in labels) == (threshold > 0.0)
        finally:
            trainer.close()


def test_bounded_neighbors_persist_across_restart(water: dict) -> None:
    """Automatic search honors the explicit limit recorded by a bounded descriptor."""
    water["model"] = se_a_water_model()
    water["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
    config, _ = resolve_training(water)
    with patch(
        "deepmd.execution.neighbor.nvalchemi.runtime.is_nv_available",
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


@pytest.mark.parametrize("excluded", [False, True], ids=["zero_weight", "no_centers"])
def test_inactive_term_has_no_update(water: dict, excluded: bool) -> None:
    """An unused learned term has neither optimizer slots nor AdamW decay."""
    children = [dpa4_model_config(), dpa4_model_config()]
    if excluded:
        _create_small_system("hydrogen", natoms_o=0, natoms_h=4, nframes=2)
        water["training"]["training_data"]["systems"] = ["hydrogen"]
        children[0]["atom_exclude_types"] = [1]
    water["model"] = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": children,
        "weights": [1.0 if excluded else 0.0, 1.0],
        "preset_out_bias": {"energy": [0.0, 0.0]},
    }
    water["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    with closing(Trainer(*resolve_training(water))) as trainer:
        task = trainer.tasks["Default"]
        dormant, active = task.model.atomic_model.models
        before = [p.detach().clone() for p in dormant.parameters()]
        assert trainer.train_step(task, 0).step_applied
        assert any(p in trainer.optimizer.state for p in active.descriptor.parameters())
        for p, initial in zip(dormant.parameters(), before, strict=True):
            assert p.grad is None
            assert p not in trainer.optimizer.state
            torch.testing.assert_close(p, initial, rtol=0, atol=0)


def test_no_active_term_to_train(water: dict) -> None:
    """An identically zero sum cannot learn even when both networks are unfrozen."""
    water["model"] = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": [dpa4_model_config(), dpa4_model_config()],
        "weights": [0.0, 0.0],
        "preset_out_bias": {"energy": [0.0, 0.0]},
    }
    with pytest.raises(ValueError, match="No trainable parameter"):
        run(water)
    assert not list(Path().glob("*.pt"))


@pytest.mark.parametrize("field", ["energy", "atom_ener_coeff", "atom_pref"])
def test_nonfinite_mae_rejected_before_update(water: dict, field: str) -> None:
    """Identify a shuffled source frame even when the MAE gradient stays finite."""
    _create_small_system("water", nframes=4)
    labels = np.zeros(4 if field == "energy" else (4, 6))
    if field == "atom_ener_coeff":
        water["loss"]["enable_atom_ener_coeff"] = True
        labels[:, 0] = -1.0
    if field == "atom_pref":
        water["loss"].update(start_pref_pf=1.0, limit_pref_pf=1.0)
    labels[2] = -1.0 if field == "atom_pref" else np.nan
    np.save(f"water/set.000/{field}.npy", labels)
    water["model"] = se_a_water_model()
    water["model"]["preset_out_bias"] = {"energy": [0.0, 0.0]}
    water["loss"].update(loss_func="mae", start_pref_f=0, limit_pref_f=0)
    water["training"]["training_data"].update(systems=["water"], batch_size=4)
    water["training"]["disp_training"] = False
    with closing(Trainer(*resolve_training(water))) as trainer:
        with pytest.raises(RuntimeError if field == "energy" else ValueError) as error:
            trainer.run()
        message = str(error.value)
        assert "Rank 0, task 'Default', source 0" in message
        assert f"({Path('water').absolute()}), frame 2" in message
        assert field in message
        if field == "energy":
            assert "Non-finite training loss for energy" in message
        assert not trainer.optimizer.state
        assert trainer.clock.updates_applied == 0
    assert not list(Path().glob("*.pt"))


@pytest.mark.parametrize(
    ("gradient", "clip", "precision", "failure"),
    [
        (math.inf, 0.0, "float32", "gradient norm"),
        (1e308, 1.0, "float64", "gradient norm"),
        (1e21, 0.0, "float32", "optimizer state"),
    ],
)
def test_nonfinite_update_stops_before_ema(
    water: dict, gradient: float, clip: float, precision: str, failure: str
) -> None:
    """Reject a bad norm before AdamW and a bad moment before advancing time."""
    water["model"] = se_a_water_model()
    for component in ("descriptor", "fitting_net"):
        water["model"][component]["precision"] = precision
    water["training"].update(
        gradient_max_norm=clip, disp_training=False, enable_ema=True
    )
    water["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    with closing(Trainer(*resolve_training(water))) as trainer:
        parameter = next(
            p
            for p in trainer.wrapper.parameters()
            if p.requires_grad and p.numel() >= 4
        )
        before = parameter.detach().clone()
        shadows = copy.deepcopy(trainer.model_ema.shadow_params)
        with (
            parameter.register_hook(lambda grad: torch.full_like(grad, gradient)),
            pytest.raises(FloatingPointError, match=failure),
        ):
            trainer.run()
        if failure == "gradient norm":
            assert not trainer.optimizer.state
            torch.testing.assert_close(parameter, before, rtol=0, atol=0)
        assert trainer.clock.updates_applied == 0
        torch.testing.assert_close(
            trainer.model_ema.shadow_params, shadows, rtol=0, atol=0
        )
    assert not list(Path().glob("*.pt"))


@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_compiled_batch_shapes(water: dict, descriptor: str) -> None:
    """Reuse one executor cache entry across changes of frame, node and edge count."""
    water["model"] = se_a_water_model()
    _create_small_system("small")
    training = water["training"]["training_data"]
    training["systems"].append("small")
    training["batch_size"] = "auto"
    water["loss"].update(
        start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
    )
    if descriptor == "dpa1":
        water["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
        water["training"]["neighbor_graph_method"] = "dense"
        water["loss"].update(loss_func="mae", f_use_norm=True)

    with paired_trainers(water) as (eager, compiled):
        shapes = []
        with patch("deepmd.sampling_rng.choice", side_effect=[0, 1, 0]):
            for _ in range(3):
                inputs, labels = eager.next_batch()
                shapes.append(inputs["atype"].shape)
                compare_training_step(compiled, eager, inputs, labels)
        assert shapes[0] == shapes[2]
        assert all(a != b for a, b in zip(shapes[0], shapes[1], strict=True))


def test_compiled_varying_nframes_with_params(water: dict) -> None:
    """Frame and atom feature widths must stay fixed when batch sizes equal them."""
    water["model"] = se_a_water_model()
    from ...cases.training.multitask import (
        _generate_random_data_dir,
    )

    systems = ["eight", "four"]
    for system, natoms, seed in zip(systems, (8, 4), (42, 137), strict=True):
        _generate_random_data_dir(
            system,
            atom_types=[i % 2 for i in range(natoms)],
            nframes=4,
            seed=seed,
            nfparam=2,
            naparam=3,
        )
    water["model"]["fitting_net"].update(numb_fparam=2, numb_aparam=3)
    water["training"]["training_data"].update(systems=systems, batch_size=[2, 3])
    water["training"]["validation_data"]["systems"] = systems[:1]
    with paired_trainers(water) as (eager, compiled):
        with patch("deepmd.sampling_rng.choice", side_effect=[0, 1, 0]):
            for nframes, natoms in [(2, 8), (3, 4), (2, 8)]:
                inputs, labels = eager.next_batch()
                assert inputs["atype"].shape == (nframes, natoms)
                assert inputs["fparam"].shape == (nframes, 2)
                assert inputs["aparam"].shape == (nframes, 3 * natoms)
                compare_training_step(
                    compiled, eager, inputs, labels, outputs=("energy", "force")
                )


def test_compile_warns_dpa1_with_attention(
    water: dict, caplog: pytest.LogCaptureFixture
) -> None:
    water["model"] = se_a_water_model()
    water["model"]["descriptor"] = {**_DESCRIPTOR_DPA1_NO_ATTN, "attn_layer": 2}
    water["training"]["enable_compile"] = True
    config, _ = resolve_training(water)
    with closing(Trainer(config)) as trainer:
        assert "attention layer" in caplog.text
        assert trainer.tasks["Default"].executor is not None
