# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import math
from contextlib import (
    closing,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch
from dargs.dargs import (
    ArgumentKeyError,
)

from deepmd.atomistic.pair_distance import (
    compute_min_pair_margin_batch,
)
from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.stats.bias import (
    compute_output_stats,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.loss.potential.energy import (
    EnergyLoss,
)
from deepmd.train.loss.properties.frame import (
    PropertyLoss,
)
from deepmd.train.loss.properties.tensor import (
    TensorLoss,
)
from deepmd.train.optimizer.adam import (
    WeightedAdam,
)
from deepmd.train.prepare.samples import (
    make_stat_input,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.progress.sampling import (
    preserve_training_data_progress,
)
from deepmd.train.sampling.delivery.batch import (
    next_training_batch,
    to_device,
)
from deepmd.train.sampling.npy.stream import (
    DeepmdDataSystem,
)
from deepmd.train.session.input import (
    bind_tasks,
    normalize,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    get_additional_data_requirement,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.cases.model_inputs.se_a import (
    energy_model_params,
    se_a_water_model,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    _BRIDGED_MODEL,
    _make_config,
    single_species_input,
)


def _readout_model(fitting: dict) -> torch.nn.Module:
    """Build a small model sharing one descriptor across distinct output kinds."""
    from deepmd.dpmodel import (
        build,
    )

    return build(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [4, 4],
                "rcut": 3.0,
                "rcut_smth": 2.0,
                "neuron": [2, 4],
                "axis_neuron": 2,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {"neuron": [4], "seed": GLOBAL_SEED, **fitting},
        }
    )


def test_loss_binding_respects_output_kind() -> None:
    """Only the property objective may consume an arbitrary named frame vector."""
    from deepmd.train.loss.properties.frame import (
        PropertyLoss,
    )
    from deepmd.train.loss.properties.tensor import (
        DOSLoss,
    )
    from deepmd.train.loss.supervision.definition import (
        build_loss,
    )

    for kind, field, width in (
        ("ener", "force", 6),
        ("ener_spin", "energy", 1),
        ("population", "population", 4),
        ("grid_density", "density", 2),
        ("unimol", "coord_update", 3),
    ):
        model = _readout_model(
            {"type": "property", "property_name": field, "task_dim": width}
        )
        with pytest.raises(ValueError, match="property"):
            build_loss({"type": kind}, model, 1e-3)
        assert build_loss({"type": "property"}, model, 1e-3).var_name == field

    dipole = _readout_model({"type": "dipole"})
    with pytest.raises(ValueError, match="property"):
        PropertyLoss.from_config(dipole, 1e-3)
    dipole_loss = TensorLoss.from_config(dipole, 1e-3, pref=1.0, pref_atomic=1.0)
    assert dipole_loss.required_outputs == {"dipole", "global_dipole"}
    assert [(r.key, r.ndof, r.atomic) for r in dipole_loss.label_requirement] == [
        ("atomic_dipole", 3, True),
        ("dipole", 3, False),
    ]

    polar = _readout_model({"type": "polar"})
    polar_loss = TensorLoss.from_config(polar, 1e-3, pref=1.0, pref_atomic=1.0)
    assert polar_loss.required_outputs == {"polar", "global_polar"}
    assert [(r.key, r.ndof, r.atomic) for r in polar_loss.label_requirement] == [
        ("atomic_polarizability", 9, True),
        ("polarizability", 9, False),
    ]

    for task_dim in (2, 3):
        prop_dipole = _readout_model(
            {"type": "property", "property_name": "dipole", "task_dim": task_dim}
        )
        with pytest.raises(ValueError, match="dipole or polar"):
            TensorLoss.from_config(prop_dipole, 1e-3, pref=1.0, pref_atomic=1.0)
        prop_loss = PropertyLoss.from_config(prop_dipole, 1e-3)
        assert prop_loss.var_name == "dipole"
        assert prop_loss.task_dim == task_dim
        assert prop_loss.required_outputs == {"dipole"}

    prop_default = _readout_model({"type": "property", "task_dim": 2})
    with pytest.raises(ValueError, match="dipole or polar"):
        TensorLoss.from_config(prop_default, 1e-3, pref=1.0, pref_atomic=1.0)

    dos = _readout_model({"type": "dos", "numb_dos": 5})
    dos_loss = DOSLoss.from_config(
        dos,
        1e-3,
        start_pref_dos=1.0,
        limit_pref_dos=1.0,
        start_pref_ados=1.0,
        limit_pref_ados=1.0,
    )
    assert dos_loss.required_outputs == {"atom_dos", "dos"}
    assert [(r.key, r.ndof, r.atomic) for r in dos_loss.label_requirement] == [
        ("atom_dos", 5, True),
        ("dos", 5, False),
    ]

    prop_dos = _readout_model(
        {"type": "property", "property_name": "dos", "task_dim": 5}
    )
    with pytest.raises(ValueError, match="DOS model"):
        DOSLoss.from_config(prop_dos, 1e-3, start_pref_dos=1.0, limit_pref_dos=1.0)

    with pytest.raises(ValueError, match="global_tensor_name"):
        TensorLoss("property", 2, "dipole", pref=1.0)

    custom = TensorLoss(
        "quadrupole", 5, "quadrupole", pref=1.0, global_tensor_name="global_quadrupole"
    )
    assert custom.required_outputs == {"global_quadrupole"}


@pytest.mark.parametrize("name", ["type", "pair_margin", "hessian", "label:type"])
def test_property_training_observations(tmp_path: Path, name: str) -> None:
    """Statistics and supervision read the same literal property beside the geometry."""
    target = np.array([[2.5, -0.5]])
    frame = {
        "coord": np.array([[0.0, 0, 0, 1, 0, 0]]),
        "box": np.eye(3).reshape(1, 9) * 8,
        name: target,
    }
    system = write_system(tmp_path / "data", np.array([0, 1]), [frame])
    data = DeepmdDataSystem([system], 1)
    data.add_data_requirements(PropertyLoss(2, name).label_requirement)
    np.testing.assert_array_equal(make_stat_input(data, 1)[0][name], target)
    inputs, labels = to_device(next_training_batch(data))
    np.testing.assert_array_equal(inputs["atype"].cpu(), [[0, 1]])
    np.testing.assert_array_equal(labels[name].cpu(), target)


def test_polar_training_observations(training_config: dict) -> None:
    """Training consumes the declared atom and frame matrices in channel order."""
    model = se_a_water_model()
    model["fitting_net"]["type"] = "polar"
    training_config["model"] = model
    training_config["loss"] = {"type": "tensor", "pref_atomic": 1, "pref": 1}
    sites = np.arange(27, dtype=np.float64).reshape(3, 3, 3)
    total = sites.sum(axis=0)
    for directory in Path("data").glob("set.*"):
        np.save(directory / "atomic_polarizability.npy", [sites, sites])
        np.save(directory / "polarizability.npy", [total, total])
    with closing(Trainer(*resolve_training(training_config))) as trainer:
        (task,) = trainer.tasks.values()
        _, labels = to_device(next_training_batch(task.training_data))
    np.testing.assert_array_equal(
        labels["atom_polarizability"].cpu(), sites.reshape(1, -1)
    )
    np.testing.assert_array_equal(labels["polarizability"].cpu(), total.reshape(1, -1))


def test_property_cannot_replace_a_model_input(training_config: dict) -> None:
    """The data reader routes fparam to inputs even for an unconditional model."""
    training_config["model"]["fitting_net"] = {
        "type": "property",
        "property_name": "fparam",
        "neuron": [4],
    }
    training_config["loss"] = {"type": "property"}
    with pytest.raises(ValueError, match="label 'fparam' conflicts"):
        Trainer(*resolve_training(training_config))


@pytest.mark.parametrize("default", [None, [0.0, 1.0]])
def test_fparam_data_requirement(default: list[float] | None) -> None:
    """Frame parameters are mandatory unless the fitting supplies a default."""
    params = energy_model_params()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=0, default_fparam=default)
    (field,) = get_additional_data_requirement(build(params))
    assert field.key == "fparam"
    assert field.ndof == 2
    assert field.must is (default is None)
    if default is None:
        assert field.source_policy == "tracked"
        assert field.default == 0.0
    else:
        assert field.source_policy == "default"
        np.testing.assert_array_equal(field.default, default)


@pytest.mark.parametrize("force_set", [0, 1])
def test_mixed_set_statistics_and_force_gradient(
    tmp_path: Path, force_set: int
) -> None:
    """Each label contributes exactly once regardless of which set is read first."""
    energy = 100000.001
    sets = [
        {"coord": np.array([[1.0, 0.0, 0.0]]), "force": np.full((1, 3), 3.0)},
        {"coord": np.array([[4.0, 0.0, 0.0]]), "energy": np.array([[energy]])},
    ]
    if force_set:
        sets.reverse()
    (tmp_path / "nopbc").touch()
    system = write_system(tmp_path, np.array([0]), sets)
    loss = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    data = DeepmdDataSystem([system], "mixed:2")
    data.add_data_requirements(loss.label_requirement)
    with preserve_training_data_progress({"statistics": data}):
        samples = make_stat_input(data, nbatches=2)
        bias, _ = compute_output_stats(samples, 1, "energy")
    np.testing.assert_allclose(bias["energy"], [[energy]])

    inputs, labels = to_device(next_training_batch(data))
    assert labels["energy"].max().item() == energy
    coord = inputs["coord"]
    weight = coord.new_tensor(1.0, requires_grad=True)
    model = {
        "energy": torch.full_like(labels["energy"], energy),
        "force": (coord[:, :1] * weight).expand(-1, 3),
        "mask": inputs["atype"] >= 0,
    }
    value, metrics = loss(1.0, 1, model, labels)
    value.backward()
    # Only x = 1 carries force labels. The objective is (w - 3)^2.
    assert value.item() == 4.0
    assert metrics["rmse_f"].item() == 2.0
    assert weight.grad.item() == -4.0


@pytest.mark.parametrize("cache", ["stats", "stats.h5"])
def test_statistics_cache_sample_identity(
    tmp_path: Path, training_config: dict, cache: str
) -> None:
    """Cache lookup honors both the batch budget and row multiplicities."""
    system = write_system(
        tmp_path / "hydrogen",
        np.array([1]),
        [{"coord": np.zeros((2, 3)), "energy": np.array([2.0, 8.0])}],
        type_map=["O", "H"],
    )
    (Path(system) / "nopbc").touch()
    training_config["model"] = se_a_water_model()
    training_config["loss"] = {"type": "ener", "start_pref_f": 0, "limit_pref_f": 0}
    training = training_config["training"]
    training.pop("validation_data", None)
    training.update(
        stat_file=cache, training_data={"systems": [system], "batch_size": 1}
    )

    def bias(budget: int, mode: str) -> float:
        training_config["model"]["data_stat_nbatch"] = budget
        training["stat_file_mode"] = mode
        args = resolve_training(training_config)
        with closing(Trainer(*args, compute_neighbor_stats=False)) as trainer:
            model = trainer.tasks["Default"].model
            return float(model.get_out_bias().flatten()[1])

    assert bias(1, "update") == pytest.approx(2.0)
    assert bias(1, "read") == pytest.approx(2.0)
    with pytest.raises(ValueError, match="sample"):
        bias(2, "read")
    assert bias(2, "update") == pytest.approx(5.0)
    np.save(Path(system) / "set.000" / "numb_copy.npy", [0, 1])
    with pytest.raises(ValueError, match="sample"):
        bias(1, "read")
    assert bias(1, "update") == pytest.approx(8.0)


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
    model = build(copy.deepcopy(stored_params)).to(default_device())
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
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1]], device=default_device())
    for _ in range(saved_train_infos["step"]):
        optimizer.zero_grad(set_to_none=True)
        (forward_graph(model, coord, atype)["property"] - 1.0).square().sum().backward()
        optimizer.step()
    stored_state = source.state_dict()
    stored_state["_extra_state"]["train_infos"] = copy.deepcopy(saved_train_infos)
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
            writer.wrapper.train_infos = {
                k: v for k, v in saved_train_infos.items() if k != "step"
            }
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
        saved_train_infos if resume_kind == "restart_model" else {"step": 0}
    )
    assert trainer.start_step == record.progress.batches_consumed
    assert trainer.start_step == expected_train_infos["step"]
    moments = optimizer.state_dict()["state"] if resume_kind == "restart_model" else {}
    torch.testing.assert_close(trainer.optimizer.state_dict()["state"], moments)
    assert trainer.wrapper.train_infos == {
        k: v for k, v in expected_train_infos.items() if k != "step"
    }
    assert "train_infos" not in trainer.wrapper.state_dict()["_extra_state"]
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

    restored = saved.restore().to(default_device())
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
    from tests.cases.sources.lmdb import (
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
    from deepmd.tensors.array_api import (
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

    coord = torch.as_tensor(coords_a, device=default_device())
    atype = torch.tensor([[0, 1, 1], [0, 1, 1]], device=default_device())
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
    legacy = type(model).deserialize(record).to(default_device()).eval()
    assert not legacy.atomic_model.out_std.any()
    torch.testing.assert_close(
        forward_graph(legacy, coord[:1], atype[:1])["gap"],
        coord.new_tensor([[3.2, 1.0]]),
        rtol=1e-12,
        atol=1e-12,
    )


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
    """Bridging preserves short contacts unless the data explicitly filter them."""
    distances = np.array([0.75, 1.0, 1.25, 0.5, 1.5, 1.75, 0.625, 1.125])
    coord = np.zeros((8, 6))
    coord[:, 3] = distances
    frame_ids = np.arange(8, dtype=np.float64)
    system = write_system(
        Path("pairs"),
        np.array([0, 1]),
        [
            {
                "coord": coord,
                "energy": frame_ids,
                "force": np.zeros_like(coord),
                "box": np.tile(10.0 * np.eye(3).reshape(9), (8, 1)),
            }
        ],
        type_map=["O", "H"],
    )
    water["model"] = copy.deepcopy(_BRIDGED_MODEL)
    water["training"]["training_data"]["systems"] = [system]
    for threshold in (0.0, 1.0):
        with closing(_filtered_trainer(water, threshold)) as trainer:
            inputs, labels = trainer.next_batch()
            assert ("pair_margin" in labels) == (threshold > 0.0)
            ids = labels["energy"].flatten().cpu().numpy()
            order = np.argsort(ids)
            keep = distances >= threshold
            np.testing.assert_array_equal(ids[order], frame_ids[keep])
            positions = inputs["coord"].reshape(-1, 6).cpu().numpy()
            np.testing.assert_array_equal(positions[order], coord[keep])
            if threshold:
                margins = labels["pair_margin"].flatten().cpu().numpy()
                np.testing.assert_array_equal(margins[order], distances[keep])


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "task_names", [None, ("only",), ("Default",), ("first", "second")]
)
def test_omitted_loss_resolves_independent_energy_defaults(
    task_names: tuple[str, ...] | None,
) -> None:
    """Omitting loss or loss_dict resolves the default ener objective per task."""
    data = {"training_data": {"systems": ["dataset"]}}
    model: dict[str, Any] = {"preset": "dpa4c-nano-v20261111"}
    training: dict[str, Any] = {"numb_steps": 10}
    if task_names is None:
        training.update(data)
    else:
        model["model_dict"] = {name: {} for name in task_names}
        training["data_dict"] = {name: copy.deepcopy(data) for name in task_names}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }
    explicit = copy.deepcopy(config)
    if task_names is None:
        explicit["loss"] = {}
    else:
        explicit["loss_dict"] = {name: {} for name in task_names}

    resolved, _ = resolve_training(copy.deepcopy(config))
    expected, _ = resolve_training(explicit)
    assert resolved == expected

    tasks = list(bind_tasks(resolved))
    assert [task.key for task in tasks] == list(task_names or ("Default",))
    for task in tasks:
        assert task.loss_params["type"] == "ener"
        assert task.loss_params["start_pref_e"] == 0.02
        assert task.loss_params["limit_pref_e"] == 1.0
    if len(tasks) > 1:
        assert tasks[0].loss_params is not tasks[1].loss_params
        resolved["loss_dict"][tasks[0].key]["start_pref_e"] = 5.0
        assert resolved["loss_dict"][tasks[1].key]["start_pref_e"] == 0.02


@pytest.mark.cpu_ci
def test_omitted_single_task_loss_supports_full_validation() -> None:
    """Full validation sees the default energy weights when loss is omitted."""
    config = single_species_input({"systems": "train"})
    config["learning_rate"] = {"start_lr": 0.001}
    config["training"]["validation_data"] = {"systems": "valid"}
    config["validating"] = {"full_validation": True}

    normalized, _ = resolve_training(copy.deepcopy(config))
    assert normalized["loss"]["type"] == "ener"
    assert normalized["loss"]["start_pref_e"] == 0.02
    assert normalized["loss"]["limit_pref_e"] == 1.0

    config["validating"]["validation_metric"] = "V:MAE"
    with pytest.raises(ValueError, match="start_pref_v"):
        resolve_training(config)


@pytest.mark.cpu_ci
@pytest.mark.parametrize("task_names", [("only",), ("first", "second")])
def test_explicit_loss_dict_must_still_cover_every_task(
    task_names: tuple[str, ...],
) -> None:
    """An explicit loss_dict cannot omit tasks or supply unknown task names."""
    model = {
        "model_dict": {
            name: {
                "type_map": ["H"],
                "descriptor": {"type": "se_e2_a", "sel": [1]},
                "fitting_net": {},
            }
            for name in task_names
        }
    }
    base = {
        "model": model,
        "training": {
            "numb_steps": 1,
            "data_dict": {
                name: {"training_data": {"systems": "dataset"}} for name in task_names
            },
        },
    }
    for bad_loss_dict, message in (
        ({}, task_names[0]),
        ({"other": {}, **{name: {} for name in task_names[1:]}}, task_names[0]),
        ({**{name: {} for name in task_names}, "extra": {}}, "unknown tasks"),
    ):
        cfg = {**copy.deepcopy(base), "loss_dict": bad_loss_dict}
        with pytest.raises(ValueError, match=message):
            normalize(cfg)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "task_names,expected_location",
    [
        (None, "training"),
        (("only",), "training/data_dict/only"),
        (("first", "second"), "training/data_dict/second"),
    ],
)
def test_missing_training_data_is_diagnosed_upfront(
    task_names: tuple[str, ...] | None,
    expected_location: str,
) -> None:
    """Complete inputs reject omitted training_data before task readers open."""
    model: dict[str, Any] = {
        "type_map": ["H"],
        "descriptor": {"type": "se_e2_a", "sel": [1]},
        "fitting_net": {},
    }
    training: dict[str, Any] = {"numb_steps": 1}
    if task_names is not None:
        model = {"model_dict": {name: copy.deepcopy(model) for name in task_names}}
        training["data_dict"] = {
            name: {"training_data": {"systems": "dataset"}} for name in task_names
        }
        del training["data_dict"][task_names[-1]]["training_data"]
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }

    with pytest.raises(ArgumentKeyError, match=expected_location):
        resolve_training(copy.deepcopy(config))
