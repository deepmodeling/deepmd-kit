# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training, validation, compilation and checkpoint behavior."""

import copy
import math
import platform
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.data.array.system import (
    DeepmdDataSystem,
)
from deepmd.data.distance import (
    compute_min_pair_margin_batch,
    pair_half_thresholds,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.programs import compiler as compile_module
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.infer.session.torch import (
    InferenceSession,
)
from deepmd.train import run as training_module
from deepmd.train.loss import (
    EnergyLoss,
)
from deepmd.train.tasks import (
    TrainingTask,
    get_additional_data_requirement,
)
from deepmd.train.update.hybrid_muon import (
    HybridMuonOptimizer,
)
from deepmd.train.workflow import (
    get_trainer,
    resolve_training,
)

from ...cases.paths import (
    WATER_TABLE,
)
from ...cases.training.config import (
    _create_small_system,
    _make_config,
)
from ..execution.programs.compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
    assert_compiled_predictions_match,
    assert_compiled_training_matches_eager,
)
from ..support.stat_file import (
    assert_energy_stat_cache_round_trip,
    energy_model_params,
)


@REQUIRES_SUPPORTED_COMPILE
def test_finalize_compiled_lower_indexing_and_tiling(monkeypatch) -> None:
    from torch._inductor.codegen.simd import (
        SIMDScheduling,
    )

    # Start from a permissive scheduler even if another test compiled earlier.
    monkeypatch.setattr(SIMDScheduling, "_dp_force_int64_patched", False, raising=False)
    monkeypatch.setattr(
        SIMDScheduling, "can_use_32bit_indexing", staticmethod(lambda *args: True)
    )

    called = False

    def capture(module, *, options, **kwargs):
        nonlocal called
        called = True
        assert not SIMDScheduling.can_use_32bit_indexing(1, [])
        assert options["triton.max_tiles"] == 1
        return module

    monkeypatch.setattr(torch, "compile", capture)
    graph = torch.fx.Graph()
    graph.output(graph.placeholder("value"))
    compile_module.compile_lower(
        torch.fx.GraphModule(torch.nn.Module(), graph), compile_opts=None
    )
    assert called


def test_finalize_compiled_lower_relaxes_views(monkeypatch) -> None:
    """The shared compile tail preserves runtime-dependent reshape semantics."""
    graph = torch.fx.Graph()
    value = graph.placeholder("value")
    viewed = graph.call_function(torch.ops.aten.view.default, (value, (2, 3)))
    graph.output(viewed)
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    monkeypatch.setattr(compile_module, "apply_global_compile_patches", lambda: None)
    monkeypatch.setattr(torch, "compile", lambda module, **_kwargs: module)
    compiled = compile_module.compile_lower(traced, compile_opts=None)

    targets = [
        node.target for node in compiled.graph.nodes if node.op == "call_function"
    ]
    assert torch.ops.aten.view.default not in targets
    assert torch.ops.aten.reshape.default in targets


@REQUIRES_SUPPORTED_COMPILE
def test_finalize_compiled_lower_traces_element_counts_in_one_frame(
    monkeypatch,
) -> None:
    """Dynamo traces the element count of a one-element tensor without a break."""
    graph = torch.fx.Graph()
    index = graph.placeholder("index")
    count = graph.call_function(torch.ops.aten.sym_numel.default, (index,))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (index, count)))
    traced = torch.fx.GraphModule(torch.nn.Module(), graph)

    monkeypatch.setattr(compile_module, "apply_global_compile_patches", lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "compile", lambda module, **_kwargs: module)
        lowered = compile_module.compile_lower(traced, compile_opts=None)

    # Dynamo specializes an axis of length one, so the count is an integer;
    # ``fullgraph`` turns a graph break into an error.
    compiled = torch.compile(lowered, backend="eager", dynamic=True, fullgraph=True)
    index = torch.arange(1, device="cpu")
    torch.testing.assert_close(compiled(index), index + 1)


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
def test_legacy_property_resume_preserves_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_kind: str
) -> None:
    """Loading an older file preserves the configured property statistics mode."""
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
    config = normalize(update_deepmd_input(config, warning=False))

    # The checkpoint passed to the trainer retains its original legacy metadata.
    legacy_params = copy.deepcopy(config["model"])
    legacy_params["fitting_net"]["distinguish_types"] = False
    model = get_model(copy.deepcopy(legacy_params)).to(DEVICE)
    source = ModelState(model, model_params=legacy_params)
    saved_train_infos = {
        "lr": 0.001,
        "step": 3,
        "full_validation_metric": "e:mae",
        "full_validation_topk_records": [{"metric": 0.25, "step": 2}],
    }
    optimizer = torch.optim.Adam(source.parameters(), lr=saved_train_infos["lr"])
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64, device=DEVICE
    )
    atype = torch.tensor([[0, 1]], device=DEVICE)
    for _ in range(saved_train_infos["step"]):
        optimizer.zero_grad(set_to_none=True)
        (model(coord, atype)["property"] - 1.0).square().sum().backward()
        optimizer.step()
    source.train_infos = copy.deepcopy(saved_train_infos)
    legacy_state = source.state_dict()
    legacy_state["_extra_state"]["model_params"]["fitting_net"].pop("distinguish_types")
    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {"model": legacy_state, "optimizer": optimizer.state_dict()}, legacy_path
    )

    trainer = get_trainer(config, **{resume_kind: str(legacy_path)})
    expected_train_infos = (
        saved_train_infos if resume_kind == "restart_model" else {"lr": 0, "step": 0}
    )
    assert trainer.start_step == expected_train_infos["step"]
    moments = optimizer.state_dict()["state"] if resume_kind == "restart_model" else {}
    torch.testing.assert_close(trainer.optimizer.state_dict()["state"], moments)
    assert trainer._unwrapped.train_infos == expected_train_infos
    trained = trainer.tasks["Default"].model
    assert trained.atomic_model.fitting_net.get_distinguish_types() is True
    assert trainer._unwrapped.model_params["fitting_net"]["distinguish_types"] is True

    trainer.save_checkpoint(trainer.start_step)
    checkpoint_path = tmp_path / "model.ckpt.pt"
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    extra_state = saved["model"]["_extra_state"]
    assert extra_state["model_params"]["fitting_net"]["distinguish_types"] is True
    assert extra_state["train_infos"] == expected_train_infos

    # Use the inference loader, which reconstructs the model from saved metadata.
    loaded = InferenceSession(
        str(checkpoint_path),
        auto_batch_size=False,
    )
    assert loaded.get_model().atomic_model.fitting_net.get_distinguish_types() is True
    torch.testing.assert_close(loaded.get_model().state_dict(), trained.state_dict())
    original = torch.load(legacy_path, map_location="cpu", weights_only=True)
    assert (
        "distinguish_types"
        not in original["model"]["_extra_state"]["model_params"]["fitting_net"]
    )

    if resume_kind == "restart_model":
        # An omitted setting must keep its meaning after the first restart
        # writes the effective statistics mode into the checkpoint.
        from deepmd.train.progress.checkpoint import (
            TrainingSource,
        )

        input_config = copy.deepcopy(config)
        del input_config["model"]["fitting_net"]["distinguish_types"]
        for path in (legacy_path, checkpoint_path):
            restart = TrainingSource.load(restart_model=str(path))
            resolved, _, _ = resolve_training(copy.deepcopy(input_config), restart)
            resumed = get_trainer(resolved, source=restart)
            fitting = resumed.tasks["Default"].model.get_fitting_net()
            assert fitting.get_distinguish_types() is False
            resumed.save_checkpoint(resumed.start_step)
            resumed._close_data_systems()


def test_torch_energy_cache_round_trip_uses_fitting_outputs_only(
    tmp_path: Path,
) -> None:
    assert_energy_stat_cache_round_trip(
        lambda: get_model(energy_model_params()),
        tmp_path / "stat.hdf5",
    )


def test_torch_distributed_statistics_failure_reaches_peer_rank() -> None:
    from deepmd.train.run import (
        Trainer,
    )

    trainer = Trainer.__new__(Trainer)
    trainer.is_distributed = True
    trainer.rank = 1
    action = Mock()

    def report_chief_failure(holder: list[bool], **_: object) -> None:
        holder[0] = True

    with (
        patch(
            "deepmd.train.run.dist.broadcast_object_list",
            side_effect=report_chief_failure,
        ),
        pytest.raises(RuntimeError, match="Rank 0 failed during statistics"),
    ):
        trainer._run_on_chief(action, operation="statistics initialization")

    action.assert_not_called()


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
    """Warmup starts at zero without replacing the optimizer's reference rate."""
    water["training"]["numb_steps"] = 4
    water["optimizer"] = {"type": optimizer}
    water["learning_rate"] = {
        "type": schedule,
        "start_lr": 1e-3,
        "stop_lr": 1e-5,
        "warmup_steps": 1,
    }
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    assert isinstance(trainer.optimizer, optimizer_class)
    assert trainer.lr_schedule.value(0) == 0
    assert trainer.scheduler.get_last_lr() == [0.0] * len(
        trainer.optimizer.param_groups
    )
    assert all(group["initial_lr"] == 1e-3 for group in trainer.optimizer.param_groups)


def test_invalid_training_options(water: dict) -> None:
    config, _, _ = resolve_training(water)
    config["training"]["neighbor_graph_method"] = "nv"
    with pytest.raises(ValueError, match="full-neighborhood model"):
        get_trainer(copy.deepcopy(config))
    config["training"]["neighbor_graph_method"] = "dense"
    config["optimizer"] = {"type": "unknown"}
    with pytest.raises(ValueError, match="Unsupported optimizer type: unknown"):
        get_trainer(config)


def test_ema_full_validation_selects_its_own_best(water: dict) -> None:
    """Live and averaged weights have independent rankings and validation logs."""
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
    config, _, _ = resolve_training(water)
    trainer = get_trainer(copy.deepcopy(config))
    for validator in (trainer.full_validator, trainer.ema_full_validator):
        assert validator.state_store["full_validation_symm_virial"] is True
    with (
        patch.object(
            trainer.full_validator,
            "evaluate_all_systems",
            side_effect=[{"mae_e_per_atom": 1.0}, {"mae_e_per_atom": 3.0}],
        ),
        patch.object(
            trainer.ema_full_validator,
            "evaluate_all_systems",
            side_effect=[{"mae_e_per_atom": 2.0}, {"mae_e_per_atom": 0.5}],
        ),
    ):
        trainer.run()

    for path in (Path("val.log"), Path("val_ema.log")):
        assert len(np.loadtxt(path, ndmin=2)) == 2
    records = "full_validation_topk_records"
    assert trainer._unwrapped.train_infos[records] == [{"metric": 1.0, "step": 1}]
    assert trainer.model_ema.validation_state[records] == [{"metric": 0.5, "step": 2}]
    assert not Path("best_ema.ckpt-1.t-1.pt").exists()
    assert not Path("best.ckpt-2.t-1.pt").exists()
    ema_path = Path("best_ema.ckpt-2.t-1.pt")
    best_ema = torch.load(ema_path, weights_only=True)
    assert set(best_ema) == {"model"}
    live_path = "best.ckpt-1.t-1.pt"
    live = torch.load(live_path, weights_only=True)
    assert live["ema"]["validation_state"][records] == [{"metric": 2.0, "step": 1}]
    periodic_ema = torch.load("model_ema.ckpt.pt", weights_only=True)
    for key, value in periodic_ema["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(
                best_ema["model"][key], value, rtol=0, atol=0, msg=key
            )

    # The live snapshot predates eviction of the first EMA checkpoint. Its
    # missing record must leave a vacancy even for a worse validation score.
    saved_ema = ema_path.read_bytes()
    resumed = get_trainer(config, restart_model=live_path)
    assert ema_path.read_bytes() == saved_ema
    assert resumed._unwrapped.train_infos[records] == [{"metric": 1.0, "step": 1}]
    assert resumed.model_ema.validation_state[records] == []
    with patch(
        "deepmd.train.reporting.selection.FullValidator.evaluate_all_systems",
        return_value={"mae_e_per_atom": 3.0},
    ):
        resumed.run()
    assert ema_path.is_file()
    assert resumed.model_ema.validation_state[records] == [{"metric": 3.0, "step": 2}]


def test_ema_validation_without_averaging(water: dict) -> None:
    water["validating"] = {
        "ema_full_validation": True,
        "validation_freq": 1,
        "full_val_start": 0.0,
    }
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    assert trainer.full_validator is None
    assert trainer.ema_full_validator is None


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
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    network = trainer.tasks["Default"].model.atomic_model.long_range.charge_net
    before = {
        name: param.detach().clone() for name, param in network.named_parameters()
    }
    trainer.run()
    assert any(
        not torch.equal(before[name], param)
        for name, param in network.named_parameters()
    )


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


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_bridge_records_contacts(water: dict) -> None:
    """The compiled composition records contacts outside its learned energy graph."""
    water["model"] = copy.deepcopy(_BRIDGED_MODEL)
    # The clamp needs contacts from three distinct frames to establish its edge.
    water["training"].update(numb_steps=3, enable_compile=True)
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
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


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_zbl(water: dict) -> None:
    """The learned and tabulated potentials share a bounded graph."""
    table = Path("water.table")
    table.write_bytes(Path(WATER_TABLE).read_bytes())
    water["model"].update(
        type_map=["O", "H", "B"],
        use_srtab=str(table),
        smin_alpha=0.1,
        sw_rmin=0.2,
        sw_rmax=1.0,
        descriptor=copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN),
    )
    water["training"]["enable_compile"] = True
    config, _, _ = resolve_training(water)
    trainer = get_trainer(copy.deepcopy(config))
    trainer.run()
    assert trainer.tasks["Default"].executor._graphs

    # Continuation uses the archived table even if the input file is absent.
    table.unlink()
    resumed = get_trainer(config, restart_model="model.ckpt-1.pt")
    assert resumed.start_step == 1
    torch.testing.assert_close(
        resumed.tasks["Default"].model.state_dict(),
        trainer.tasks["Default"].model.state_dict(),
        rtol=0,
        atol=0,
    )


def _paired_trainers(
    script: dict,
) -> tuple[training_module.Trainer, training_module.Trainer]:
    """Start eager and compiled execution with identical weights and statistics."""
    config, _, _ = resolve_training(script)
    eager = get_trainer(copy.deepcopy(config))
    config["training"]["enable_compile"] = True
    compiled = get_trainer(config)
    compiled.wrapper.load_state_dict(eager.wrapper.state_dict())
    assert eager.tasks["Default"].executor is None
    assert not compiled.tasks["Default"].executor._graphs
    return eager, compiled


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_silu_validation(water: dict) -> None:
    """Validation preserves SiLU energy derivatives without retaining gradients."""
    water["loss"].update(start_pref_v=1.0, limit_pref_v=1.0)
    water["model"]["descriptor"]["activation_function"] = "silu"
    water["model"]["fitting_net"]["activation_function"] = "silu"
    water["validating"] = {"compiled_infer": True}
    eager, compiled = _paired_trainers(water)
    eager.wrapper.eval()
    compiled.wrapper.eval()
    inputs, _ = eager.get_data()
    reference = eager.tasks["Default"].model(**inputs)
    executor = compiled.tasks["Default"].executor
    actual = executor(**inputs)
    assert executor._graphs
    assert not actual["energy"].requires_grad
    assert_compiled_predictions_match(actual, reference)


@REQUIRES_SUPPORTED_COMPILE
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
    model["descriptor"].update(
        descriptor, so3_readout="mlp", precision="float64", use_amp=False
    )
    model["fitting_net"]["precision"] = "float64"
    water["model"] = model
    water["loss"].update(
        start_pref_v=1.0, limit_pref_v=1.0, start_pref_ae=1.0, limit_pref_ae=1.0
    )
    eager, compiled = _paired_trainers(water)
    assert_compiled_training_matches_eager(compiled, eager, *eager.get_data())


def test_epoch_length_and_training_batch(water: dict) -> None:
    """With one frame per step a partial epoch must cover the requested frames."""
    training = water["training"]
    del training["numb_steps"]
    training["numb_epoch"] = 1.0 / 3
    data = Path(training["training_data"]["systems"][0])
    nframes = len(np.load(data / "set.000" / "coord.npy"))
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    assert trainer.num_steps == math.ceil(nframes / 3)
    inputs, labels = trainer.get_data()
    coord = inputs["coord"]
    assert inputs["atype"].dtype in (torch.int32, torch.int64)
    assert labels["energy"].numel() == 1
    assert labels["force"].numel() == coord.numel()
    assert not coord.requires_grad
    trainer.wrapper(**inputs, label=labels, cur_lr=1e-3)
    assert not coord.requires_grad


@pytest.mark.parametrize("has_valid_frame", [False, True])
def test_replicated_numpy_filter_reads_a_complete_local_pass(
    tmp_path: Path,
    has_valid_frame: bool,
) -> None:
    """A replicated NumPy reader scans both frames independently of rank count."""
    set_dir = tmp_path / "set.000"
    set_dir.mkdir()
    np.savetxt(tmp_path / "type.raw", [0, 1], fmt="%d")
    np.save(
        set_dir / "coord.npy",
        np.array(
            [
                [0.0, 0.0, 0.0, distance, 0.0, 0.0]
                for distance in (0.1, 2.0 if has_valid_frame else 0.2)
            ]
        ),
    )
    np.save(set_dir / "box.npy", np.tile((6.0 * np.eye(3)).reshape(1, 9), (2, 1)))
    data = DeepmdDataSystem(
        [str(tmp_path)], batch_size=1, test_size=1, type_map=["O", "H"]
    )
    data.add_data_requirements(
        [DataRequirementItem("pair_margin", 1, default=0.5, source_policy="derived")]
    )
    trainer = training_module.Trainer.__new__(training_module.Trainer)
    trainer.world_size = 4
    task = TrainingTask(
        "Default",
        torch.nn.Module(),
        EnergyLoss(1.0),
        training_data=data,
        filter_enabled=True,
    )
    trainer.tasks = {task.key: task}
    with (
        patch("deepmd.data.array.reader.dp_random.shuffle"),
        patch.object(data, "get_batch", wraps=data.get_batch) as get_batch,
    ):
        if has_valid_frame:
            _, labels = trainer.get_data(is_train=True)
            assert float(labels["pair_margin"].reshape(-1)[0]) >= 1.0
        else:
            with pytest.raises(RuntimeError, match="2 consecutive batches"):
                trainer.get_data(is_train=True)
        assert get_batch.call_count == 2


def _filtered_trainer(water: dict, threshold: float) -> training_module.Trainer:
    script = copy.deepcopy(water)
    script["training"]["training_data"].update(batch_size=8, min_pair_dist=threshold)
    config, _, _ = resolve_training(script)
    return get_trainer(config)


def test_min_pair_distance_filter(water: dict) -> None:
    """Derive a separating threshold from geometry and train on the retained frames."""
    probe = _filtered_trainer(water, 1e-3)
    inputs, labels = probe.get_data()
    assert labels["pair_margin"].numel() == 8
    distances = compute_min_pair_margin_batch(
        inputs["coord"].cpu().numpy(),
        inputs["box"].cpu().numpy(),
        inputs["atype"].cpu().numpy(),
        pair_half_thresholds(1.0, 8),
    )
    threshold = float(np.median(distances))
    assert (distances < threshold).any()
    trainer = _filtered_trainer(water, threshold)
    inputs, labels = trainer.get_data()
    kept = labels["pair_margin"].reshape(-1)
    assert (kept >= 1.0).all()
    assert 0 < kept.numel() < 8
    assert inputs["coord"].shape[0] == labels["energy"].shape[0] == kept.numel()
    _, validation = trainer.get_data(is_train=False)
    assert "pair_margin" not in validation
    trainer.run()
    assert Path("model.ckpt-1.pt").is_file()
    with pytest.raises(RuntimeError, match="beyond the filter radius"):
        _filtered_trainer(water, 100.0)


def test_bridge_filter_is_opt_in(water: dict) -> None:
    """Only the dataset can discard a configuration for short contacts."""
    water["model"] = _BRIDGED_MODEL
    _, unfiltered = _filtered_trainer(water, 0.0).get_data()
    assert "pair_margin" not in unfiltered
    _, filtered = _filtered_trainer(water, 0.9).get_data()
    assert "pair_margin" in filtered


@pytest.mark.parametrize("default", [None, [0.0, 1.0]])
def test_fparam_data_requirement(default: list[float] | None) -> None:
    """Frame parameters are mandatory unless the fitting supplies a default."""
    params = energy_model_params()
    params["fitting_net"].update(numb_fparam=2, numb_aparam=0, default_fparam=default)
    (field,) = get_additional_data_requirement(get_model(params))
    assert field.key == "fparam"
    assert field.ndof == 2
    assert field.must is (default is None)
    if default is None:
        assert field.source_policy == "tracked"
        assert field.default == 0.0
    else:
        assert field.source_policy == "default"
        np.testing.assert_array_equal(field.default, default)


def test_bounded_neighbors_persist_across_restart(water: dict) -> None:
    """Automatic search honors the explicit limit recorded by a bounded descriptor."""
    water["model"]["descriptor"] = copy.deepcopy(_DESCRIPTOR_DPA1_NO_ATTN)
    config, _, _ = resolve_training(water)
    with patch(
        "deepmd.execution.neighbor.nvalchemi.runtime.is_nv_available",
        return_value=False,
    ):
        trainer = get_trainer(copy.deepcopy(config))
    task = trainer.tasks["Default"]
    assert task.model.neighbor_graph_method == "dense"
    descriptor = task.model.atomic_model.descriptor
    assert descriptor.uses_graph_lower()
    descriptor.disable_graph_lower()
    trainer.run()

    config["training"].update(numb_steps=2, save_freq=2)
    resumed = get_trainer(config, restart_model="model.ckpt.pt")
    model = resumed.tasks["Default"].model
    assert not model.atomic_model.descriptor.uses_graph_lower()
    assert model.neighbor_graph_method == "auto"
    resumed.run()
    assert Path("model.ckpt-2.pt").is_file()


def _logged_steps() -> list[int]:
    with open("lcurve.out") as curve:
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
    config, _, _ = resolve_training(water)
    trainer = get_trainer(copy.deepcopy(config))
    assert trainer.tasks["Default"].model.neighbor_graph_method == "dense"
    trainer.run()
    for prefix in ("model", "model_ema"):
        assert sorted(directory.glob(f"{prefix}.ckpt-*.pt")) == [
            directory / f"{prefix}.ckpt-{step}.pt" for step in (2, 3)
        ]
        alias = Path(f"{prefix}.ckpt.pt")
        assert alias.is_file()
        if platform.system() != "Windows":
            assert alias.resolve() == directory.resolve() / f"{prefix}.ckpt-3.pt"
    saved = directory / "model.ckpt-3.pt"
    live = torch.load(saved, weights_only=True)
    deployment = torch.load("model_ema.ckpt.pt", weights_only=True)
    assert "ema" in live
    assert set(deployment) == {"model"}
    assert any(
        not torch.equal(value, live["model"][key])
        for key, value in deployment["model"].items()
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value)
    )
    config["training"]["numb_steps"] = 4
    resumed = get_trainer(copy.deepcopy(config), restart_model=str(saved))
    assert resumed.start_step == 3
    assert resumed.scheduler.get_last_lr()[0] == pytest.approx(
        resumed.lr_schedule.value(3), abs=1e-10
    )
    torch.testing.assert_close(
        resumed.model_ema.shadow_params, trainer.model_ema.shadow_params, atol=0, rtol=0
    )
    resumed.run()
    assert _logged_steps() == [1, 2, 3, 4]

    config["training"].update(numb_steps=1, max_ckpt_keep=1, ckpt_keep_ratio=None)
    fresh = get_trainer(config, init_model=str(saved))
    assert fresh.start_step == 0
    assert not fresh.optimizer.state
    fresh.run()
    assert _logged_steps() == [1]
    assert list(directory.glob("model.ckpt-*.pt")) == [directory / "model.ckpt-1.pt"]


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_restart(water: dict) -> None:
    """Resume eager weights with compilation, reload the result and continue."""
    water["training"].update(numb_steps=3, disp_freq=1)
    config, _, _ = resolve_training(water)
    initial = copy.deepcopy(config)
    initial["training"]["numb_steps"] = 1
    get_trainer(initial).run()
    for step in (1, 2):
        script = copy.deepcopy(config)
        script["training"].update(enable_compile=True, numb_steps=step + 1)
        trainer = get_trainer(script, restart_model=f"model.ckpt-{step}.pt")
        task = trainer.tasks["Default"]
        assert task.model is trainer.wrapper.model[task.key]
        assert trainer.start_step == step
        assert trainer.scheduler.get_last_lr()[0] == pytest.approx(
            trainer.lr_schedule.value(step), abs=1e-10
        )
        trainer.run()
        assert task.executor._graphs
        assert _logged_steps()[-1] == step + 1
    state = torch.load("model.ckpt-3.pt", map_location="cpu", weights_only=True)
    eager = get_trainer(config)
    eager._unwrapped.load_state_dict(state["model"], strict=True)


def test_diverged_interval_is_not_checkpointed(water: dict) -> None:
    """With display disabled the gradient guard must still reject a bad checkpoint."""
    water["training"].update(gradient_max_norm=1.0, disp_training=False)
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    with torch.no_grad():
        next(trainer.tasks["Default"].model.parameters()).fill_(float("inf"))
    with pytest.raises(RuntimeError, match="diverged"):
        trainer.run()
    assert not list(Path().glob("*.pt"))


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("descriptor", ["se_e2_a", "dpa1"])
def test_compiled_batch_shapes(water: dict, descriptor: str) -> None:
    """Reuse one trace across changes of frame, node and edge count and back."""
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

    eager, compiled = _paired_trainers(water)
    shapes = []
    with patch("deepmd.data.array.system.dp_random.choice", side_effect=[0, 1, 0]):
        for _ in range(3):
            inputs, labels = eager.get_data()
            shapes.append(inputs["atype"].shape)
            assert_compiled_training_matches_eager(compiled, eager, inputs, labels)
            assert len(compiled.tasks["Default"].executor._graphs) == 1
            eager._optimizer_step()
            compiled._optimizer_step()
    assert shapes[0] == shapes[2]
    assert all(a != b for a, b in zip(shapes[0], shapes[1], strict=True))


@REQUIRES_SUPPORTED_COMPILE
def test_compiled_varying_nframes_with_params(water: dict) -> None:
    """Frame and atom feature widths must stay fixed when batch sizes equal them."""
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
    eager, compiled = _paired_trainers(water)
    with patch("deepmd.data.array.system.dp_random.choice", side_effect=[0, 1, 0]):
        for nframes, natoms in [(2, 8), (3, 4), (2, 8)]:
            inputs, labels = eager.get_data()
            assert inputs["atype"].shape == (nframes, natoms)
            assert inputs["fparam"].shape == (nframes, 2)
            assert inputs["aparam"].shape == (nframes, 3 * natoms)
            assert_compiled_training_matches_eager(
                compiled, eager, inputs, labels, outputs=("energy", "force")
            )
            assert len(compiled.tasks["Default"].executor._graphs) == 1
            eager._optimizer_step()
            compiled._optimizer_step()


@REQUIRES_SUPPORTED_COMPILE
def test_compile_warns_dpa1_with_attention(
    water: dict, caplog: pytest.LogCaptureFixture
) -> None:
    water["model"]["descriptor"] = {**_DESCRIPTOR_DPA1_NO_ATTN, "attn_layer": 2}
    water["training"]["enable_compile"] = True
    config, _, _ = resolve_training(water)
    trainer = get_trainer(config)
    assert "attention layer" in caplog.text
    assert trainer.tasks["Default"].executor is not None
