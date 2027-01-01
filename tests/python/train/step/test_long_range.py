# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.prepare.bias import (
    change_model_out_bias,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.long_range import (
    NEUTRAL,
    _batch,
    _config,
    _model,
)
from tests.cases.training.config import (
    _MODEL_DPA4,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)
from tests.support.numerics.derivatives import (
    _interaction_gradients,
)


def test_self_label_bias_adjustment_is_invariant() -> None:
    """Labelling a sample with the model's own energies leaves its bias unchanged."""
    model = _model("les")
    with torch.no_grad():
        model.atomic_model.long_range.charge_net.bias_atom_e[:, 0] = torch.tensor(
            [0.8, -0.6]
        )
    coord, atype = _batch()
    coord, atype = coord[:1], atype[:1]
    energy = forward_graph(model, coord, atype)["energy"].detach().cpu().numpy()
    natoms = np.array([[6, 6, 3, 3]], dtype=np.int32)
    sample = [
        {
            "coord": coord.cpu().numpy(),
            "atype": atype.cpu().numpy(),
            "box": None,
            "natoms": natoms,
            "energy": energy.reshape(1, 1),
            "find_energy": np.float32(1.0),
        }
    ]
    bias_before = model.atomic_model.out_bias.detach().clone()
    change_model_out_bias(model, lambda: sample, "change-by-statistic")
    torch.testing.assert_close(
        model.atomic_model.out_bias, bias_before, atol=1e-10, rtol=0
    )
    after = forward_graph(model, coord, atype)["energy"].detach().cpu().numpy()
    np.testing.assert_allclose(after, energy, atol=1e-10)


@pytest.mark.parametrize("kernel", ["les", "sog"])
def test_parameter_gradients_and_freezing(kernel: str) -> None:
    """Each loss reaches all active parameters of the charge model and kernel."""
    coord, atype = _batch()
    for constraint in (None, NEUTRAL):
        model = _model(kernel, constraint=constraint).train()
        _interaction_gradients(model, forward_graph(model, coord, atype))

    for frozen, active in (("kernel", "charge_net"), ("charge_net", "kernel")):
        config = _config(kernel)
        config["long_range"][frozen]["trainable"] = False
        model = build(config).to(default_device()).train()
        forward_graph(model, coord, atype)["energy"].sum().backward()
        interaction = model.atomic_model.long_range
        assert not any(
            p.requires_grad for p in getattr(interaction, frozen).parameters()
        )
        assert any(
            p.grad is not None and p.grad.abs().max() > 0
            for p in getattr(interaction, active).parameters()
        )


def _reference_les_hvp(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    probes: torch.Tensor,
) -> torch.Tensor:
    """Project the Cartesian Hessian of a single neutral frame."""
    from deepmd.execution.search.method import (
        build_neighbor_graph_for_method,
    )

    def energy(positions: torch.Tensor) -> torch.Tensor:
        # Differentiate the neutral LES pair sum in Cartesian coordinates,
        # independently of the long-range topology and edge-force assembly.
        graph = build_neighbor_graph_for_method(
            "dense", positions, atype, None, model.get_rcut(), None
        )
        types = atype.flatten()
        features = model.get_descriptor().call_graph(graph, types).invariant
        local = model.get_fitting_net().call_graph(features, types)["energy"].sum()
        module = model.atomic_model.long_range
        q = module.charge_net.call_graph(features, types)["latent_charge"].flatten()
        q = q - q.mean()
        i, j = torch.triu_indices(q.numel(), q.numel(), offset=1)
        r = torch.linalg.vector_norm(positions[0, i] - positions[0, j], dim=-1)
        kernel = torch.erf(module.kernel.log_alpha.exp() * r) / r
        return local + COULOMB_CONSTANT * (q[i] * q[j] * kernel).sum()

    hessian = torch.autograd.functional.hessian(energy, coord, create_graph=True)
    size = coord.numel()
    projected = hessian.reshape(size, size) @ probes.reshape(size, -1)
    return projected.reshape_as(probes)


def test_shared_les_curvature() -> None:
    """Switching objectives preserves the complete potential and its pullbacks."""
    from deepmd.dpmodel.assembly.sharing import (
        preprocess_shared_params,
    )
    from deepmd.train.loss.potential.energy import (
        EnergyLoss,
    )
    from deepmd.train.loss.properties.frame import (
        PropertyLoss,
    )
    from deepmd.train.session.objective import (
        TrainingObjective,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )

    config = _config("les")
    fitting = config["fitting_net"]
    params, links = preprocess_shared_params(
        {
            "type_map": config["type_map"],
            "shared_dict": {
                "body": config["descriptor"],
                "local": fitting,
                "interaction": config["long_range"],
            },
            "descriptor": "body",
            "fitting_net": "local",
            "model_dict": {
                "short": {},
                "full": {"long_range": "interaction"},
                "exact": {"long_range": "interaction"},
                "fd": {"long_range": "interaction"},
                "prop": {"fitting_net": {**fitting, "type": "property", "task_dim": 1}},
            },
        }
    )
    models = {k: build(v).cpu() for k, v in params["model_dict"].items()}
    ef = EnergyLoss(starter_learning_rate=1.0, start_pref_e=1.0, start_pref_f=1.0)
    curvature = {
        "starter_learning_rate": 1.0,
        "start_pref_e": 0.0,
        "limit_pref_e": 0.0,
        "start_pref_f": 0.0,
        "limit_pref_f": 0.0,
        "start_pref_h": 1.0,
        "limit_pref_h": 1.0,
    }
    fd = {"method": "finite_difference", "num_probes": 2, "displacement": 1e-5}
    objectives = {
        "short": ef,
        "full": ef,
        "prop": PropertyLoss(1, "property", loss_func="mse"),
        "exact": EnergyLoss(**curvature, hvp={"num_probes": 2}),
        "fd": EnergyLoss(**curvature, hvp=fd),
    }
    tasks = {
        key: TrainingTask(key, model, objectives[key]) for key, model in models.items()
    }
    wrapper = TrainingObjective(tasks).train()
    wrapper.share_params(links, dict.fromkeys(models, 1.0 / len(models)))
    body = set(models["short"].get_descriptor().parameters())
    local = set(models["short"].get_fitting_net().parameters())
    assert body and body == set(models["prop"].get_descriptor().parameters())
    assert body == set(models["full"].get_descriptor().parameters())
    assert local and local == set(models["full"].get_fitting_net().parameters())
    assert local.isdisjoint(models["prop"].get_fitting_net().parameters())
    for key in ("exact", "fd"):
        for name, param in models["full"].named_parameters():
            assert models[key].get_parameter(name) is param, name

    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.82, 0.06, -0.11], [0.2, 1.0, 0.35]]], dtype=torch.float64
    )
    atype = torch.tensor([[0, 1, 1]])
    probes = torch.randint(2, (1, 3, 3, 2), generator=torch.Generator().manual_seed(17))
    probes = probes.double() * 2 - 1
    ef_labels = {
        "energy": coord.new_zeros(1, 1),
        "force": torch.zeros_like(coord),
        "find_energy": 1.0,
        "find_force": 1.0,
    }
    hvp_labels = {"hvp_probe": probes, "hvp": 0.25 * probes}
    labels = {
        "short": ef_labels,
        "full": ef_labels,
        "prop": {"property": coord.new_ones(1, 1)},
        "exact": hvp_labels,
        "fd": hvp_labels,
    }
    # The same single-task Cartesian derivative judges both projection methods.
    single = {
        key: copy.deepcopy(models[key]) for key in ("short", "full", "prop", "exact")
    }
    expected = {}
    for key, model in single.items():
        if key == "exact":
            prediction = {"hvp": _reference_les_hvp(model, coord, atype, probes)}
        else:
            prediction = forward_graph(model, coord, atype)
        expected[key], _ = objectives[key](1.0, atype.shape[1], prediction, labels[key])
        expected[key].backward()
    assert single["exact"].atomic_model.long_range.kernel.log_alpha.grad.abs() > 0

    for key in ("short", "full", "exact", "prop", "fd", "full", "short"):
        wrapper.zero_grad(set_to_none=True)
        loss, _, _, supervised = wrapper(
            coord, atype, label=labels[key], cur_lr=1.0, task_key=key
        )
        assert supervised.keys() == objectives[key].required_outputs
        loss.backward()
        ref = "exact" if key == "fd" else key
        tol = 1e-6 if key == "fd" else 1e-10
        torch.testing.assert_close(loss, expected[ref], rtol=tol, atol=0.0)
        active = models[key]
        for param in set(wrapper.parameters()) - set(active.parameters()):
            assert param.grad is None
        for name, param in active.named_parameters():
            target = single[ref].get_parameter(name).grad
            if target is None:
                assert param.grad is None, name
            else:
                assert param.grad is not None, name
                assert (param.grad - target).norm() <= tol * target.norm() + 1e-10, name


def _shared_potential_config() -> dict:
    config = _make_multitask_config(
        {"type": "dpa4c", "channels": 8, "precision": "float64", "seed": 17},
        numb_steps=2,
        share_fitting=True,
    )
    shared = config["model"]["shared_dict"]
    shared["my_fitting"].pop("dim_case_embd")
    shared["interaction"] = {
        "type": "latent_charge",
        "charge_net": {"neuron": [8, 8], "seed": 23},
        "charge_constraint": {"source": "neutral"},
    }
    config["model"]["long_range"] = "interaction"
    return config


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(
    ("component", "channels"), [("charge_net", 1), ("charge_net", 2), ("kernel", 1)]
)
def test_shared_interaction_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str, channels: int
) -> None:
    """Only the referenced network shares parameters and input moments on restart."""
    from tests.cases.training.restart import (
        _write_lmdb,
    )
    from tests.support.training.restart import (
        _assert_records_equal,
        _record_training,
        _snapshot_update,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    config = _shared_potential_config()
    model = config["model"]
    shared = model["shared_dict"]
    interaction = shared.pop(model.pop("long_range"))
    if channels > 1:
        interaction["channels"] = channels
    fitting = shared.pop("my_fitting")
    shared["common"] = (
        interaction["charge_net"] if component == "charge_net" else {"type": "les"}
    )
    training = config["training"]
    training.update(seed=11, save_freq=1, model_prob={"model_1": 0.25, "model_2": 0.75})
    for i, (key, branch) in enumerate(model["model_dict"].items()):
        branch["fitting_net"] = {
            **fitting,
            "dim_case_embd": 2,
            "numb_fparam": 1,
            "default_fparam": [[2.0], [6.0]][i],
        }
        branch["long_range"] = {
            **interaction,
            "kernel": {"type": ("les", "sog")[i]},
            component: "common",
        }
        path = tmp_path / f"{key}.lmdb"
        _write_lmdb(path, mixed=True, periodic=False, seed=10 + i)
        task = training["data_dict"][key]
        task.pop("validation_data")
        task["training_data"] = {"systems": str(path), "batch_size": "mix:7"}

    resolved, bindings = resolve_training(config)
    trainer = Trainer(resolved, bindings)
    records = _record_training(trainer, snapshot=_snapshot_update)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    restart = TrainingSource.load(restart_model="model.ckpt-1.pt")
    assert restart.shared_links == bindings.shared_links
    resolved["training"]["save_dir"] = "replay"
    resumed = Trainer(*resolve_training(resolved, restart))
    a, b = (task.model.atomic_model for task in resumed.tasks.values())
    assert set(a.fitting_net.parameters()).isdisjoint(b.fitting_net.parameters())
    assert (
        a.fitting_net.case_embd.tolist() == b.fitting_net.case_embd.tolist() == [1, 0]
    )
    left, right = a.long_range, b.long_range
    common = set(getattr(left, component).parameters())
    assert common and common == set(left.parameters()).intersection(right.parameters())
    x, y = left.charge_net, right.charge_net
    # Neutrality removes the shared offset only when every channel is
    # constrained. A second channel still reads the same bias parameter.
    for parameter in common:
        if channels == 1 and parameter is x.nets[0].output_layer.b:
            assert parameter not in resumed.optimizer.state
        else:
            assert resumed.optimizer.state[parameter]["step"] == 1
    assert x.default_fparam_tensor.item() == 2 and y.default_fparam_tensor.item() == 6
    if component == "charge_net":
        assert type(left.kernel) is not type(right.kernel)
        assert x.fparam_avg is y.fparam_avg and x.fparam_avg.item() == 5
        assert x.case_embd.tolist() == [1, 0] and y.case_embd.tolist() == [0, 1]
    else:
        assert x.fparam_avg.item() == 2 and y.fparam_avg.item() == 6
        assert x.case_embd.tolist() == y.case_embd.tolist() == [1, 0]
    _assert_records_equal(
        records[1:], _record_training(resumed, snapshot=_snapshot_update)
    )
    resumed.wrapper.float()
    assert (x.fparam_avg is y.fparam_avg) == (component == "charge_net")


@pytest.mark.usefixtures("deterministic_reductions")
def test_shared_periodic_potential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match a joint force loss to isolated tasks with distinct grids and exclusions."""
    monkeypatch.chdir(tmp_path)
    config = _shared_potential_config()
    config["model"]["shared_dict"]["interaction"].update(
        periodic=True, k_grid_mode="fixed"
    )
    script = deepcopy(config)
    config, _ = resolve_training(config)
    branches = config["model"]["model_dict"]
    single = {k: build(branch).to(default_device()) for k, branch in branches.items()}
    coord = torch.tensor(
        [[[0.1, 0.1, 0.1], [1.2, 0.2, 0.3], [0.3, 1.1, 0.2]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.tensor([[0, 1, 1]], device=default_device())
    cells = {
        key: torch.eye(3, device=default_device(), dtype=coord.dtype).reshape(1, 9)
        * length
        for key, length in (("model_1", 6.5), ("model_2", 9.5))
    }
    for key, model in single.items():
        model.atomic_model.long_range.compute_input_stats([{"box": cells[key]}])
    bounds = [m.atomic_model.long_range.k_grid_bounds for m in single.values()]
    assert not torch.equal(*bounds)
    second = single["model_2"].get_descriptor()
    second.set_stat_mean_and_stddev(second.mean + 0.1, second.stddev * 1.5)
    torch.save(TaskModels(single, config["model"]).state_dict(), "weights.pt")

    # Only the target descriptor excludes O-H. The reciprocal sum is global.
    source = TrainingSource.load(init_model="weights.pt")
    target, bindings = resolve_training(script, source)
    target["model"]["model_dict"]["model_2"]["descriptor"]["exclude_types"] = [[0, 1]]
    trainer = Trainer(target, bindings)
    second.reinit_exclude([(0, 1)])
    losses = []
    for key, weight in (("model_1", 0.4), ("model_2", 0.6)):
        model = trainer.tasks[key].model
        expected = forward_graph(single[key], coord, atype, box=cells[key])
        actual = forward_graph(model, coord, atype, box=cells[key])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            model.atomic_model.long_range.k_grid_bounds,
            single[key].atomic_model.long_range.k_grid_bounds,
        )
        (weight * expected["force"].square().mean()).backward()
        charge = single[key].atomic_model.long_range.charge_net
        assert any(p.grad is not None and p.grad.any() for p in charge.parameters())
        losses.append(weight * actual["force"].square().mean())
    sum(losses).backward()
    first = trainer.tasks["model_1"].model
    other = trainer.tasks["model_2"].model
    slots = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    assert set(slots) == set(first.parameters())
    assert len(slots) == len(set(slots))
    for name, parameter in first.named_parameters():
        assert parameter is other.get_parameter(name)
        a, b = (m.get_parameter(name).grad for m in single.values())
        if a is None:
            assert b is None and parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, a + b, atol=1e-10, rtol=1e-10)
    trainer.optimizer.step()
    alpha = first.atomic_model.long_range.kernel.log_alpha
    assert trainer.optimizer.state[alpha]["step"] == 1
    trainer.close()


@pytest.mark.usefixtures("deterministic_reductions")
def test_shared_potential_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume a curvature update on the potential trained by the energy task."""
    from tests.cases.training.restart import (
        _write_lmdb,
    )
    from tests.support.training.restart import (
        _assert_records_equal,
        _record_training,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DP_LMDB_NUM_WORKERS", "0")
    path = tmp_path / "data.lmdb"
    _write_lmdb(path, mixed=True, periodic=False)
    config = _shared_potential_config()
    config["loss_dict"]["model_2"].update(
        start_pref_e=0.0,
        limit_pref_e=0.0,
        start_pref_f=0.0,
        limit_pref_f=0.0,
        start_pref_h=1.0,
        limit_pref_h=1.0,
        hvp={"num_probes": 2},
    )
    training = config["training"]
    training.update(seed=19, save_freq=1)
    for task in training["data_dict"].values():
        task.pop("validation_data")
        task["training_data"] = {"systems": str(path), "batch_size": "mix:7"}

    trainer = Trainer(*resolve_training(deepcopy(config)))
    records = _record_training(trainer)
    assert [key for key, *_ in records] == ["model_1", "model_2"]
    restart = TrainingSource.load(restart_model="model.ckpt-1.pt")
    training["save_dir"] = "replay"
    resumed = Trainer(*resolve_training(config, restart))
    _assert_records_equal(records[1:], _record_training(resumed))
    for run in (trainer, resumed):
        energy, curvature = (task.model for task in run.tasks.values())
        assert set(energy.parameters()) == set(curvature.parameters())
        gradient = energy.atomic_model.long_range.kernel.log_alpha.grad
        assert gradient is not None and gradient.abs() > 0
    torch.testing.assert_close(
        trainer.tasks["model_1"].model.state_dict(),
        resumed.tasks["model_1"].model.state_dict(),
    )
    torch.testing.assert_close(
        trainer.optimizer.state_dict()["state"], resumed.optimizer.state_dict()["state"]
    )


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
