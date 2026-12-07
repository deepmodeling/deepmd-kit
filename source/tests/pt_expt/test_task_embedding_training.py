# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train single-task learned conditioning, expand tasks, and resume checkpoints."""

import copy
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.utils.env import (
    DEVICE,
)
from deepmd.pt_expt.utils.finetune import (
    get_finetune_rules,
)
from deepmd.pt_expt.utils.multi_task import (
    preprocess_shared_params,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)
from .test_finetune import (
    _make_config,
    model_se_e2_a,
)


def _single_config():
    data = Path(__file__).resolve().parents[3] / "examples/water/data"
    if not data.is_dir():
        pytest.skip("Water training fixture is unavailable")
    model = copy.deepcopy(model_se_e2_a)
    model["fitting_net"] = {
        "type": "dpa4_ener",
        "neuron": [8],
        "precision": "float64",
        "task_embedding": {"type": "embedding", "dim": 3},
        "seed": 43,
    }
    config = _make_config(str(data), model, numb_steps=2)
    config["training"]["enable_compile"] = False
    config["training"]["seed"] = 43
    config["optimizer"] = {"type": "Adam"}
    return config


def _multi_config(parents, *, descriptor=None):
    config = _single_config()
    model = config["model"]
    if descriptor is not None:
        model["descriptor"] = copy.deepcopy(descriptor)
    config["model"] = {
        "shared_dict": {
            "descriptor": model["descriptor"],
            "fitting": model["fitting_net"],
        },
        "model_dict": {
            key: {
                "type_map": model["type_map"],
                "descriptor": "descriptor",
                "fitting_net": "fitting",
                "finetune_head": parent,
            }
            for key, parent in parents.items()
        },
    }
    tr = config["training"]
    config["loss_dict"] = {key: config["loss"].copy() for key in parents}
    config.pop("loss")
    tr["data_dict"] = {
        key: {
            "training_data": copy.deepcopy(tr["training_data"]),
            "validation_data": copy.deepcopy(tr["validation_data"]),
        }
        for key in parents
    }
    tr.pop("training_data")
    tr.pop("validation_data")
    tr["task_sampling"] = "independent"
    config["model"], links = preprocess_shared_params(config["model"])
    return normalize(config, multi_task=True, backend="pt_expt"), links


def _inputs():
    coord = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [3.0, 3.0, 3.0],
                [3.0, 3.0, 4.0],
                [3.0, 4.0, 3.0],
            ]
        ],
        dtype=torch.float64,
        device=DEVICE,
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1, 1, 0, 1, 1]], device=DEVICE)
    box = (torch.eye(3, dtype=torch.float64, device=DEVICE) * 9).reshape(1, 9)
    return coord, atype, box


def _mixed_descriptor():
    return {
        "type": "dpa1",
        "sel": 12,
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 2,
        "attn": 8,
        "attn_layer": 0,
        "precision": "float64",
        "seed": 1,
    }


def _prediction(model):
    model.eval()
    coord, atype, box = _inputs()
    return {
        k: v.detach().clone()
        for k, v in model(coord, atype, box=box).items()
        if k in ("energy", "force", "virial")
    }


def test_checkpoint_inference_selects_each_saved_vector(tmp_path, monkeypatch):
    from deepmd.infer import (
        DeepPot,
    )

    monkeypatch.chdir(tmp_path)
    config, links = _multi_config({"A": "Default", "B": "Default"})
    trainer = get_trainer(config, shared_links=links)
    assert not torch.equal(
        trainer.models["A"].get_fitting_net().case_embd,
        trainer.models["B"].get_fitting_net().case_embd,
    )
    trainer.save_checkpoint(0)
    coord, atype, box = _inputs()
    predictions = {}
    for key, model in trainer.models.items():
        evaluator = DeepPot(str(tmp_path / "model.ckpt-0.pt"), head=key)
        energy, force, virial = evaluator.eval(
            coord.detach().cpu().numpy().reshape(1, -1),
            box.cpu().numpy(),
            atype[0].cpu().numpy(),
        )
        expected = _prediction(model)
        predictions[key] = energy
        for name, value in zip(
            ("energy", "force", "virial"), (energy, force, virial), strict=True
        ):
            torch.testing.assert_close(
                torch.as_tensor(value, device=DEVICE),
                expected[name].reshape(value.shape),
                rtol=1e-10,
                atol=1e-10,
            )
    assert not (predictions["A"] == predictions["B"]).all()


def test_single_to_two_to_four_tasks_and_restart(tmp_path, monkeypatch):
    from deepmd.pt_expt.train import (
        training,
    )

    # Test weight/conditioning migration independently of the explicit change
    # of the energy reference that ordinary fine-tuning performs separately.
    monkeypatch.setattr(
        training, "model_change_out_bias", lambda model, *a, **kw: model
    )
    single = tmp_path / "single"
    single.mkdir()
    monkeypatch.chdir(single)
    config = normalize(_single_config(), backend="pt_expt")
    trainer = get_trainer(config)
    vector = trainer.model.get_fitting_net().case_embd
    assert vector.requires_grad, "Single-task pretraining must train its task vector"
    before = vector.detach().clone()
    trainer.run()
    assert not torch.equal(vector, before)
    source_path = str(single / "model.ckpt-2.pt")
    expected = _prediction(trainer.model)

    two = tmp_path / "two"
    two.mkdir()
    monkeypatch.chdir(two)
    config2, links2 = _multi_config({"B": "Default", "A": "Default"})
    config2["model"], rules = get_finetune_rules(source_path, config2["model"])
    two_trainer = get_trainer(
        config2, finetune_model=source_path, finetune_links=rules, shared_links=links2
    )
    assert training._get_model_structure_key(
        two_trainer.models["A"]
    ) == training._get_model_structure_key(two_trainer.models["B"])
    for model in two_trainer.models.values():
        lifted = training._detect_task_buffers(model, list(two_trainer.models.values()))
        assert lifted["case_embd"] is model.get_fitting_net().case_embd
    for model in two_trainer.models.values():
        for key, actual in _prediction(model).items():
            torch.testing.assert_close(actual, expected[key], rtol=1e-10, atol=1e-10)
    two_trainer.run()
    source_two = str(two / "model.ckpt-2.pt")
    expected2 = {k: _prediction(m) for k, m in two_trainer.models.items()}

    four = tmp_path / "four"
    four.mkdir()
    monkeypatch.chdir(four)
    mapping = {"C": "B", "A": "A", "AA": "A", "B": "B"}
    config4, links4 = _multi_config(mapping)
    config4["model"], rules4 = get_finetune_rules(source_two, config4["model"])
    four_trainer = get_trainer(
        config4, finetune_model=source_two, finetune_links=rules4, shared_links=links4
    )
    vectors = [m.get_fitting_net().case_embd for m in four_trainer.models.values()]
    assert len({v.data_ptr() for v in vectors}) == 4
    shapes = [
        tuple(next(m.get_fitting_net().nets.parameters()).shape)
        for m in four_trainer.models.values()
    ]
    assert len(set(shapes)) == 1
    for key, model in four_trainer.models.items():
        for field, actual in _prediction(model).items():
            torch.testing.assert_close(
                actual, expected2[mapping[key]][field], rtol=1e-10, atol=1e-10
            )
    four_trainer.run()
    saved = {
        k: m.get_fitting_net().case_embd.detach().clone()
        for k, m in four_trainer.models.items()
    }
    config4["training"]["numb_steps"] = 4
    restarted = get_trainer(
        config4, restart_model=str(four / "model.ckpt-2.pt"), shared_links=links4
    )
    assert restarted.start_step == 2
    for key, model in restarted.models.items():
        torch.testing.assert_close(model.get_fitting_net().case_embd, saved[key])
    restarted.run()
    assert (four / "model.ckpt-4.pt").exists()
    assert any(
        not torch.equal(model.get_fitting_net().case_embd, saved[key])
        for key, model in restarted.models.items()
    )


@pytest.mark.parametrize("use_source_config", [False, True])
def test_finetune_refuses_legacy_conversion(use_source_config):
    from deepmd.utils.finetune import (
        get_finetune_rules_from_model_params,
    )

    new = _single_config()["model"]
    legacy = copy.deepcopy(new)
    legacy["fitting_net"].pop("task_embedding")
    legacy["fitting_net"]["dim_case_embd"] = 2
    target = {"model_dict": {"new": {**copy.deepcopy(new), "finetune_head": "Default"}}}
    with pytest.raises(
        ValueError, match="legacy one-hot checkpoints are not converted"
    ):
        get_finetune_rules_from_model_params(
            legacy, target, change_model_params=use_source_config
        )


def test_pt_entry_rejects_learned_task_vectors_before_reading_data():
    from deepmd.pt.entrypoints.main import get_trainer as get_pt_trainer

    with pytest.raises(ValueError, match="only by the pt_expt backend"):
        get_pt_trainer(
            {
                "model": {
                    "fitting_net": {"task_embedding": {"type": "embedding", "dim": 3}}
                }
            }
        )


def test_typed_one_hot_initializes_each_task_before_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config, links = _multi_config({"A": "Default", "B": "Default"})
    for branch in config["model"]["model_dict"].values():
        branch["fitting_net"]["task_embedding"] = {"type": "one-hot", "dim": 2}
    trainer = get_trainer(config, shared_links=links)
    for index, key in enumerate(("A", "B")):
        fitting = trainer.models[key].get_fitting_net()
        assert not isinstance(fitting.case_embd, torch.nn.Parameter)
        torch.testing.assert_close(
            fitting.case_embd,
            torch.eye(2, dtype=fitting.case_embd.dtype, device=DEVICE)[index],
        )
    trainer.run()
    assert (tmp_path / "model.ckpt-2.pt").exists()


@pytest.mark.parametrize("learned", [False, True])
def test_uncompiled_composition_with_two_learned_children(
    tmp_path, monkeypatch, learned
):
    from deepmd.pt_expt.train import (
        training,
    )

    monkeypatch.chdir(tmp_path)
    config = _single_config()
    child = config["model"]
    child["descriptor"] = _mixed_descriptor()
    if not learned:
        child["fitting_net"].pop("task_embedding")
    other = copy.deepcopy(child)
    other["fitting_net"]["seed"] = 47
    config["model"] = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "models": [child, other],
        "weights": "mean",
    }
    trainer = get_trainer(normalize(config, backend="pt_expt"))
    assert training._task_embedding_fitting(trainer.model) is None
    vectors = training._task_embedding_fittings(trainer.model)
    assert len(vectors) == (2 if learned else 0)
    before = [f.case_embd.detach().clone() for f in vectors]
    trainer.run()
    for fitting, initial in zip(vectors, before, strict=True):
        assert fitting.case_embd.requires_grad
        assert not torch.equal(fitting.case_embd, initial)
    assert (tmp_path / "model.ckpt-2.pt").exists()


@pytest.mark.parametrize("load_kind", ["init_model", "restart_model"])
@pytest.mark.parametrize("source_learned", [False, True])
@pytest.mark.parametrize("change_mode", [False, True])
def test_checkpoint_loading_keeps_conditioning_mode(
    tmp_path, monkeypatch, load_kind, source_learned, change_mode
):
    from deepmd.pt_expt.model import (
        get_model,
    )

    def make_config(learned):
        config, links = _multi_config({"A": "Default", "B": "Default"})
        for branch in config["model"]["model_dict"].values():
            fitting = branch["fitting_net"]
            fitting["task_embedding"] = (
                {"type": "embedding", "dim": 2} if learned else None
            )
            fitting["dim_case_embd"] = 0 if learned else 2
        return config, links

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    monkeypatch.chdir(source_dir)
    source_config, source_links = make_config(source_learned)
    source = get_trainer(source_config, shared_links=source_links)
    source.save_checkpoint(0)

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    monkeypatch.chdir(target_dir)
    target_config, target_links = make_config(source_learned != change_mode)
    target = get_model(target_config["model"]["model_dict"]["A"]).to(DEVICE)
    # The old fitting tensors still match; only learned conditioning adds MLP
    # weights. Reject the mode mismatch explicitly, before loading tensors.
    source_shapes = {
        k: (v.shape, v.dtype)
        for k, v in source.models["A"].state_dict().items()
        if isinstance(v, torch.Tensor) and ".task_layer" not in k
    }
    assert source_shapes == {
        k: (v.shape, v.dtype)
        for k, v in target.state_dict().items()
        if isinstance(v, torch.Tensor) and ".task_layer" not in k
    }
    kwargs = {load_kind: str(source_dir / "model.ckpt-0.pt")}
    if change_mode:
        with pytest.raises(ValueError, match="task_embedding mode mismatch"):
            get_trainer(target_config, shared_links=target_links, **kwargs)
    else:
        loaded = get_trainer(target_config, shared_links=target_links, **kwargs)
        for key, model in loaded.models.items():
            torch.testing.assert_close(
                model.get_fitting_net().case_embd,
                source.models[key].get_fitting_net().case_embd,
            )


def test_nested_pt_entry_and_jax_normalization_reject_vectors():
    from deepmd.pt.entrypoints.main import get_trainer as get_pt_trainer

    config = _single_config()
    config["model"] = {
        "type": "linear_ener",
        "type_map": config["model"]["type_map"],
        "models": [config["model"]],
        "weights": "sum",
    }
    with pytest.raises(ValueError, match="only by the pt_expt backend"):
        get_pt_trainer(config)
    with pytest.raises(ValueError, match="only by the pt_expt backend"):
        normalize(config, backend="jax")


@REQUIRES_SUPPORTED_COMPILE
@pytest.mark.parametrize("graph_lower", [False, True], ids=["dense", "graph"])
def test_production_tracers_share_graph_and_force_gradients(
    tmp_path, monkeypatch, graph_lower
):
    from unittest.mock import (
        Mock,
    )

    from deepmd.pt_expt.train import (
        training,
    )

    monkeypatch.chdir(tmp_path)
    # Exercise make_fx, production parameter lifting, graph reuse, and the
    # detach-removal tail. Only the final compiler handoff is replaced so this
    # regression needs neither C++ code generation nor CUDA compilation.
    monkeypatch.setattr(
        torch,
        "compile",
        lambda module=None, **kwargs: module if module is not None else lambda fn: fn,
    )
    spies = {}
    for name in ("_trace_and_compile", "_trace_and_compile_graph"):
        spies[name] = Mock(wraps=getattr(training, name))
        monkeypatch.setattr(training, name, spies[name])

    config, links = _multi_config(
        {"A": "Default", "B": "Default"},
        descriptor=_mixed_descriptor() if graph_lower else None,
    )
    config["training"]["enable_compile"] = True
    trainer = get_trainer(config, shared_links=links)
    lowered = trainer._unwrapped.model
    assert lowered["A"]._structure_key == lowered["B"]._structure_key

    def compare_head(key):
        model = trainer.models[key]
        model.train()
        lowered[key].train()
        vector = model.get_fitting_net().case_embd
        coord, atype, box = _inputs()
        expected = model(coord, atype, box=box)
        expected_gradient = torch.autograd.grad(
            expected["force"].square().sum(), vector
        )[0]
        actual = lowered[key](coord, atype, box=box)
        actual_gradient = torch.autograd.grad(actual["force"].square().sum(), vector)[0]
        assert model.get_fitting_net().case_embd is vector
        assert expected_gradient.abs().max() > 0
        torch.testing.assert_close(
            actual_gradient, expected_gradient, rtol=1e-9, atol=1e-10
        )
        for name in ("energy", "force", "virial"):
            torch.testing.assert_close(
                actual[name], expected[name], rtol=1e-9, atol=1e-10
            )
        return actual["energy"].detach().clone()

    a = compare_head("A")
    b = compare_head("B")
    assert not torch.allclose(a, b, rtol=1e-9, atol=1e-10)
    assert (
        lowered["A"]._compiled_lower_by_mode[True]
        is lowered["B"]._compiled_lower_by_mode[True]
    )
    with torch.no_grad():
        trainer.models["B"].get_fitting_net().case_embd.add_(0.2)
    changed = compare_head("B")
    assert not torch.allclose(b, changed, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(compare_head("A"), a, rtol=1e-9, atol=1e-10)
    expected_tracer = (
        "_trace_and_compile_graph" if graph_lower else "_trace_and_compile"
    )
    assert spies[expected_tracer].call_count == 1
    assert sum(spy.call_count for spy in spies.values()) == 1
