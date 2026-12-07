# SPDX-License-Identifier: LGPL-3.0-or-later
"""Train single-task learned conditioning, expand tasks, and resume checkpoints."""

import copy
from pathlib import (
    Path,
)

import numpy as np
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
    model_dpa1,
    model_se_e2_a,
)
from .test_multitask import (
    _make_multitask_config,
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
    single = _single_config()
    config = _make_multitask_config(
        descriptor or single["model"]["descriptor"],
        data_dir=single["training"]["training_data"]["systems"][0],
        numb_steps=2,
        share_fitting=True,
    )
    config["model"]["shared_dict"]["my_fitting"] = single["model"]["fitting_net"]
    template = config["model"]["model_dict"]["model_1"]
    config["model"]["model_dict"] = {
        key: {**copy.deepcopy(template), "finetune_head": parent}
        for key, parent in parents.items()
    }
    config["loss_dict"] = {key: copy.deepcopy(single["loss"]) for key in parents}
    training = config["training"]
    data = training["data_dict"]["model_1"]
    data.pop("stat_file")
    training["data_dict"] = {key: copy.deepcopy(data) for key in parents}
    training.pop("model_prob")
    training.update(seed=43, task_sampling="independent")
    config["optimizer"] = {"type": "Adam"}
    config["model"], links = preprocess_shared_params(config["model"])
    return normalize(config, multi_task=True, backend="pt_expt"), links


def _inputs():
    data = Path(__file__).resolve().parents[3] / "examples/water/data/data_0"
    coord = (
        torch.tensor(
            np.load(data / "set.000/coord.npy")[:1], dtype=torch.float64, device=DEVICE
        )
        .reshape(1, -1, 3)
        .requires_grad_()
    )
    atype = torch.tensor(
        np.loadtxt(data / "type.raw", dtype=int), device=DEVICE
    ).reshape(1, -1)
    box = torch.tensor(
        np.load(data / "set.000/box.npy")[:1], dtype=torch.float64, device=DEVICE
    )
    return coord, atype, box


def _mixed_descriptor():
    descriptor = copy.deepcopy(model_dpa1["descriptor"])
    descriptor.update(
        sel=12, neuron=[4, 8], axis_neuron=2, attn=8, attn_layer=0, precision="float64"
    )
    return descriptor


def _prediction(model):
    model.eval()
    coord, atype, box = _inputs()
    return {
        k: v.detach().clone()
        for k, v in model(coord, atype, box=box).items()
        if k in ("energy", "force", "virial")
    }


def test_task_expansion_inference_and_restart(tmp_path, monkeypatch):
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.train import (
        training,
    )

    # Bias recalibration is independent of inheriting the pretrained weights.
    monkeypatch.setattr(
        training, "model_change_out_bias", lambda model, *a, **kw: model
    )
    monkeypatch.chdir(tmp_path)
    trainer = get_trainer(normalize(_single_config(), backend="pt_expt"))
    vector = trainer.model.get_fitting_net().case_embd
    initial = vector.detach().clone()
    trainer.run()
    assert vector.requires_grad and not torch.equal(vector, initial)
    checkpoint = str(tmp_path / "model.ckpt-2.pt")
    predictions = {"Default": _prediction(trainer.model)}
    for parents in (
        {"B": "Default", "A": "Default"},
        {"C": "B", "A": "A", "AA": "A", "B": "B"},
    ):
        directory = tmp_path / str(len(parents))
        directory.mkdir()
        monkeypatch.chdir(directory)
        config, links = _multi_config(parents)
        config["model"], rules = get_finetune_rules(checkpoint, config["model"])
        trainer = get_trainer(
            config, finetune_model=checkpoint, finetune_links=rules, shared_links=links
        )
        fittings = [model.get_fitting_net() for model in trainer.models.values()]
        assert len({f.case_embd.data_ptr() for f in fittings}) == len(parents)
        assert all(
            f.task_layer1 is fittings[0].task_layer1
            and f.task_layer2 is fittings[0].task_layer2
            for f in fittings
        )
        assert len({tuple(next(f.nets.parameters()).shape) for f in fittings}) == 1
        for key, model in trainer.models.items():
            torch.testing.assert_close(
                _prediction(model), predictions[parents[key]], rtol=1e-10, atol=1e-10
            )
        trainer.run()
        checkpoint = str(directory / "model.ckpt-2.pt")
        predictions = {key: _prediction(model) for key, model in trainer.models.items()}

    coord, atype, box = _inputs()
    for key in parents:
        values = DeepPot(checkpoint, head=key).eval(
            coord.detach().cpu().numpy().reshape(1, -1),
            box.cpu().numpy(),
            atype[0].cpu().numpy(),
        )
        for name, value in zip(("energy", "force", "virial"), values, strict=True):
            torch.testing.assert_close(
                torch.as_tensor(value, device=DEVICE),
                predictions[key][name].reshape(value.shape),
                rtol=1e-10,
                atol=1e-10,
            )
    saved = {
        key: model.get_fitting_net().case_embd.detach().clone()
        for key, model in trainer.models.items()
    }
    config["training"]["numb_steps"] = 4
    restarted = get_trainer(config, restart_model=checkpoint, shared_links=links)
    assert restarted.start_step == 2
    for key, model in restarted.models.items():
        torch.testing.assert_close(model.get_fitting_net().case_embd, saved[key])
    restarted.run()
    assert (directory / "model.ckpt-4.pt").exists()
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


@pytest.mark.parametrize(
    "source_mode,target_mode",
    [
        ("one-hot", "embedding"),
        ("embedding", "one-hot"),
        ("embedding", "different-width"),
    ],
)
def test_checkpoint_refuses_conditioning_conversion(
    tmp_path, monkeypatch, source_mode, target_mode
):
    def configuration(mode):
        config, links = _multi_config({"A": "Default", "B": "Default"})
        for branch in config["model"]["model_dict"].values():
            fitting = branch["fitting_net"]
            fitting["task_embedding"] = (
                {"type": "embedding", "dim": 2 if mode == "embedding" else 3}
                if mode != "one-hot"
                else None
            )
            fitting["dim_case_embd"] = 2 if mode == "one-hot" else 0
        return config, links

    monkeypatch.chdir(tmp_path)
    source, links = configuration(source_mode)
    get_trainer(source, shared_links=links).save_checkpoint(0)
    for load_kind in ("init_model", "restart_model"):
        directory = tmp_path / load_kind
        directory.mkdir()
        monkeypatch.chdir(directory)
        target, links = configuration(target_mode)
        with pytest.raises(ValueError, match="task_embedding must match pretrained"):
            get_trainer(
                target,
                shared_links=links,
                **{load_kind: str(tmp_path / "model.ckpt-0.pt")},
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
    tracer = "_trace_and_compile_graph" if graph_lower else "_trace_and_compile"
    spy = Mock(wraps=getattr(training, tracer))
    monkeypatch.setattr(training, tracer, spy)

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
    assert spy.call_count == 1
