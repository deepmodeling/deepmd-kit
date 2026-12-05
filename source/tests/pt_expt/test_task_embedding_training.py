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
        "task_embedding": {"dim": 3},
        "seed": 43,
    }
    config = _make_config(str(data), model, numb_steps=2)
    config["training"]["enable_compile"] = False
    config["training"]["seed"] = 43
    config["optimizer"] = {"type": "Adam"}
    return config


def _multi_config(parents):
    config = _single_config()
    model = config["model"]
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
        get_pt_trainer({"model": {"fitting_net": {"task_embedding": {"dim": 3}}}})
