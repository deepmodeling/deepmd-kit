# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import os
import tempfile
import unittest
from contextlib import (
    closing,
)
from copy import (
    deepcopy,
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
from torch.utils._pytree import (
    tree_map_only,
)

from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    WATER_TRAIN,
)
from tests.cases.model_inputs.dpa4 import (
    EXPERTS,
    activate_experts,
    dpa4_model_config,
    expert_inputs,
    expert_model_params,
    hybrid_expert_params,
)
from tests.cases.sources.npy import (
    write_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.support.training.experts import (
    assert_same_output,
    save_checkpoint,
)

# Every frame uses the weights of its elements, so that two steps train them.
_MOE = {"n_experts": 2, "mat_prob": 0.0}


_DESCRIPTOR = {
    "sel": 40,
    "seed": 1,
    "add_chg_spin_ebd": True,
    "default_chg_spin": [0.0, 1.0],
    "moe": _MOE,
}


_FITTING = {"seed": 1, "moe": _MOE}


# A fitting network without MoE, which every branch owns.
_PLAIN_FITTING = {"seed": 1}


_LOSS = {"type": "ener", "start_pref_e": 1, "limit_pref_e": 1, "start_pref_f": 1}


_DATA = {"training_data": {"systems": [WATER_TRAIN], "batch_size": 1}}


_TRAINING = {"numb_steps": 2, "seed": 10, "disp_freq": 1, "save_freq": 2}


def single_task_config(task: str, fitting: dict = _FITTING) -> dict:
    return {
        "model": {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": ["O", "H"],
            "task": task,
            "descriptor": deepcopy(_DESCRIPTOR),
            "fitting_net": deepcopy(fitting),
            "data_stat_nbatch": 1,
        },
        "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-5},
        "loss": deepcopy(_LOSS),
        "optimizer": {"type": "HybridMuon", "weight_decay": 0.03},
        "training": {**deepcopy(_DATA), **_TRAINING},
    }


def multi_task_config(branches: dict[str, dict], fitting: dict = _FITTING) -> dict:
    """Branches sharing the descriptor; values extend a branch.

    An MoE fitting network is shared as well, and one without MoE is owned
    by every branch.
    """
    shared_fitting = "moe" in fitting
    return {
        "model": {
            "preset": "dpa4.5-nano-v20261111",
            "shared_dict": {
                "type_map": ["O", "H"],
                "descriptor": deepcopy(_DESCRIPTOR),
                **({"fitting": deepcopy(fitting)} if shared_fitting else {}),
            },
            "model_dict": {
                key: {
                    "type_map": "type_map",
                    "descriptor": "descriptor",
                    "fitting_net": "fitting" if shared_fitting else deepcopy(fitting),
                    "data_stat_nbatch": 1,
                    **extra,
                }
                for key, extra in branches.items()
            },
        },
        "learning_rate": {"type": "exp", "start_lr": 1e-3, "stop_lr": 1e-5},
        "loss_dict": {key: deepcopy(_LOSS) for key in branches},
        "optimizer": {"type": "HybridMuon", "weight_decay": 0.03},
        "training": {
            "model_prob": dict.fromkeys(branches, 1.0),
            "data_dict": {key: deepcopy(_DATA) for key in branches},
            **_TRAINING,
        },
    }


def build_trainer(
    config: dict,
    finetune_model: str | None = None,
    *,
    restart_model: str | None = None,
    init_model: str | None = None,
) -> Trainer:
    source = TrainingSource.load(
        finetune_model=finetune_model,
        restart_model=restart_model,
        init_model=init_model,
    )
    return Trainer(*resolve_training(deepcopy(config), source))


def _task_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    names = {"task_weight", "task_bias", "adam_task_embedding"}
    parameters = {
        key: value
        for key, value in model.named_parameters()
        if names.intersection(key.split("."))
    }
    selected = branch_local_parameters(model)
    assert len(selected) == len(parameters)
    assert set(selected) == set(parameters.values())
    return parameters


def task_state(tasks: dict[str, TrainingTask]) -> dict[str, dict[str, torch.Tensor]]:
    return {
        key: {
            name: p.detach().clone() for name, p in _task_parameters(task.model).items()
        }
        for key, task in tasks.items()
    }


def changed_tasks(
    before: dict[str, dict[str, torch.Tensor]], tasks: dict[str, TrainingTask]
) -> set[str]:
    changed = set()
    for key, task in tasks.items():
        parameters = _task_parameters(task.model)
        assert parameters.keys() == before[key].keys()
        if any(not torch.equal(before[key][name], p) for name, p in parameters.items()):
            changed.add(key)
    return changed


def test_element_updates_follow_routed_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two identical O-H-B chains differ only in their expert draws and labels."""
    monkeypatch.chdir(tmp_path)
    names = ["O", "H", "B"]
    chain = np.array([[0, 0, 0, 2.5, 0.1, 0, 5, 0, 0.2]])
    data = write_system(
        tmp_path / "chain",
        np.arange(3),
        [{"coord": np.repeat(chain, 2, axis=0), "energy": np.zeros(2)}],
        type_map=names,
    )
    (Path(data) / "nopbc").touch()
    model = dpa4_model_config()
    model.update(
        type_map=names, atom_exclude_types=[1, 2], preset_out_bias={"energy": [0.0] * 3}
    )
    model["descriptor"].update(
        n_blocks=3, random_gamma=False, moe={"n_experts": 0, "mat_prob": 0.5}
    )
    config = _make_config(data, model=model, numb_steps=2)
    config["training"].pop("validation_data")
    config["training"]["training_data"]["batch_size"] = 2
    config["loss"].update(start_pref_f=0, limit_pref_f=0)
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}

    with closing(build_trainer(config)) as trainer:
        task = trainer.tasks["Default"]
        descriptor = task.model.get_descriptor()
        layers = [b.ffns[0] for b in descriptor.blocks] + [descriptor.output_ffn]
        banks = [layer.so3_linear_2.element_weight for layer in layers]
        # Both targets are exact fits. Only participating rows should decay.
        with torch.no_grad():
            for p in task.model.get_fitting_net().parameters():
                p.zero_()
            for p in banks:
                p.fill_(0.125)
        batch = trainer.next_batch()
        draws = batch.inputs["coord"].new_tensor([0.25, 0.75])
        with patch(
            "deepmd.dpmodel.composition.evaluation.computation.xp_uniform",
            return_value=draws,
        ):
            for step in range(2):
                labels = {
                    **batch.labels,
                    "find_energy": torch.arange(2, device=draws.device) == step,
                }
                with patch.object(
                    trainer, "next_batch", return_value=batch._replace(labels=labels)
                ):
                    assert trainer.train_step(task, step).step_applied
                if step == 0:
                    assert all(p not in trainer.optimizer.state for p in banks)
        # O alone contributes to the energy. It depends on the penultimate
        # H projection via one edge, and on the first B projection via two.
        for p, count in zip(banks, (3, 2, 1, 1), strict=True):
            assert torch.count_nonzero(p.grad) == 0
            assert trainer.optimizer.state[p]["step"].tolist() == [1] * count + [0] * (
                3 - count
            )
            assert torch.all(p[:count] < 0.125)
            assert torch.all(p[count:] == 0.125)


class TestExpertTasks(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(prefix="expert_tasks_")
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.tmpdir = directory.name
        os.chdir(self.tmpdir)

    def _check_task_gradients_own_their_storage(self, compiled: bool) -> None:
        """Scaling the gradients of a step in place scales each one once.

        The shared weight and the task increment of an MoE map receive slices
        of one gradient buffer unless the trainer separates them; clipping in
        place would then scale both twice.
        """
        config = multi_task_config({"water": {}, "ice": {}})
        config["training"]["enable_compile"] = compiled
        trainer = build_trainer(config)
        try:
            inputs, labels = trainer.next_batch(is_train=True, task_key="water")
            loss, _, _, _ = trainer.wrapper(
                **inputs, cur_lr=1e-3, label=labels, task_key="water"
            )
            if compiled:
                self.assertTrue(trainer.tasks["water"].executor._graphs)
            loss.backward()
            active = _task_parameters(trainer.tasks["water"].model).values()
            inactive = _task_parameters(trainer.tasks["ice"].model).values()
            self.assertTrue(any(p.grad is not None and p.grad.any() for p in active))
            self.assertTrue(inactive)
            self.assertTrue(all(p.grad is None for p in inactive))
            gradients = [
                parameter.grad
                for parameter in trainer.wrapper.parameters()
                if parameter.grad is not None
            ]
            expected = [0.5 * gradient for gradient in gradients]
            torch._foreach_mul_(gradients, 0.5)
            for gradient, reference in zip(gradients, expected, strict=True):
                torch.testing.assert_close(gradient, reference, rtol=0.0, atol=0.0)
        finally:
            trainer.close()

    def test_task_gradients_own_their_storage(self) -> None:
        self._check_task_gradients_own_their_storage(compiled=False)

    def test_compiled_task_gradients_own_their_storage(self) -> None:
        self._check_task_gradients_own_their_storage(compiled=True)

    def test_tasks_extend_in_finetuning(self) -> None:
        # === A model trained alone keeps the weights of its task fixed ===
        trainer = build_trainer(single_task_config("water"))
        model = trainer.tasks["Default"].model
        task = _task_parameters(model).values()
        self.assertTrue(task)
        self.assertFalse(any(parameter.requires_grad for parameter in task))
        task_ids = {id(parameter) for parameter in task}
        # The parameters that stay fixed next to the task.
        fixed = {
            name
            for name, parameter in model.named_parameters()
            if not parameter.requires_grad and id(parameter) not in task_ids
        }
        trainer.run()
        self.assertFalse(any(bool(parameter.any()) for parameter in task))
        trained = {
            name
            for name, parameter in model.named_parameters()
            if bool(parameter.any())
        }
        for key in ("element_weight", "expert_weight"):
            self.assertTrue(any(key in name for name in trained), key)

        # === Give the task weights of its own, as a branch of several has ===
        checkpoint = os.path.join(self.tmpdir, "model.ckpt.pt")
        pretrained = torch.load(
            checkpoint, map_location=default_device(), weights_only=True
        )
        generator = torch.Generator(device="cpu").manual_seed(3)
        task_names = [f"model.Default.{name}" for name in _task_parameters(model)]
        for name in task_names:
            value = pretrained["model"][name]
            pretrained["model"][name] = 0.05 * torch.randn(
                value.shape, generator=generator
            ).to(value)
        checkpoint = os.path.join(self.tmpdir, "pretrained.pt")
        torch.save(pretrained, checkpoint)

        # === Three tasks from the one: continued, started from it, and new ===
        target = multi_task_config(
            {"water": {}, "ice": {"finetune_head": "water"}, "vapor": {}}
        )
        target["training"]["save_dir"] = "tuned"
        trainer = build_trainer(target, finetune_model=checkpoint)
        state = trainer.wrapper.state_dict()
        for name in task_names:
            value = pretrained["model"][name]
            for branch in ("water", "ice"):
                torch.testing.assert_close(
                    state[name.replace("model.Default.", f"model.{branch}.")], value
                )
            # A new task starts from the shared weights alone.
            fresh = state[name.replace("model.Default.", "model.vapor.")]
            self.assertFalse(bool(fresh.any()), name)
        # The shared networks of the descriptor and of the fitting are those
        # of the pretrained model in every branch.
        shared = {
            name.removeprefix("model.Default."): value
            for name, value in pretrained["model"].items()
            if "element_weight" in name
        }
        for part in (".descriptor.", ".fitting_net."):
            self.assertTrue(any(part in path for path in shared), part)
        for path, expected in shared.items():
            weights = [
                task.model.get_parameter(path) for task in trainer.tasks.values()
            ]
            self.assertTrue(all(weight is weights[0] for weight in weights))
            torch.testing.assert_close(weights[0], expected)
        for name in task_names:
            path = name.removeprefix("model.Default.")
            owners = {
                id(task.model.get_parameter(path)) for task in trainer.tasks.values()
            }
            self.assertEqual(len(owners), len(trainer.tasks))
        # Several tasks train the weights of their own, and a single task
        # fixes nothing else.
        before = task_state(trainer.tasks)
        for task in trainer.tasks.values():
            self.assertTrue(
                all(p.requires_grad for p in _task_parameters(task.model).values())
            )
            self.assertEqual(
                {
                    name
                    for name, parameter in task.model.named_parameters()
                    if not parameter.requires_grad
                },
                fixed,
            )
        with patch.object(trainer, "train_step", wraps=trainer.train_step) as step:
            trainer.run()
        sampled = {call.args[0].key for call in step.call_args_list}
        self.assertTrue(0 < len(sampled) < len(trainer.tasks))
        self.assertEqual(changed_tasks(before, trainer.tasks), sampled)

    def test_new_task_initializes_a_fitting_without_moe(self) -> None:
        trainer = build_trainer(single_task_config("water", _PLAIN_FITTING))
        trainer.run()
        checkpoint = os.path.join(self.tmpdir, "model.ckpt.pt")
        pretrained = torch.load(
            checkpoint, map_location=default_device(), weights_only=True
        )["model"]
        target = multi_task_config({"water": {}, "vapor": {}}, _PLAIN_FITTING)
        target["training"]["save_ckpt"] = "tuned/model.ckpt"
        trainer = build_trainer(target, finetune_model=checkpoint)
        self.addCleanup(trainer.close)
        state = trainer.wrapper.state_dict()
        networks = [
            name
            for name in pretrained
            if ".fitting_net.nets." in name and name.endswith(".w")
        ]
        self.assertTrue(networks)
        for name in networks:
            # The continued task keeps its fitting network, the new one does not.
            torch.testing.assert_close(
                state[name.replace("model.Default.", "model.water.")], pretrained[name]
            )
            self.assertFalse(
                torch.equal(
                    state[name.replace("model.Default.", "model.vapor.")],
                    pretrained[name],
                )
            )
        # Both tasks take the descriptor, and the new one starts without a
        # task of its own.
        task = _task_parameters(trainer.tasks["vapor"].model).values()
        self.assertTrue(task)
        self.assertFalse(any(bool(parameter.any()) for parameter in task))
        for name, value in pretrained.items():
            if ".descriptor." in name and "element_weight" in name:
                torch.testing.assert_close(
                    state[name.replace("model.Default.", "model.vapor.")], value
                )


@pytest.mark.usefixtures("deterministic_reductions")
@pytest.mark.parametrize(
    ("config", "active"),
    [
        pytest.param(single_task_config("water"), set(), id="single"),
        pytest.param(
            multi_task_config({"water": {}, "vapor": {}}, _PLAIN_FITTING),
            {"water"},
            id="multi",
        ),
    ],
)
def test_expert_checkpoint(
    config: dict,
    active: set[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initialization takes the weights alone. Restart reproduces the next update."""
    monkeypatch.chdir(tmp_path)
    # Seed 6 selects vapor, water, water, so resetting the sampler changes
    # the third task. Dense search fixes the input order of edge reductions.
    config["training"].update(numb_steps=3, seed=6, neighbor_graph_method="dense")
    uninterrupted = build_trainer(config)
    uninterrupted.run()

    checkpoint = "model.ckpt-2.pt"
    saved = read(checkpoint, include_progress=True)
    weights = {
        name.removeprefix("model."): value.to(default_device())
        for name, value in saved.state.items()
        if torch.is_tensor(value)
    }
    keys = list(config["model"].get("model_dict", ["Default"]))
    for key in keys:
        branch = {n: v for n, v in weights.items() if n.startswith(f"{key}.")}
        assert any("expert_router" in name for name in branch)
        for part in ("element_weight", "expert_weight"):
            assert any(part in name and value.any() for name, value in branch.items())
        task = [value for name, value in branch.items() if "task_weight" in name]
        assert task and any(value.any() for value in task) == (len(keys) > 1)

    config["training"].update(save_ckpt="resumed.ckpt", disp_file="resumed.out")
    initialized = build_trainer(config, init_model=checkpoint)
    initialized.close()
    assert initialized.start_step == 0
    assert not initialized.optimizer.state

    resumed = build_trainer(config, restart_model=checkpoint)
    assert resumed.start_step == 2
    for trainer in (initialized, resumed):
        assert list(trainer.tasks) == keys
        torch.testing.assert_close(
            trainer.wrapper.model.state_dict(), weights, rtol=0, atol=0
        )
    moments = saved.progress["optimizer"]["state"]
    assert moments
    torch.testing.assert_close(
        resumed.optimizer.state_dict()["state"],
        tree_map_only(torch.Tensor, lambda value: value.to(default_device()), moments),
        rtol=0,
        atol=0,
    )

    before = task_state(resumed.tasks)
    resumed.run()
    for trainer in (uninterrupted, resumed):
        assert trainer.clock.updates_applied == 3
        assert changed_tasks(before, trainer.tasks) == active
        state = trainer.wrapper.model.state_dict()
        assert any(
            "expert_weight" in name and not torch.equal(state[name], value)
            for name, value in weights.items()
        )
    torch.testing.assert_close(
        resumed.wrapper.model.state_dict(), uninterrupted.wrapper.model.state_dict()
    )
    actual = resumed.optimizer.state_dict()
    expected = uninterrupted.optimizer.state_dict()
    assert actual["param_groups"] == expected["param_groups"]
    torch.testing.assert_close(actual["state"], expected["state"])


@pytest.mark.parametrize(
    ("source", "trainable"),
    [
        (None, [False, True]),
        ({"n_experts": 0, "element": False}, False),
        ({"n_experts": 0}, True),
    ],
    ids=["plain", "task", "element"],
)
def test_growing_experts_preserves_energy_and_force(
    source: dict | None, trainable: bool | list[bool], tmp_path: Path
) -> None:
    """Only the extra expert increments start at zero during weight transfer."""
    batch = expert_inputs()
    params = expert_model_params(source, source)
    target_params = expert_model_params(EXPERTS, EXPERTS)
    for config in (params, target_params):
        config["fitting_net"]["trainable"] = trainable
    original = activate_experts(
        build(copy.deepcopy(params)).to(default_device())
    ).eval()
    with torch.no_grad():
        original.atomic_model.fitting_net.nets[()].output_layer.w.add_(0.25)
    expected = forward_graph(original, *batch)
    target = build(copy.deepcopy(target_params)).to(default_device()).eval()
    assert not torch.allclose(
        forward_graph(target, *batch)["energy"], expected["energy"]
    )
    with pytest.raises(RuntimeError, match="Missing key"):
        copy.deepcopy(target).load_state_dict(original.state_dict())
    path = tmp_path / "source.pt"
    save_checkpoint(path, original, params)
    record = TrainingSource.load(init_model=str(path))
    record.restore_weights(TaskModels(target))
    state = target.state_dict()
    missing = state.keys() - original.state_dict().keys()
    assert missing
    for name in missing:
        if ".expert_router." not in name:
            assert not torch.count_nonzero(state[name]), name
    assert_same_output(forward_graph(target, *batch), expected)

    if source is None:
        save_checkpoint(path, target, target_params)
        with pytest.raises(ValueError, match="entries absent from the target model"):
            TrainingSource.load(init_model=str(path)).restore_weights(
                TaskModels(original)
            )
        key = next(iter(dict(original.named_parameters())))
    else:
        key = "atomic_model.fitting_net.task_weight.1"
    record.model_state.pop(f"model.Default.{key}")
    with pytest.raises(ValueError, match=key):
        record.restore_weights(TaskModels(target))


def test_existing_experts_require_complete_weights(tmp_path: Path) -> None:
    """A missing router or task increment must not fall back to its initial value."""
    params = hybrid_expert_params(EXPERTS, EXPERTS)
    original = activate_experts(
        build(copy.deepcopy(params)).to(default_device())
    ).eval()
    path = tmp_path / "experts.pt"
    save_checkpoint(path, original, params)
    record = TrainingSource.load(init_model=str(path))
    target = build(copy.deepcopy(params)).to(default_device()).eval()
    record.restore_weights(TaskModels(target))
    assert_same_output(
        forward_graph(target, *expert_inputs()),
        forward_graph(original, *expert_inputs()),
    )
    for suffix in (
        "descriptor.descrpt_list.0.expert_router.adamw_head",
        "fitting_net.task_weight.1",
    ):
        key = f"model.Default.atomic_model.{suffix}"
        saved = record.model_state.pop(key)
        with pytest.raises(ValueError, match=suffix):
            record.restore_weights(TaskModels(target))
        record.model_state[key] = saved
