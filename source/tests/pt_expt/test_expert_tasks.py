# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tasks of an MoE model in training and fine-tuning."""

import os
import shutil
import tempfile
import unittest
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.config.compat import (
    update_deepmd_input,
)
from deepmd.config.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.pt_expt.entrypoints.main import (
    get_trainer,
)
from deepmd.pt_expt.runtime.env import (
    DEVICE,
)
from deepmd.pt_expt.train.checkpoint import (
    TrainingSource,
)
from deepmd.pt_expt.train.finetune import (
    get_finetune_rules,
)
from deepmd.pt_expt.train.multi_task import (
    preprocess_shared_params,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)

_PT_DATA = str(Path(__file__).parent.parent / "pt" / "water" / "data" / "data_0")
# Every frame uses the weights of its elements, so that two steps train them.
_MOE = {"n_experts": 2, "mat_prob": 0.0}
_DESCRIPTOR = {
    "sel": 40,
    "seed": 1,
    "use_amp": False,
    "add_chg_spin_ebd": True,
    "default_chg_spin": [0.0, 1.0],
    "moe": _MOE,
}
_FITTING = {"seed": 1, "moe": _MOE}
# A fitting network without MoE, which every branch owns.
_PLAIN_FITTING = {"seed": 1}
_LOSS = {"type": "ener", "start_pref_e": 1, "limit_pref_e": 1, "start_pref_f": 1}
_DATA = {"training_data": {"systems": [_PT_DATA], "batch_size": 1}}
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
):
    config = deepcopy(config)
    config["model"] = expand_model_preset(config["model"])
    multi_task = "model_dict" in config["model"]
    shared_links = None
    if multi_task:
        config["model"], shared_links = preprocess_shared_params(config["model"])
    finetune_links = None
    source = TrainingSource.load(finetune_model=finetune_model)
    if source is not None:
        config["model"], finetune_links = get_finetune_rules(source, config["model"])
    config = update_deepmd_input(config, warning=False)
    config = normalize(config, multi_task=multi_task)
    return get_trainer(
        config,
        init_model=init_model,
        restart_model=restart_model,
        source=source,
        finetune_links=finetune_links,
        shared_links=shared_links,
    )


def task_state(models: dict[str, torch.nn.Module]) -> dict[str, list[torch.Tensor]]:
    return {
        key: [p.detach().clone() for p in branch_local_parameters(model)]
        for key, model in models.items()
    }


def changed_tasks(
    before: dict[str, list[torch.Tensor]], models: dict[str, torch.nn.Module]
) -> set[str]:
    return {
        key
        for key, model in models.items()
        if any(
            not torch.equal(old, new)
            for old, new in zip(
                before[key], branch_local_parameters(model), strict=True
            )
        )
    }


class TestExpertTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.isdir(_PT_DATA):
            raise unittest.SkipTest(f"Test data not found: {_PT_DATA}")

    def setUp(self) -> None:
        self.cwd = os.getcwd()
        self.tmpdir = tempfile.mkdtemp(prefix="expert_tasks_")
        os.chdir(self.tmpdir)

    def tearDown(self) -> None:
        os.chdir(self.cwd)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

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
            inputs, labels = trainer.get_data(is_train=True, task_key="water")
            loss, _, _ = trainer.wrapper(
                **inputs, cur_lr=1e-3, label=labels, task_key="water"
            )
            loss.backward()
            active = branch_local_parameters(trainer.models["water"])
            inactive = branch_local_parameters(trainer.models["ice"])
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
            trainer._close_data_systems()

    def test_task_gradients_own_their_storage(self) -> None:
        self._check_task_gradients_own_their_storage(compiled=False)

    @REQUIRES_SUPPORTED_COMPILE
    def test_compiled_task_gradients_own_their_storage(self) -> None:
        self._check_task_gradients_own_their_storage(compiled=True)

    def test_tasks_extend_in_finetuning(self) -> None:
        # === A model trained alone keeps the weights of its task fixed ===
        trainer = build_trainer(single_task_config("water"))
        model = trainer.models["Default"]
        task = branch_local_parameters(model)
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
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        generator = torch.Generator(device="cpu").manual_seed(3)
        task_names = [
            name
            for name in state["model"]
            if "task_weight" in name or "task_bias" in name or "adam_task" in name
        ]
        self.assertEqual(len(task_names), len(task))
        for name in task_names:
            value = state["model"][name]
            state["model"][name] = 0.05 * torch.randn(
                value.shape, generator=generator
            ).to(value)
        source = {name: state["model"][name] for name in task_names}
        torch.save(state, checkpoint)

        # === Three tasks from the one: continued, started from it, and new ===
        trainer = build_trainer(
            multi_task_config(
                {"water": {}, "ice": {"finetune_head": "water"}, "vapor": {}}
            ),
            finetune_model=checkpoint,
        )
        state = trainer._unwrapped.state_dict()
        for name, value in source.items():
            for branch in ("water", "ice"):
                torch.testing.assert_close(
                    state[name.replace("model.Default.", f"model.{branch}.")], value
                )
            # A new task starts from the shared weights alone.
            fresh = state[name.replace("model.Default.", "model.vapor.")]
            self.assertFalse(bool(fresh.any()), name)
        # The shared networks of the descriptor and of the fitting are those
        # of the pretrained model in every branch.
        shared = [
            name
            for name in state
            if name.startswith(("model.vapor.", "model.water."))
            and "element_weight" in name
        ]
        for part in (".descriptor.", ".fitting_net."):
            self.assertTrue(any(part in name for name in shared), part)
        pretrained = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        for name in shared:
            branch = name.split(".")[1]
            torch.testing.assert_close(
                state[name],
                pretrained["model"][name.replace(f"model.{branch}.", "model.Default.")],
            )
        # Several tasks train the weights of their own, and a single task
        # fixes nothing else.
        before = task_state(trainer.models)
        for key in trainer.model_keys:
            self.assertTrue(
                all(
                    p.requires_grad
                    for p in branch_local_parameters(trainer.models[key])
                )
            )
            self.assertEqual(
                {
                    name
                    for name, parameter in trainer.models[key].named_parameters()
                    if not parameter.requires_grad
                },
                fixed,
            )
        trainer.run()
        self.assertTrue(changed_tasks(before, trainer.models))

    def test_new_task_initializes_a_fitting_without_moe(self) -> None:
        trainer = build_trainer(single_task_config("water", _PLAIN_FITTING))
        trainer.run()
        checkpoint = os.path.join(self.tmpdir, "model.ckpt.pt")
        pretrained = torch.load(checkpoint, map_location=DEVICE, weights_only=True)[
            "model"
        ]
        trainer = build_trainer(
            multi_task_config({"water": {}, "vapor": {}}, _PLAIN_FITTING),
            finetune_model=checkpoint,
        )
        state = trainer._unwrapped.state_dict()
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
        task = branch_local_parameters(trainer.models["vapor"])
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
    saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    weights = {
        name.removeprefix("model."): value
        for name, value in saved["model"].items()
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

    initialized = build_trainer(config, init_model=checkpoint)
    initialized._close_data_systems()
    assert initialized.start_step == 0
    assert not initialized.optimizer.state

    config["training"].update(save_ckpt="resumed.ckpt", disp_file="resumed.out")
    resumed = build_trainer(config, restart_model=checkpoint)
    assert resumed.start_step == 2
    for trainer in (initialized, resumed):
        assert trainer.model_keys == keys
        torch.testing.assert_close(
            trainer.wrapper.model.state_dict(), weights, rtol=0, atol=0
        )
    assert saved["optimizer"]["state"]
    torch.testing.assert_close(
        resumed.optimizer.state_dict()["state"],
        saved["optimizer"]["state"],
        rtol=0,
        atol=0,
    )

    before = task_state(resumed.models)
    resumed.run()
    for trainer in (uninterrupted, resumed):
        assert trainer.scheduler.last_epoch == 3
        assert changed_tasks(before, trainer.models) == active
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
