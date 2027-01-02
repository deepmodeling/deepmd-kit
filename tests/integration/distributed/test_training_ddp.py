# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-rank training and gradient reduction on NCCL or Gloo."""

from contextlib import (
    closing,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist

from deepmd.dpmodel.assembly.expert_merge import (
    branch_local_parameters,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train import (
    run,
)
from deepmd.train.schedule.budget import (
    compute_total_numb_batch,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.step import (
    TrainStepResult,
)
from deepmd.train.session.tasks import (
    TrainingTask,
)
from tests.cases.data.paths import (
    REFERENCE,
    WATER_TRAIN,
)
from tests.cases.model_inputs.dpa2 import (
    DPA2_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
    deployment_config,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.npy import (
    _create_small_system,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from tests.integration.distributed.training import (
    _gradients,
    _state,
    _trainer,
    _training_weights,
    _weights,
)
from tests.integration.distributed.training import data as data
from tests.integration.distributed.two_ranks import (
    run_two_ranks,
    spawn_two_ranks,
)
from tests.support.training.compiled import (
    expect_compiled_training,
)
from tests.support.training.restart import (
    _record_training,
)

pytestmark = pytest.mark.skipif(
    default_device().type == "cuda" and torch.cuda.device_count() < 2,
    reason="NCCL training tests require at least two GPUs",
)


def _worker_training_device(rank: int) -> None:
    group = dist.group.WORLD
    caller = 1 - rank
    config = _make_config(numb_steps=1, model=se_a_water_model())
    gather = dist.all_gather_object

    def gather_on_rank(*args: Any, **kwargs: Any) -> None:
        assert torch.cuda.current_device() == rank
        gather(*args, **kwargs)

    def fail_step() -> None:
        assert torch.cuda.current_device() == rank
        raise RuntimeError("training interrupted")

    with (
        torch.cuda.device(caller),
        patch.object(dist, "all_gather_object", gather_on_rank),
    ):
        with pytest.raises(ValueError, match="requires a model section"):
            run({}, process_group=group)
        assert torch.cuda.current_device() == caller
        assert dist.group.WORLD is group

        trainer = _trainer(deepcopy(config))
        assert torch.cuda.current_device() == caller
        with (
            patch.object(trainer, "on_train_begin", fail_step),
            pytest.raises(RuntimeError, match="training interrupted"),
        ):
            trainer.run()
        assert torch.cuda.current_device() == caller

        result = run(config, process_group=group)
        assert result.updates_applied == 1
        assert torch.cuda.current_device() == caller
        assert dist.group.WORLD is group


@pytest.mark.cuda_ci
@pytest.mark.skipif(default_device().type != "cuda", reason="Requires two CUDA devices")
def test_training_restores_caller_device(tmp_path: Path) -> None:
    """Borrow NCCL across failed launches, direct training and a complete run."""
    spawn_two_ranks(_worker_training_device, tmp_path, device="cuda", timeout=60)


def _worker_epoch_schedule(rank: int, data: tuple[str, str]) -> dict:
    # Different batch sizes create genuinely different local epoch lengths.
    # Every rank must use the chief's schedule to avoid mismatched collectives.
    config = _make_config(*data)
    del config["training"]["numb_steps"]
    config["training"]["numb_epoch"] = 1.0
    config["training"]["training_data"]["batch_size"] = 1 + rank
    trainer = _trainer(config)
    try:
        reader = trainer.tasks["Default"].training_data
        local = compute_total_numb_batch(
            reader.get_epoch_batch_counts(dist.get_world_size()), reader.epoch_shares
        )
        return {"local": local, "steps": trainer.num_steps}
    finally:
        trainer.close()


def _synchronize_contacts(rank: int) -> None:
    from deepmd.dpmodel.neighbor.environment.contact_clamp import (
        ContactClamp,
    )
    from deepmd.train.session.parallel import (
        synchronize_contact_edges,
    )

    values = torch.tensor(
        ([0.5, 0.7], [0.6, 0.8])[rank], dtype=torch.float64, device=default_device()
    )
    atom_type = torch.zeros_like(values, dtype=torch.int64)
    clamp = ContactClamp(["O", "H"], inner=0.75, support=2).to(default_device())
    clamp.observe(
        values,
        atom_type,
        atom_type + 1,
        values > 0,
        torch.arange(2, device=default_device()),
    )
    synchronize_contact_edges([clamp])
    torch.testing.assert_close(clamp.contacts[0, 1], values.new_tensor([0.5, 0.6]))
    assert clamp.edges[0, 1].item() == pytest.approx(0.6)


def test_ranks_adopt_the_same_contact_record(tmp_path: Path) -> None:
    spawn_two_ranks(_synchronize_contacts, tmp_path, device=default_device().type)


def test_ranks_share_the_chief_epoch_length(data: tuple[str, str]) -> None:
    first, second = run_two_ranks(_worker_epoch_schedule, data)
    assert first["local"] == 4
    assert second["local"] != first["local"]
    assert first["steps"] == second["steps"] == 4


def _worker_filtered_train(rank: int) -> dict:
    config = _make_config(WATER_TRAIN, WATER_TRAIN, numb_steps=4)
    training = config["training"]
    # Only about a quarter of the water frames have no pair closer than 0.92 Å.
    training["training_data"].update(batch_size=2, min_pair_dist=0.92)
    training["seed"] += rank
    trainer = _trainer(config)
    sizes = []
    fetch = trainer.next_batch

    def counting_fetch(*args: Any, **kwargs: Any) -> Any:
        batch = fetch(*args, **kwargs)
        if kwargs.get("is_train", True):
            kept = batch.labels["pair_margin"].reshape(-1)
            assert (kept >= 1.0).all()
            sizes.append(kept.numel())
        return batch

    trainer.next_batch = counting_fetch
    trainer.run()
    return {"sizes": sizes, "weights": _training_weights(rank, trainer)}


def test_filtered_ranks_stay_in_lockstep() -> None:
    first, second = run_two_ranks(_worker_filtered_train)
    assert min(len(first["sizes"]), len(second["sizes"])) >= 4
    assert min(first["sizes"] + second["sizes"]) == 1
    torch.testing.assert_close(first["weights"], second["weights"])


def _run_training(trainer: Trainer) -> list[str]:
    """Exclude precompilation and validation from observations of each update."""
    tasks = []
    train_step = trainer.train_step

    def record_step(task: TrainingTask, step: int) -> TrainStepResult:
        tasks.append(task.key)
        if trainer.enable_compile:
            with expect_compiled_training(task):
                return train_step(task, step)
        return train_step(task, step)

    with patch.object(trainer, "train_step", record_step):
        trainer.run()
    return tasks


def _worker_train(rank: int, config: dict) -> dict:
    """Record reduced gradients and task choices at the optimizer boundary."""
    trainer = _trainer(config)
    gradients = []

    def record_gradients(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        gradients.append(_gradients(trainer))

    with trainer.optimizer.register_step_pre_hook(record_gradients):
        tasks = _run_training(trainer)
    return {
        "weights": _training_weights(rank, trainer),
        "gradients": gradients,
        "tasks": tasks,
    }


def _check_updates(config: dict) -> tuple[list[str], list[str]]:
    first, second = run_two_ranks(_worker_train, config)
    torch.testing.assert_close(first["weights"], second["weights"])
    assert len(first["gradients"]) == config["training"]["numb_steps"]
    assert all(first["gradients"])
    torch.testing.assert_close(first["gradients"], second["gradients"], atol=0, rtol=0)
    return first["tasks"], second["tasks"]


def _worker_partial_update(rank: int, data: str) -> None:
    """Exercise a rank with no parameter path and a remote-only gradient."""
    config = _make_multitask_config(_descriptor_se_e2_a, data, 4)
    config["model"]["shared_dict"]["my_descriptor"]["trainable"] = False
    config["model"]["model_dict"]["model_1"]["fitting_net"]["trainable"] = False
    config["training"].update(zero_stage=1, task_sampling="independent")
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.1}
    with closing(_trainer(config)) as trainer:
        trainer.on_train_begin()
        frozen, active = trainer.tasks.values()
        param = next(p for p in active.model.parameters() if p.requires_grad)

        # One local gradient of six gives three on both ranks.
        with param.register_hook(lambda g: torch.full_like(g, 6.0)):
            result = trainer.train_step(active if rank else frozen, 0)
        assert result.step_applied
        torch.testing.assert_close(param.grad, torch.full_like(param, 3.0))

        # Cancellation leaves a participating zero gradient with momentum.
        previous = param.detach().clone()
        direction = 2.0 if rank else -2.0
        with param.register_hook(lambda g: torch.full_like(g, direction)):
            result = trainer.train_step(active, 1)
        assert result.step_applied
        torch.testing.assert_close(param.grad, torch.zeros_like(param))
        assert not torch.equal(param, previous)

        previous = param.detach().clone()
        result = trainer.train_step(frozen, 2)
        assert not result.step_applied and param.grad is None
        assert trainer.clock.updates_applied == 2
        torch.testing.assert_close(param, previous, atol=0, rtol=0)

        def reject(types: np.ndarray, n_node: np.ndarray | None) -> None:
            raise ValueError("invalid frame on rank 1")

        if rank:
            active.check_preset = reject
        with pytest.raises(
            ValueError if rank else RuntimeError,
            match="invalid frame" if rank else "Another training rank",
        ):
            trainer.train_step(active, 3)
        assert trainer.clock.updates_applied == 2
        torch.testing.assert_close(param, previous, atol=0, rtol=0)

    # A throwing local optimizer must reach the same decision as its peers
    # before any rank attempts to broadcast its parameter shard.
    with closing(_trainer(config)) as trainer:
        trainer.on_train_begin()
        local = trainer.optimizer.optim
        with (
            patch.object(
                local,
                "step",
                side_effect=ValueError("local update failed") if rank else local.step,
            ),
            pytest.raises(
                ValueError if rank else RuntimeError,
                match="local update failed" if rank else "Another training rank",
            ),
        ):
            trainer.train_step(trainer.tasks["model_2"], 0)

    # A finite gradient can overflow a second moment on its owner alone.
    config["model"]["shared_dict"]["my_descriptor"]["precision"] = "float32"
    for model in config["model"]["model_dict"].values():
        model["fitting_net"]["precision"] = "float32"
    with closing(_trainer(config)) as trainer:
        trainer.on_train_begin()
        active = trainer.tasks["model_2"]
        param = next(p for p in active.model.parameters() if p.requires_grad)
        # A raw square of 1e40 overflows FP32, but the weighted moment
        # of 1e37 is representable on the optimizer owner.
        with param.register_hook(lambda g: torch.full_like(g, 1e20)):
            assert trainer.train_step(active, 0).step_applied
        local = trainer.optimizer.optim
        if param in local.state:
            torch.testing.assert_close(
                local.state[param]["exp_avg_sq"], torch.full_like(param, 1e37)
            )
        with (
            param.register_hook(lambda g: torch.full_like(g, 1e21)),
            pytest.raises(FloatingPointError, match="optimizer state"),
        ):
            trainer.train_step(active, 1)
        assert trainer.clock.updates_applied == 1


def test_partial_update_and_local_failure(
    data: tuple[str, str], tmp_path: Path
) -> None:
    """Every rank agrees on omitted, canceled and failed gradient updates."""
    spawn_two_ranks(
        _worker_partial_update,
        tmp_path,
        data[0],
        device=default_device().type,
        timeout=30,
    )


def _worker_shared_broadcast(rank: int, data: str) -> dict:
    config = _make_multitask_config(_descriptor_se_e2_a, data, 2)
    model = config["model"]
    model["shared_dict"]["other"] = deepcopy(_descriptor_se_e2_a)
    for key, task in model["model_dict"].items():
        last = "my_descriptor" if key == "model_1" else "other"
        task["descriptor"] = {
            "type": "hybrid",
            "list": ["my_descriptor", "other", last],
        }

    broadcast = dist.broadcast

    def checked(tensor: torch.Tensor, src: int) -> None:
        # Catch incompatible counts before the backend can abort the process.
        layouts = [None, None]
        dist.all_gather_object(layouts, (tensor.shape, tensor.dtype))
        assert layouts[0] == layouts[1], layouts
        broadcast(tensor, src)

    with patch.object(dist, "broadcast", side_effect=checked) as send:
        trainer = _trainer(config)
    with closing(trainer):
        wrapper = trainer.wrapper
        first, second = (
            task.model.get_descriptor().descrpt_list for task in trainer.tasks.values()
        )
        weight = next(first[0].parameters())
        assert weight is next(first[2].parameters()) is next(second[0].parameters())
        assert weight is not next(first[1].parameters())
        assert first[0].davg is first[2].davg is second[0].davg
        assert first[0].davg is not first[1].davg
        tensors = [*wrapper.parameters(), *wrapper.buffers()]
        assert [call.args[0].data_ptr() for call in send.call_args_list] == [
            tensor.data_ptr() for tensor in tensors
        ]
        trainer.on_train_begin()
        assert trainer.train_step(trainer.tasks["model_1"], 0).step_applied
        return {key: value.cpu() for key, value in _weights(trainer).items()}


def test_shared_broadcast(data: tuple[str, str]) -> None:
    first, second = run_two_ranks(_worker_shared_broadcast, data[0])
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_ddp_multitask_gradient(data: tuple[str, str]) -> None:
    config = _make_multitask_config(_descriptor_se_e2_a, data[0], 2)
    first, second = _check_updates(config)
    assert first == second
    assert set(first) == {"model_1", "model_2"}


def test_ddp_depth_attention(data: tuple[str, str]) -> None:
    """Single-source attention leaves unused weights on consecutive steps."""
    model = dpa4_model_config()
    model["descriptor"].update(
        so2_attn_res="independent", mixing_layers=2, random_gamma=False
    )
    _check_updates(_make_config(*data, numb_steps=2, model=model))


def test_ddp_molecular_token_readout(tmp_path: Path) -> None:
    """Without encoder layers the token readout bypasses the pair projections."""
    data = str(tmp_path / "molecules")
    _create_small_system(data)
    (Path(data) / "nopbc").touch()
    config = _make_config(data, data, numb_steps=2, model=se_a_water_model())
    config["model"]["descriptor"] = {
        "type": "unimol",
        "encoder_layers": 0,
        "no_final_head_layer_norm": True,
        "encoder_embed_dim": 8,
        "encoder_attention_heads": 2,
        "seed": 17,
    }
    config["loss"].update(start_pref_f=0, limit_pref_f=0)
    _check_updates(config)


def test_ddp_population() -> None:
    """Both ranks agree on consecutive population updates."""
    data = REFERENCE / "population" / "data"
    config = _make_config(str(data), str(data), numb_steps=2)
    config["model"] = {
        "preset": "dpa4c-mini-v20261111",
        "type_map": ["Ti", "O"],
        "bridging_method": "none",
        "descriptor": {
            "add_chg_spin_ebd": True,
            "default_chg_spin": [1.0, 2.0],
            "seed": 1,
        },
        "fitting_net": {"type": "population", "neuron": [8], "seed": 1},
        "data_stat_nbatch": 1,
    }
    config["loss"] = {"type": "population"}
    _check_updates(config)


def test_ddp_compile_single_task(data: tuple[str, str]) -> None:
    config = _make_config(*data, numb_steps=2, model=se_a_water_model())
    config["training"]["enable_compile"] = True
    _check_updates(config)


def test_ddp_compile_multitask(data: tuple[str, str]) -> None:
    config = _make_multitask_config(_descriptor_se_e2_a, data[0], 2)
    config["training"].update(enable_compile=True, task_sampling="independent")
    first, second = _check_updates(config)
    assert first != second
    assert set(first) == set(second) == {"model_1", "model_2"}


def _backward(
    trainer: Trainer,
    inputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    learning_rate: float,
) -> dict[str, torch.Tensor]:
    """Run a backward pass without an optimizer update."""
    trainer.wrapper.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    loss, _, _, _ = trainer.wrapper(**inputs, cur_lr=learning_rate, label=labels)
    loss.backward()
    return _gradients(trainer)


def _worker_gradients(rank: int, config: dict) -> dict:
    """Retain both updates and the local batches for single-process replay."""
    trainer = _trainer(config)
    initial = _state(trainer)

    def snapshot(trainer: Trainer, result: TrainStepResult) -> dict:
        gradients = _gradients(trainer)
        assert {
            name
            for name, param in trainer.wrapper.named_parameters()
            if param in trainer.optimizer.state
        } == gradients.keys()
        return {
            "grads": gradients,
            "weights": _state(trainer),
            "lr": result.learning_rate,
        }

    records = _record_training(trainer, snapshot=snapshot)
    return {
        "initial": initial,
        "steps": records,
    }


def _gradient_config(data: tuple[str, str], case: str) -> tuple[dict, set[str]]:
    """Identify the projections and residual groups bypassed by each fitting."""
    config = _make_config(*data, numb_steps=2, model=se_a_water_model())
    config["training"]["seed"] = 42
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.03}
    unused = set()
    if case == "se_e3":
        descriptor = config["model"]["descriptor"]
        descriptor["type"] = case
        del descriptor["type_one_side"], descriptor["axis_neuron"]
        unused = {
            "embeddings._module_networks.1.layers.0",
            "embeddings._module_networks.1.layers.1",
        }
    elif case == "dpa2":
        config["model"] = deepcopy(DPA2_CONFIG)
        config["model"]["descriptor"]["repformer"].update(
            update_g1_has_conv=False, update_g1_has_grrg=False
        )
        unused = {"repformers.g2_embd"}
    elif case == "dpa4":
        config["model"] = dpa4_model_config()
        config["model"]["descriptor"].update(
            n_blocks=0, lmax=0, mmax=0, kmax=0, random_gamma=False
        )
        unused = {
            "radial_embedding.net.0",
            "radial_embedding.net.1",
            "radial_embedding.net.3",
        }
    elif case.startswith("dpa3"):
        model = config["model"] = deployment_config()
        if case == "dpa3-sequential":
            model["descriptor"]["repflow"]["sequential_update"] = True
        elif case == "dpa3-empty-edge-projection":
            model["descriptor"]["repflow"].update(
                sequential_update=True,
                optim_update=False,
                a_compress_rate=1,
                a_compress_e_rate=0,
                a_compress_use_split=False,
            )
            unused = {
                "repflows.layers.0.a_compress_e_linear",
                "repflows.layers.1.a_compress_e_linear",
            }
        else:
            unused = {
                "repflows.layers.1.angle_self_linear",
                "repflows.layers.1.a_residual",
            }
            if case == "dpa3-dipole":
                model["fitting_net"].update(type="dipole")
                config["loss"] = {"type": "tensor", "pref": 1.0, "pref_atomic": 0.0}
            else:
                unused.update(
                    {
                        "repflows.layers.0.angle_self_linear",
                        "repflows.layers.0.a_residual",
                        "repflows.layers.1.edge_self_linear",
                        "repflows.layers.1.edge_angle_linear1",
                        "repflows.layers.1.edge_angle_linear2",
                        "repflows.layers.1.e_residual",
                    }
                )
    for key in ("descriptor", "fitting_net"):
        config["model"][key]["precision"] = "float64"
    return config, unused


@pytest.mark.parametrize(
    "case",
    [
        "se_e2_a",
        "se_e3",
        "dpa2",
        "dpa3",
        "dpa3-sequential",
        "dpa3-empty-edge-projection",
        "dpa3-dipole",
        "dpa4",
    ],
)
def test_ddp_gradient_equals_average(
    data: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    config, unused = _gradient_config(data, case)
    first, second = run_two_ranks(_worker_gradients, config)
    monkeypatch.chdir(tmp_path)
    trainer = _trainer(config)
    state = trainer.wrapper.state_dict()
    state.update(first["initial"])
    assert len(first["steps"]) == 2
    for left, right in zip(first["steps"], second["steps"], strict=True):
        assert not torch.equal(left[1][0]["coord"], right[1][0]["coord"])
        torch.testing.assert_close(left[2], right[2], atol=0, rtol=0)
        trainer.wrapper.load_state_dict(state)
        local = []
        for _, (inputs, labels), _ in (left, right):
            local.append(
                _backward(
                    trainer,
                    {key: value.to(default_device()) for key, value in inputs.items()},
                    {
                        key: torch.as_tensor(value, device=default_device())
                        for key, value in labels.items()
                    },
                    left[2]["lr"],
                )
            )
        assert local[0] and local[0].keys() == local[1].keys()
        expected = {key: (local[0][key] + local[1][key]) / 2 for key in local[0]}
        torch.testing.assert_close(left[2]["grads"], expected, atol=1e-10, rtol=1e-10)
        missing = {
            name
            for name, p in trainer.wrapper.named_parameters()
            if p.requires_grad and name not in expected
        }
        assert {
            name.split(".descriptor.")[-1].rsplit(".", 1)[0] for name in missing
        } == unused
        weights = left[2]["weights"]
        assert all(torch.equal(weights[name], state[name]) for name in missing)
        assert any(not torch.equal(weights[name], state[name]) for name in expected)
        state.update(weights)
    trainer.close()


def _experts_config(data: tuple[str, str], multi_task: bool) -> dict:
    """The router uses element weights on every frame."""
    descriptor = {
        "sel": 40,
        "seed": 1,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "moe": {"n_experts": 3, "mat_prob": 0.0},
    }
    fitting = {"seed": 1, "moe": {"n_experts": 2, "mat_prob": 0.0}}
    if multi_task:
        config = _make_multitask_config(
            descriptor, data[0], numb_steps=2, share_fitting=True
        )
        config["model"]["shared_dict"]["my_fitting"] = fitting
    else:
        config = _make_config(*data, numb_steps=2)
        config["model"].update(descriptor=descriptor, fitting_net=fitting)
    config["model"]["preset"] = "dpa4.5-nano-v20261111"
    config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.03}
    return config


def _worker_experts_train(rank: int, config: dict) -> dict:
    trainer = _trainer(config)
    tasks = _run_training(trainer)
    assert len(tasks) == config["training"]["numb_steps"]
    local = [
        parameter
        for task in trainer.tasks.values()
        for parameter in branch_local_parameters(task.model)
    ]
    assert len(set(local)) == len(local)
    return _training_weights(rank, trainer)


def _check_experts(config: dict) -> None:
    weights, other = run_two_ranks(_worker_experts_train, config)
    torch.testing.assert_close(weights, other)
    # Expert and element weights start at zero. Only multiple tasks need
    # trainable task increments alongside the shared weights.
    trained = {name for name, value in weights.items() if value.any()}
    for key in ("element_weight", "expert_weight"):
        assert any(key in name for name in trained), key
    tasks = {
        name
        for name in weights
        if "task_weight" in name or "adam_task_embedding" in name
    }
    assert tasks
    assert bool(tasks & trained) == ("model_dict" in config["model"])


@pytest.mark.parametrize("multi_task", [False, True], ids=["single", "shared"])
def test_ddp_experts(data: tuple[str, str], multi_task: bool) -> None:
    config = _experts_config(data, multi_task)
    # Sharding a shared network must preserve distinct per-task increments.
    if multi_task:
        config["training"]["zero_stage"] = 1
    _check_experts(config)


def test_ddp_experts_compiled(data: tuple[str, str]) -> None:
    config = _experts_config(data, multi_task=False)
    config["training"]["enable_compile"] = True
    _check_experts(config)


def _worker_experts_gradients(rank: int, data: tuple[str, str]) -> dict:
    config = _experts_config(data, multi_task=False)
    config["model"]["type_map"] = ["O", "H", "B", "C"]
    trainer = _trainer(config)
    inputs, labels = trainer.next_batch(is_train=True)
    parameters = {
        name: parameter
        for name, parameter in trainer.wrapper.named_parameters()
        if parameter.requires_grad
    }

    draws = trainer.tasks["Default"].training_evaluator.computation.draw_mat(
        inputs["coord"], len(inputs["atype"])
    )
    geometries = trainer._element_rows.geometries("Default")

    def loss(module: torch.nn.Module) -> tuple[torch.Tensor, dict]:
        torch.manual_seed(rank)
        geometries.clear()
        value, _, _, positions = module(
            **inputs,
            cur_lr=1e-3,
            label=labels,
            task_key="Default",
            mat_draws=draws,
            geometries=geometries,
        )
        return value, positions

    reduced = 0
    all_reduce = dist.all_reduce

    def counting_all_reduce(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal reduced
        reduced += tensor.numel()
        return all_reduce(tensor, *args, **kwargs)

    counts = []
    # Only rank zero sees H on the first step. Both ranks lose it on the second.
    for step in range(2):
        if rank == 1 or step == 1:
            inputs["atype"] = torch.zeros_like(inputs["atype"])
        trainer.optimizer.zero_grad(set_to_none=True)
        gradients = torch.autograd.grad(
            loss(trainer.wrapper)[0], parameters.values(), allow_unused=True
        )
        active = torch.tensor(
            [g is not None for g in gradients], device=default_device()
        )
        dist.all_reduce(active, op=dist.ReduceOp.MAX)
        reduced = 0
        reduction = trainer._reduction
        with (
            patch.object(dist, "all_reduce", counting_all_reduce),
            reduction.local_step() as row_flags,
        ):
            value, positions = loss(trainer.wrapper)
            value.backward()
            trainer._element_rows.mark(
                row_flags,
                "Default",
                inputs["atype"],
                inputs.get("n_node"),
                positions,
                draws,
                geometries,
            )
            reduction.prepare(value, None)
        with patch.object(dist, "all_reduce", counting_all_reduce):
            overflow, used, mask = reduction.decision()
            assert overflow is None
            reduction.average(
                used, trainer._element_rows.select(mask, device=default_device())
            )
        counts.append(reduced)
        for (name, parameter), gradient, used in zip(
            parameters.items(), gradients, active.tolist(), strict=True
        ):
            if not used:
                assert parameter.grad is None, name
                continue
            whole = torch.zeros_like(parameter, memory_format=torch.contiguous_format)
            if gradient is not None:
                whole.copy_(gradient)
            dist.all_reduce(whole)
            whole.div_(dist.get_world_size())
            assert parameter.grad is not None, name
            # GPU accumulation order can change small nonzero entries. Unused
            # rows must be exactly zero, including H after its last active step.
            error = (parameter.grad - whole).abs()
            tolerance = torch.where(whole == 0, 0.0, 1e-4 * whole.abs().max())
            assert torch.all(error <= tolerance), name
    return {
        "reduced": counts,
        "whole": sum(parameter.numel() for parameter in parameters.values()),
    }


def test_element_rows_reduce_to_the_whole_average(data: tuple[str, str]) -> None:
    """Reducing rows of the present elements agrees with full all-reduce."""
    for result in run_two_ranks(_worker_experts_gradients, data):
        both, oxygen = result["reduced"]
        assert 0 < oxygen < both < result["whole"]


def test_gated_scalar_readout(data: tuple[str, str]) -> None:
    """A gated final DPA4 block supports consecutive scalar updates."""
    model = dpa4_model_config()
    model["descriptor"].update(
        lmax=2,
        n_blocks=1,
        mixing_layers=2,
        so3_readout="none",
        ffn_so3_grid=False,
        s2_activation=[False, False],
        sandwich_norm=[False, True, True, False],
        random_gamma=False,
    )
    config = _make_config(*data, numb_steps=2, model=model)
    _check_updates(config)


def _worker_inconsistent_schedule(rank: int, data: str) -> None:
    """Reject conflicting thresholds before drawing a synchronized task."""
    config = _make_multitask_config(_descriptor_se_e2_a, data, 2)
    p = 0.1 if rank else 0.9
    config["training"]["model_prob"] = {"model_1": p, "model_2": 1 - p}
    with (
        patch.object(Trainer, "_prepare_outputs") as prepare,
        pytest.raises(ValueError, match="task_probabilities"),
        closing(_trainer(config)),
    ):
        pytest.fail("Training accepted incompatible sampling schedules.")
    prepare.assert_not_called()
    config["training"]["seed"] = None if rank else 19
    with pytest.raises(ValueError, match="seed"), closing(_trainer(config)):
        pytest.fail("Training accepted incompatible task seeds.")
    config["training"]["seed"] = 19
    if rank:
        del config["training"]["model_prob"]
        config["training"]["model_prob_policy"] = "epoch_length"
    with (
        pytest.raises(ValueError, match="model_prob_policy"),
        closing(_trainer(config)),
    ):
        pytest.fail("Training entered an inconsistent epoch-length broadcast.")
    dist.barrier()


def test_inconsistent_schedule(data: tuple[str, str], tmp_path: Path) -> None:
    spawn_two_ranks(
        _worker_inconsistent_schedule,
        tmp_path,
        data[0],
        device=default_device().type,
        timeout=30,
    )
