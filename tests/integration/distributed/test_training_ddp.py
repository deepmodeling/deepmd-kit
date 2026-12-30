# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-rank training, gradient reduction and checkpoint transfer on NCCL or Gloo."""

from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from tempfile import (
    TemporaryDirectory,
)
from typing import (
    Any,
)
from unittest.mock import (
    patch,
)

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepmd.dpmodel.model.expert_merge import (
    branch_local_parameters,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.run import (
    Trainer,
)
from deepmd.train.workflow import (
    get_trainer,
    resolve_training,
)

from ...cases.paths import (
    REFERENCE,
    WATER_DATA,
)
from ...cases.training.config import (
    _create_small_system,
    _make_config,
)
from ...cases.training.lmdb_training import (
    _create_test_lmdb,
)
from ...cases.training.multitask import (
    _descriptor_se_e2_a,
    _make_multitask_config,
)
from ...python.execution.programs.compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)
from .ddp_launcher import (
    launch_worker,
)

pytestmark = pytest.mark.skipif(
    DEVICE.type == "cuda" and torch.cuda.device_count() < 2,
    reason="NCCL DDP tests require at least two GPUs",
)


def _run_two_ranks(
    worker: Callable[..., dict], *args: Any, shared: bool = False
) -> tuple[dict, dict]:
    """Collect CPU snapshots before releasing the workers' output directory."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        mp.spawn(
            launch_worker,
            args=(worker.__module__, worker.__name__, root, DEVICE.type, shared, args),
            nprocs=2,
        )
        return (
            torch.load(root / "0.pt", weights_only=True),
            torch.load(root / "1.pt", weights_only=True),
        )


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Seven training frames expose rounding at the end of a two-rank epoch."""
    root = tmp_path_factory.mktemp("ddp_data")
    training, validation = str(root / "train"), str(root / "validation")
    _create_small_system(training, nframes=7)
    _create_small_system(validation, nframes=2)
    return training, validation


def _trainer(
    config: dict, source: TrainingSource | None = None, branch: str = ""
) -> Trainer:
    config, shared, rules = resolve_training(config, source, model_branch=branch)
    trainer = get_trainer(
        config, source=source, shared_links=shared, finetune_links=rules
    )
    assert next(trainer._unwrapped.parameters()).device == DEVICE
    return trainer


def _training_weights(rank: int, trainer: Trainer) -> dict[str, torch.Tensor]:
    """Only the chief writes the learning curve and checkpoints."""
    assert Path("lcurve.out").is_file() == (rank == 0)
    assert any(Path.cwd().glob("*.pt")) == (rank == 0)
    return {name: p.detach().cpu() for name, p in trainer._unwrapped.named_parameters()}


def _worker_epoch_schedule(rank: int, data: tuple[str, str]) -> dict:
    # Different batch sizes create genuinely different local epoch lengths.
    # Every rank must use the chief's schedule to avoid mismatched collectives.
    config = _make_config(*data)
    del config["training"]["numb_steps"]
    config["training"]["numb_epoch"] = 1.0
    config["training"]["training_data"]["batch_size"] = 1 + rank
    trainer = _trainer(config)
    try:
        return {"local": trainer._epoch_length("Default"), "steps": trainer.num_steps}
    finally:
        trainer._close_data_systems()


def test_ranks_share_the_chief_epoch_length(data: tuple[str, str]) -> None:
    first, second = _run_two_ranks(_worker_epoch_schedule, data)
    assert first["local"] == 4
    assert second["local"] != first["local"]
    assert first["steps"] == second["steps"] == 4


def _worker_filtered_train(rank: int) -> dict:
    config = _make_config(WATER_DATA, WATER_DATA, numb_steps=4)
    training = config["training"]
    # Only about a quarter of the water frames have no pair closer than 0.92 Å.
    training["training_data"].update(batch_size=2, min_pair_dist=0.92)
    training["seed"] += rank
    trainer = _trainer(config)
    sizes = []
    fetch = trainer.get_data

    def counting_fetch(*args: Any, **kwargs: Any) -> Any:
        batch = fetch(*args, **kwargs)
        if kwargs.get("is_train", True):
            kept = batch.labels["pair_margin"].reshape(-1)
            assert (kept >= 1.0).all()
            sizes.append(kept.numel())
        return batch

    trainer.get_data = counting_fetch
    trainer.run()
    return {"sizes": sizes, "weights": _training_weights(rank, trainer)}


def test_filtered_ranks_stay_in_lockstep() -> None:
    first, second = _run_two_ranks(_worker_filtered_train)
    assert min(len(first["sizes"]), len(second["sizes"])) >= 4
    assert min(first["sizes"] + second["sizes"]) == 1
    torch.testing.assert_close(first["weights"], second["weights"])


def _worker_train(rank: int, config: dict) -> dict:
    """Record reduced gradients and task choices at the optimizer boundary."""
    trainer = _trainer(config)
    gradients = []

    def record_gradients(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        gradients.append(
            {
                name: p.grad.detach().cpu().clone()
                for name, p in trainer._unwrapped.named_parameters()
                if p.grad is not None
            }
        )

    with (
        trainer.optimizer.register_step_pre_hook(record_gradients),
        patch.object(trainer, "train_step", wraps=trainer.train_step) as steps,
    ):
        trainer.run()
    if trainer.enable_compile:
        for task in trainer.tasks.values():
            assert task.executor._graphs
    return {
        "weights": _training_weights(rank, trainer),
        "gradients": gradients,
        "tasks": [call.args[0].key for call in steps.call_args_list],
    }


def _check_updates(config: dict) -> tuple[list[str], list[str]]:
    first, second = _run_two_ranks(_worker_train, config)
    torch.testing.assert_close(first["weights"], second["weights"])
    assert len(first["gradients"]) == config["training"]["numb_steps"]
    assert all(first["gradients"])
    torch.testing.assert_close(first["gradients"], second["gradients"], atol=0, rtol=0)
    return first["tasks"], second["tasks"]


def test_ddp_multitask_gradient(data: tuple[str, str]) -> None:
    config = _make_multitask_config(_descriptor_se_e2_a, data[0], 2)
    first, second = _check_updates(config)
    assert first == second
    assert set(first) == {"model_1", "model_2"}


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


@REQUIRES_SUPPORTED_COMPILE
def test_ddp_compile_single_task(data: tuple[str, str]) -> None:
    config = _make_config(*data, numb_steps=2)
    config["training"]["enable_compile"] = True
    _check_updates(config)


@REQUIRES_SUPPORTED_COMPILE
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
) -> dict[str, torch.Tensor]:
    """Run a backward pass without an optimizer update."""
    trainer.wrapper.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    loss, _, _ = trainer.wrapper(
        **inputs, cur_lr=trainer.scheduler.get_last_lr()[0], label=labels
    )
    loss.backward()
    return {
        name: p.grad.detach().cpu().clone()
        for name, p in trainer._unwrapped.named_parameters()
        if p.grad is not None
    }


def _gradient_config(data: tuple[str, str]) -> dict:
    config = _make_config(*data, numb_steps=1)
    for key in ("descriptor", "fitting_net"):
        config["model"][key]["precision"] = "float64"
    return config


def _worker_gradients(rank: int, data: tuple[str, str]) -> dict:
    """Retain each rank's local batch for independent single-process replay."""
    trainer = _trainer(_gradient_config(data))
    inputs, labels = trainer.get_data(is_train=True)
    return {
        "grads": _backward(trainer, inputs, labels),
        "inputs": {key: value.detach().cpu() for key, value in inputs.items()},
        "labels": {key: torch.as_tensor(value).cpu() for key, value in labels.items()},
        "initial": _state(trainer),
    }


def test_ddp_gradient_equals_average(
    data: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _run_two_ranks(_worker_gradients, data)
    assert not torch.equal(first["inputs"]["coord"], second["inputs"]["coord"])
    torch.testing.assert_close(first["grads"], second["grads"], atol=0, rtol=0)
    monkeypatch.chdir(tmp_path)
    trainer = _trainer(_gradient_config(data))
    state = trainer._unwrapped.state_dict()
    state.update(first["initial"])
    trainer._unwrapped.load_state_dict(state)
    local = []
    for rank in (first, second):
        inputs = {key: value.to(DEVICE) for key, value in rank["inputs"].items()}
        labels = {key: value.to(DEVICE) for key, value in rank["labels"].items()}
        local.append(_backward(trainer, inputs, labels))
    assert local[0] and local[0].keys() == local[1].keys()
    expected = {key: (local[0][key] + local[1][key]) / 2 for key in local[0]}
    torch.testing.assert_close(first["grads"], expected, atol=1e-10, rtol=1e-10)


def _state(trainer: Trainer) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in trainer._unwrapped.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


@pytest.fixture(scope="module")
def pretrained(
    data: tuple[str, str], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Share one immutable single-process checkpoint and its in-memory reference."""
    root = tmp_path_factory.mktemp("pretrained")
    with pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(root)
        trainer = _trainer(_make_config(*data, numb_steps=2))
        trainer.run()
        return root / "model.ckpt-2.pt", _state(trainer)


def _worker_transfer(
    rank: int, config: dict, path: Path, mode: str, branch: str = ""
) -> dict:
    source = TrainingSource.load(**{f"{mode}_model": str(path)})
    trainer = _trainer(config, source, branch)
    initial = _state(trainer)
    start_step = trainer.start_step
    lr = float(trainer.scheduler.get_last_lr()[0])
    trainer.run()
    return {
        "initial": initial,
        "step": start_step,
        "lr": lr,
        "weights": _training_weights(rank, trainer),
    }


@pytest.mark.parametrize("mode", ["init", "restart"])
def test_single_process_checkpoint_under_ddp(
    data: tuple[str, str], pretrained: tuple[Path, dict], mode: str
) -> None:
    path, weights = pretrained
    step = 2 if mode == "restart" else 0
    config = _make_config(*data, numb_steps=step + 1)
    config["learning_rate"].update(decay_steps=1, decay_rate=0.5)
    first, second = _run_two_ranks(_worker_transfer, config, path, mode)
    for rank in (first, second):
        assert rank["step"] == step
        assert rank["lr"] == pytest.approx(1e-3 * 0.5**step, abs=1e-10)
        torch.testing.assert_close(rank["initial"], weights)
    torch.testing.assert_close(first["weights"], second["weights"])


@pytest.mark.parametrize("branch", ["", "RANDOM"], ids=["inherit", "random"])
def test_ddp_finetune(
    data: tuple[str, str], pretrained: tuple[Path, dict], branch: str
) -> None:
    path, weights = pretrained
    first, second = _run_two_ranks(
        _worker_transfer, _make_config(*data, numb_steps=1), path, "finetune", branch
    )
    initial = first["initial"]
    torch.testing.assert_close(initial, second["initial"])
    torch.testing.assert_close(first["weights"], second["weights"])
    descriptor = {name for name in weights if ".descriptor." in name}
    fitting = {name for name in weights if ".fitting" in name}
    assert descriptor and fitting
    inherited = descriptor if branch else descriptor | fitting
    for name in inherited:
        torch.testing.assert_close(initial[name], weights[name])
    if branch:
        assert any(
            not torch.equal(initial[name], weights[name])
            for name in fitting
            if "bias_atom_e" not in name and initial[name].is_floating_point()
        )


def test_ddp_multitask_finetune(
    data: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding a species preserves shared rows and distributes the new statistics."""
    monkeypatch.chdir(tmp_path)
    descriptor = {
        "type": "dpa1",
        "sel": 12,
        "rcut_smth": 0.5,
        "rcut": 3.0,
        "neuron": [4, 8],
        "axis_neuron": 4,
        "attn": 4,
        "attn_layer": 1,
        "attn_dotr": True,
        "seed": 1,
    }
    config = _make_multitask_config(descriptor, data[0], 2)
    trainer = _trainer(config)
    trainer.run()
    previous = _state(trainer)
    path = tmp_path / "model.ckpt-2.pt"

    # One frame makes the target statistics independent of the sampler.
    target = tmp_path / "target"
    _create_small_system(str(target), nframes=1)
    (target / "type_map.raw").write_text("O\nH\nB\n")
    (target / "type.raw").write_text("0 0 1 1 2 2\n")
    config = _make_multitask_config(descriptor, str(target), 1)
    config["model"]["shared_dict"]["my_type_map"].append("B")
    heads = config["model"]["model_dict"]
    training = config["training"]
    for name in ("model_3", "model_4"):
        heads[name] = deepcopy(heads["model_2"])
        config["loss_dict"][name] = deepcopy(config["loss_dict"]["model_2"])
        training["data_dict"][name] = deepcopy(training["data_dict"]["model_2"])
        training["data_dict"][name]["stat_file"] = f"./stat_files/{name}"
    training["model_prob"] = dict.fromkeys(heads, 0.25)
    # The first task resumes. Two tasks select the same source head. The
    # fourth task inherits only the shared descriptor and starts a new fitting.
    for name in ("model_2", "model_3"):
        heads[name]["finetune_head"] = "model_2"

    first, second = _run_two_ranks(_worker_transfer, config, path, "finetune")
    initial = first["initial"]
    torch.testing.assert_close(initial, second["initial"])
    torch.testing.assert_close(first["weights"], second["weights"])

    # A direct calibration on the target frame supplies the new element's
    # row independently of the distributed transfer and the shared descriptor.
    single = _make_config(str(target), str(target), numb_steps=1)
    single["model"].update(type_map=["O", "H", "B"], descriptor=descriptor)
    calibrated = _trainer(single)
    target_state = _state(calibrated)
    calibrated._close_data_systems()
    checked = set()
    for name, value in initial.items():
        if "type_embedding" in name:
            continue
        field = name.rsplit(".", 1)[-1]
        target_value = target_state["model.Default." + name.split(".", 2)[2]]
        if field in {"type_mask", "_min_nbor_dist"}:
            # Masks follow the target types and distances follow the target frames.
            torch.testing.assert_close(value, target_value, msg=name)
            checked.add(field)
            continue
        if "model_4." in name and ".descriptor." not in name:
            continue
        if "model_1." not in name and name.endswith(("out_bias", "out_std")):
            continue
        key = name.replace("model_3.", "model_2.")
        old = previous[key.replace("model_4.", "model_1.")]
        if field in {"mean", "stddev"}:
            torch.testing.assert_close(value[2], target_value[2])
            checked.add(field)
        if old.shape != value.shape:
            axis = 1 if field in {"out_bias", "out_std"} else 0
            assert old.shape[axis] == 2 and value.shape[axis] == 3, name
            value = value.narrow(axis, 0, 2)
        torch.testing.assert_close(value, old, msg=name)
    assert checked == {"mean", "stddev", "type_mask", "_min_nbor_dist"}


def _tensor_shapes(state: dict) -> dict[str, list[int]]:
    return {
        key: list(value.shape)
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _check_positional_restart(config: dict[str, Any], checkpoint: str) -> None:
    """Restore a replicated optimizer's integer slots into the sharded tensors."""
    source = TrainingSource.load(restart_model=checkpoint)
    assert source is not None
    saved = source.run_state["optimizer"]
    group = saved["param_groups"][0]
    names = group["params"]
    group["params"] = list(range(len(names)))
    saved["state"] = {
        index: saved["state"][name]
        for index, name in enumerate(names)
        if name in saved["state"]
    }
    resumed = get_trainer(config, source=source)
    try:
        for index, parameter in enumerate(resumed.wrapper.parameters()):
            if index not in saved["state"]:
                assert parameter not in resumed.optimizer.state
                continue
            actual = resumed.optimizer.state[parameter]
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    actual[key].full_tensor().cpu(),
                    saved["state"][index][key],
                    rtol=0,
                    atol=0,
                )
    finally:
        resumed._close_data_systems()


def _worker_zero_stage(rank: int, data: tuple[str, str], stage: int) -> dict:
    """Restore the chief's consolidated checkpoint on every rank."""

    def make_config(steps: int) -> dict:
        config = _make_config(*data, numb_steps=steps)
        config["training"].update(zero_stage=stage, gradient_max_norm=5.0)
        return resolve_training(config)[0]

    trainer = get_trainer(make_config(2))
    assert next(trainer.wrapper.parameters()).device == DEVICE
    trainer.run()
    dist.barrier()
    checkpoint = "model.ckpt-2.pt"
    if stage == 2:
        _check_positional_restart(make_config(3), checkpoint)
    resumed = get_trainer(make_config(3), restart_model=checkpoint)
    assert resumed.start_step == 2
    assert resumed._local_optimizer.state
    resumed.run()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    return _tensor_shapes(state)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_sharded_checkpoint_restores_whole_model(
    data: tuple[str, str], pretrained: tuple[Path, dict], stage: int
) -> None:
    _, unsharded = pretrained
    first, second = _run_two_ranks(_worker_zero_stage, data, stage, shared=True)
    assert first == second == _tensor_shapes(unsharded)


def _worker_zero_stage_muon(rank: int, data: Path) -> dict:
    """Checkpoint a ZeRO-1 run with HybridMuon parameter roles."""
    config = _make_config(str(data), numb_steps=2)
    config["training"]["zero_stage"] = 1
    config["training"]["training_data"]["systems"] = str(data)
    config["training"].pop("validation_data")
    config["optimizer"] = {"type": "HybridMuon"}
    config = resolve_training(config)[0]
    trainer = get_trainer(deepcopy(config))
    assert next(trainer.wrapper.parameters()).device == DEVICE
    trainer.on_train_begin()
    if DEVICE.type == "cuda":
        assert trainer.wrapper.gradient_as_bucket_view
        assert trainer.optimizer.parameters_as_bucket_view
        assert trainer._prefetch is not None
        trainer._prefetch.submit()
    trainer.train_step(trainer.tasks["Default"], 0)
    trainer.save_checkpoint(1)
    if trainer._prefetch is not None:
        trainer._prefetch.close()
    dist.barrier()
    path = "model.ckpt-1.pt"
    resumed = get_trainer(config, restart_model=path)
    # Identical next gradients isolate optimizer restoration from the sampler.
    for run in (trainer, resumed):
        for param in run.wrapper.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        run.optimizer.step()
    for a, b in zip(
        trainer.wrapper.parameters(), resumed.wrapper.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    groups = torch.load(path, map_location="cpu", weights_only=True)["optimizer"][
        "param_groups"
    ]
    for group in groups:
        assert not {"named_parameters", "roles"}.intersection(group)
    return {
        "tensor_keys": sorted(
            key
            for group in groups
            for key, value in group.items()
            if _holds_tensor(value)
        )
    }


def _holds_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    return False


def test_zero_stage_1_keeps_weights_out_of_optimizer_state(tmp_path: Path) -> None:
    data = tmp_path / "train.lmdb"
    _create_test_lmdb(str(data), nframes=8, natoms=6)
    for rank in _run_two_ranks(_worker_zero_stage_muon, data, shared=True):
        assert rank["tensor_keys"] == [
            "beta1_pow_device",
            "beta2_pow_device",
            "lr_device",
        ]


def _experts_config(data: tuple[str, str], multi_task: bool) -> dict:
    """The router uses element weights on every frame."""
    descriptor = {
        "sel": 40,
        "seed": 1,
        "use_amp": False,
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
    trainer.run()
    local = [
        parameter
        for task in trainer.tasks.values()
        for parameter in branch_local_parameters(task.model)
    ]
    assert len(set(local)) == len(local)
    if trainer.enable_compile:
        assert trainer.tasks["Default"].executor._graphs
    return _training_weights(rank, trainer)


def _check_experts(config: dict) -> None:
    weights, other = _run_two_ranks(_worker_experts_train, config)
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


@REQUIRES_SUPPORTED_COMPILE
def test_ddp_experts_compiled(data: tuple[str, str]) -> None:
    config = _experts_config(data, multi_task=False)
    config["training"]["enable_compile"] = True
    _check_experts(config)


def _worker_experts_gradients(rank: int, data: tuple[str, str]) -> dict:
    config = _experts_config(data, multi_task=False)
    config["model"]["type_map"] = ["O", "H", "B", "C"]
    trainer = _trainer(config)
    inputs, labels = trainer.get_data(is_train=True)
    # Only rank zero sees H. Neither rank sees B or C.
    if rank == 1:
        inputs["atype"] = torch.zeros_like(inputs["atype"])
    parameters = [p for p in trainer.wrapper.parameters() if p.requires_grad]

    def loss(module: torch.nn.Module) -> torch.Tensor:
        torch.manual_seed(rank)
        value, _, _ = module(**inputs, cur_lr=1e-3, label=labels, task_key="Default")
        return value

    expected = []
    gradients = torch.autograd.grad(
        loss(trainer._unwrapped), parameters, allow_unused=True
    )
    for parameter, gradient in zip(parameters, gradients, strict=True):
        whole = torch.zeros_like(parameter, memory_format=torch.contiguous_format)
        if gradient is not None:
            whole.copy_(gradient)
        dist.all_reduce(whole)
        expected.append(whole / dist.get_world_size())

    reduced = 0
    all_reduce = dist.all_reduce

    def counting_all_reduce(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal reduced
        reduced += tensor.numel()
        return all_reduce(tensor, *args, **kwargs)

    trainer._element_rows.observe(inputs["atype"])
    with patch.object(dist, "all_reduce", counting_all_reduce):
        loss(trainer.wrapper).backward()
    errors = [
        float((parameter.grad - whole).abs().max() / whole.abs().max())
        for parameter, whole in zip(parameters, expected, strict=True)
        if bool(whole.any())
    ]
    return {
        "error": max(errors),
        "reduced": reduced,
        "whole": sum(parameter.numel() for parameter in parameters),
    }


def test_element_rows_reduce_to_the_whole_average(data: tuple[str, str]) -> None:
    """Reducing rows of the present elements agrees with full all-reduce."""
    for result in _run_two_ranks(_worker_experts_gradients, data):
        assert result["error"] < 1e-4
        assert 0 < result["reduced"] < result["whole"]
