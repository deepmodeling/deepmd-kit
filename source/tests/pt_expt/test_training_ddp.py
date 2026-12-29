# SPDX-License-Identifier: LGPL-3.0-or-later
"""Two-rank training, gradient reduction and checkpoint transfer on NCCL or Gloo."""

import copy
import os
import shutil
import socket
import tempfile
import time
import unittest
from copy import (
    deepcopy,
)
from datetime import (
    timedelta,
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
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepmd.config.compat import (
    update_deepmd_input,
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
from deepmd.pt_expt.train.training import (
    Trainer,
)
from deepmd.utils.argcheck import (
    normalize,
)

from .compile_utils import (
    REQUIRES_SUPPORTED_COMPILE,
)
from .ddp_launcher import (
    launch_worker,
)
from .test_multitask import (
    _PT_DATA,
    _descriptor_se_e2_a,
    _make_multitask_config,
)

EXAMPLE_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "..",
    "examples",
    "water",
)

# Auto-detect DDP backend based on device availability.
_DDP_BACKEND = "nccl" if torch.cuda.is_available() else "gloo"

# Epoch length reported by rank 0 when the ranks are made to disagree.
_DRIFTED_EPOCH_LENGTH = 40

# NCCL requires at least 2 GPUs for multi-rank tests.
if _DDP_BACKEND == "nccl" and torch.cuda.device_count() < 2:
    raise unittest.SkipTest("NCCL DDP tests require at least 2 GPUs")


def _find_free_port():
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_config(data_dir: str, numb_steps: int = 2) -> dict:
    """Build a minimal single-task config."""
    return {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [6, 12],
                "rcut_smth": 0.50,
                "rcut": 3.00,
                "neuron": [8, 16],
                "resnet_dt": False,
                "axis_neuron": 4,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [16, 16],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [data_dir],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [data_dir],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }


def _make_dpa1_config(data_dir: str, numb_steps: int = 2) -> dict:
    """Build a minimal DPA1 config (mixed_types) for finetune new-type tests."""
    return {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa1",
                "sel": 12,
                "rcut_smth": 0.50,
                "rcut": 3.00,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 4,
                "attn_layer": 1,
                "attn_dotr": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [8, 8],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [data_dir],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [data_dir],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }


def _subsample_data(src_dir: str, dst_dir: str, nframes: int = 2) -> None:
    """Copy a data system, keeping only the first *nframes* frames."""
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    set_dir = os.path.join(dst_dir, "set.000")
    for name in os.listdir(set_dir):
        if name.endswith(".npy"):
            arr = np.load(os.path.join(set_dir, name))
            np.save(os.path.join(set_dir, name), arr[:nframes])


# ---------------------------------------------------------------------------
# Worker functions for mp.spawn
# ---------------------------------------------------------------------------


def _run_two_ranks(worker: str, *args: Any) -> tuple[dict, dict]:
    """Collect both workers' results before releasing their shared storage."""
    with mp.Manager() as manager:
        results = manager.dict()
        mp.spawn(
            launch_worker,
            args=(worker, 2, _find_free_port(), *args, results),
            nprocs=2,
            join=True,
        )
        return results[0], results[1]


def _training_weights(rank: int, trainer: Trainer) -> dict[str, torch.Tensor]:
    """Only the chief writes the learning curve and checkpoints."""
    assert Path("lcurve.out").is_file() == (rank == 0)
    assert any(Path.cwd().glob("*.pt")) == (rank == 0)
    return {
        name: p.detach().cpu().clone()
        for name, p in trainer._unwrapped.named_parameters()
    }


def _worker_filtered_train(rank, world_size, port, data_dir, result_dict):
    """Worker: DDP training whose ranks drop different too-close frames."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_filter_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_config(data_dir, numb_steps=4)
            # About a quarter of the water frames keep every pair 0.92 Å
            # apart, so most batches shrink and some are replaced outright.
            config["training"]["training_data"]["batch_size"] = 2
            config["training"]["training_data"]["min_pair_dist"] = 0.92
            config["training"]["seed"] = 10 + rank
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)
            trainer = get_trainer(config)
            sizes = []
            fetch = trainer.get_data

            def counting_fetch(*args, **kwargs):
                batch = fetch(*args, **kwargs)
                if kwargs.get("is_train", True):
                    kept = batch[1]["pair_margin"].reshape(-1)
                    # The field is a margin against the frame's own pair
                    # thresholds, so every surviving frame reaches one; a
                    # frame that slipped through unfiltered would not.
                    assert bool((kept >= 1.0).all())
                    sizes.append(int(kept.numel()))
                return batch

            trainer.get_data = counting_fetch
            trainer.run()
            result_dict[rank] = {
                "sizes": sizes,
                "weights": _training_weights(rank, trainer),
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _worker_train(
    rank: int, world_size: int, port: int, config: dict, result_dict: dict
) -> None:
    """Record the reduced gradients and task choices at the optimizer boundary."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    previous = os.getcwd()
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_rank{rank}_")
        os.chdir(tmpdir)
        try:
            shared_links = None
            multi_task = "model_dict" in config["model"]
            if multi_task:
                config["model"], shared_links = preprocess_shared_params(
                    config["model"]
                )
            config = normalize(
                update_deepmd_input(config, warning=False), multi_task=multi_task
            )
            trainer = get_trainer(config, shared_links=shared_links)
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
            if config["training"].get("enable_compile"):
                for key in trainer.models:
                    assert trainer._unwrapped.executors[key]._graphs
            result_dict[rank] = {
                "weights": _training_weights(rank, trainer),
                "gradients": gradients,
                "tasks": [call.args[0].key for call in steps.call_args_list],
            }
        finally:
            os.chdir(previous)
            shutil.rmtree(tmpdir)
    finally:
        dist.destroy_process_group()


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


def _worker_cuda_graph(rank: int, port: int, data_dir: str, compiled: bool) -> None:
    """Compare replay and eager on identical batches with a rank-local tail."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=2)
    try:
        config = _make_config(data_dir, numb_steps=18)
        config["model"]["descriptor"] = {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float32",
            "use_amp": False,
            "seed": 1,
        }
        config["model"]["fitting_net"]["precision"] = "float32"
        config["training"]["training_data"]["batch_size"] = 2
        config["training"]["disp_avg"] = False
        config["loss"].update(start_pref_f=1.0, limit_pref_f=1.0)
        if compiled:
            config["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
        config = normalize(update_deepmd_input(config, warning=False))
        eager = get_trainer(deepcopy(config))
        config["training"].update(enable_cuda_graph=True, enable_compile=compiled)
        trainer = get_trainer(deepcopy(config))
        try:
            graph = trainer.graph_policy
            assert graph is not None, dist.get_backend_config()
            trainer.model.load_state_dict(eager.model.state_dict())
            trainer._precompile_outside_collectives()
            snapshots = []
            for step in range(18):
                batch = eager.get_data()
                if step < 14 or rank == 1:
                    for fields in batch:
                        for key, value in fields.items():
                            if torch.is_tensor(value) and value.ndim:
                                fields[key] = value[:1]
                for run in (eager, trainer):
                    task = run.select_task(run.training_tasks)
                    with patch.object(run, "get_data", return_value=batch):
                        result = run.train_step(task, step)
                        assert result.step_applied
                metric = result.train_results["rmse"]
                snapshots.append((metric, metric.clone()))
                for p, q in zip(
                    eager.model.parameters(), trainer.model.parameters(), strict=True
                ):
                    torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)
                    torch.testing.assert_close(p.grad, q.grad, rtol=2e-3, atol=1e-4)
            assert graph.hits >= 2
            for metric, value in snapshots:
                torch.testing.assert_close(metric, value, atol=0, rtol=0)
        finally:
            eager._close_data_systems()
            trainer._close_data_systems()
        if not compiled:
            # DDP must discover the unused output bias on every force-only step.
            config["loss"].update(start_pref_e=0.0, limit_pref_e=0.0)
            fallback = get_trainer(config)
            try:
                assert fallback.wrapper.find_unused_parameters
                assert fallback.graph_policy is None
                task = fallback.select_task(fallback.training_tasks)
                assert fallback.train_step(task, 0).step_applied
            finally:
                fallback._close_data_systems()
    finally:
        dist.destroy_process_group()


def _worker_joint_recompile(rank: int, port: int) -> None:
    """One rank specializes twice under an unchanged gradient signature."""
    from deepmd.pt_expt.train.graph_gradients import (
        GraphGradients,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if _DDP_BACKEND == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=2)
    try:
        joint = GraphGradients.__new__(GraphGradients)
        joint.world_size = 2
        param = torch.nn.Parameter(torch.ones((), device=DEVICE))
        joint.params = (param,)
        joint.compiled = {}
        joint.checked = set()
        compiled = []
        events = []
        reduce = dist.all_reduce

        def backend(module, inputs):
            compiled.append(module)
            return module.forward

        @torch.compile(backend=backend, dynamic=False, fullgraph=True)
        def trace(values, rate):
            grad = values["edges"].sum() * rate
            return grad * param, {}, (grad,)

        def local(values, rate):
            result = trace(values, rate)
            events.append(time.monotonic_ns())
            return result

        def collective(*args, **kwargs):
            events.append(time.monotonic_ns())
            return reduce(*args, **kwargs)

        with (
            patch.object(joint, "_compile", return_value=local),
            patch.object(dist, "all_reduce", side_effect=collective),
        ):
            for n in (16, 16 + 8 * rank):
                events.clear()
                joint({"edges": torch.ones(n, device=DEVICE)}, param.detach(), (2,))
        assert len(compiled) == rank + 1 and len(joint.compiled) == 1
        assert len(events) == 2  # signature already checked, one flat reduction
        assert param.grad.item() == 20
        times = [None, None]
        dist.all_gather_object(times, events)
        assert max(t[0] for t in times) <= min(t[1] for t in times), times
    finally:
        dist.destroy_process_group()


def _worker_gradient_slots(rank: int, port: int) -> None:
    """Check positions even when the ranks pack the same number of values."""
    from deepmd.pt_expt.train.graph_gradients import (
        GraphGradients,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if _DDP_BACKEND == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=2)
    try:
        joint = GraphGradients.__new__(GraphGradients)
        joint.world_size = 2
        value = torch.tensor(2.0 + 4.0 * rank, device=DEVICE)
        joint.params = (value, value)
        joint.checked = set()
        case = unittest.TestCase()
        mismatch = (value, None) if rank == 0 else (None, value)
        with case.assertRaisesRegex(RuntimeError, "gradient slots differ"):
            joint._reduce(mismatch, (0,))
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            for _ in range(2):
                first, second = joint._reduce((value, None), (1,))
                case.assertEqual(first.item(), 4.0)
                case.assertIsNone(second)
            case.assertEqual(reduce.call_count, 3)
        first, second = joint._reduce((value, 2 * value), (2,))
        case.assertEqual(first.item(), 4.0)
        case.assertEqual(second.item(), 8.0)
    finally:
        dist.destroy_process_group()


def _worker_gradient_test(
    rank: int, world_size: int, port: int, data_dir: str, result_dict: dict
) -> None:
    """Return the reduced gradients and each rank's local batch for replay."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_grad_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_config(data_dir, numb_steps=1)
            config["model"]["descriptor"]["precision"] = "float64"
            config["model"]["fitting_net"]["precision"] = "float64"
            config = normalize(update_deepmd_input(config, warning=False))
            trainer = get_trainer(config)
            inputs, labels = trainer.get_data(is_train=True)
            result_dict[rank] = {
                "grads": _backward(trainer, inputs, labels),
                "inputs": {key: value.detach().cpu() for key, value in inputs.items()},
                "labels": {
                    key: torch.as_tensor(value).cpu() for key, value in labels.items()
                },
                "init_state": {
                    k: v.detach().cpu()
                    for k, v in trainer._unwrapped.state_dict().items()
                    if k != "_extra_state"
                },
                "config": config,
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir)
    finally:
        dist.destroy_process_group()


def _worker_check_resume(
    rank, world_size, port, data_dir, ckpt_path, numb_steps, is_restart, result_dict
):
    """Worker: build DDP trainer from checkpoint, capture initial state, then train.

    Parameters
    ----------
    is_restart : bool
        True  → restart_model (continue training, restore optimizer & step).
        False → init_model   (inherit weights, reset step to 0).
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_resume_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_config(data_dir, numb_steps=numb_steps)
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)

            if is_restart:
                trainer = get_trainer(config, restart_model=ckpt_path)
            else:
                trainer = get_trainer(config, init_model=ckpt_path)

            # Capture initial state BEFORE training
            init_weights = {
                name: p.detach().cpu().clone()
                for name, p in trainer._unwrapped.named_parameters()
            }
            start_step = trainer.start_step
            init_lr = trainer.scheduler.get_last_lr()[0]

            trainer.run()

            result_dict[rank] = {
                "init_weights": init_weights,
                "start_step": start_step,
                "init_lr": init_lr,
                "lcurve_exists": os.path.exists("lcurve.out"),
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _worker_finetune(
    rank, world_size, port, ckpt_path, config_dict, model_branch, result_dict
):
    """Worker: DDP finetune from checkpoint.

    Parameters
    ----------
    ckpt_path : str
        Absolute path to pretrained checkpoint (.pt).
    config_dict : dict
        Already normalized config with absolute data paths.
    model_branch : str or None
        ``"RANDOM"`` for random fitting, ``None`` for normal.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_ft_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = deepcopy(config_dict)
            source = TrainingSource.load(finetune_model=ckpt_path)
            config["model"], finetune_links = get_finetune_rules(
                source,
                config["model"],
                model_branch=model_branch or "",
            )

            trainer = get_trainer(
                config,
                source=source,
                finetune_links=finetune_links,
            )

            # Capture state after finetune setup (before training)
            init_state = {
                k: v.detach().cpu().clone()
                for k, v in trainer._unwrapped.state_dict().items()
                if k != "_extra_state"
            }

            trainer.run()

            result_dict[rank] = {
                "init_state": init_state,
                "lcurve_exists": os.path.exists("lcurve.out"),
                "ckpt_files": [f for f in os.listdir(".") if f.endswith(".pt")],
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _worker_epoch_schedule(rank, world_size, port, data_dir, drifted, result_dict):
    """Worker: build a trainer whose run length comes from numb_epoch.

    When *drifted* is set, each rank reports a different local epoch length,
    reproducing the last-bit disagreement that floating-point sampling
    probabilities can produce between ranks.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_epoch_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_config(data_dir)
            del config["training"]["numb_steps"]
            config["training"]["numb_epoch"] = 1.0
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)
            if drifted:
                with patch.object(
                    Trainer,
                    "_epoch_length",
                    lambda self, model_key: _DRIFTED_EPOCH_LENGTH + rank,
                ):
                    num_steps = get_trainer(config).num_steps
            else:
                num_steps = get_trainer(config).num_steps
            result_dict[rank] = {"num_steps": num_steps}
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _unsharded_parameter_shapes(data_dir: str) -> dict[str, list[int]]:
    """Return the tensor shapes a single-process run records.

    They are the yardstick for a sharded run: a checkpoint must describe the
    whole model, never the shard one rank happens to hold.
    """
    config = _make_config(data_dir, numb_steps=1)
    config = update_deepmd_input(config, warning=False)
    config = normalize(config)
    tmpdir = tempfile.mkdtemp(prefix="ddp_zero_reference_")
    old_cwd = os.getcwd()
    try:
        os.chdir(tmpdir)
        state = get_trainer(config)._unwrapped.state_dict()
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return _tensor_shapes(state)


def _tensor_shapes(state: dict) -> dict[str, list[int]]:
    return {
        key: list(value.shape)
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _worker_zero_stage(rank, world_size, port, data_dir, run_dir, stage, result_dict):
    """Worker: train under a ZeRO stage, checkpoint, then restart from it.

    Every rank shares ``run_dir``, as ranks of a real run share a filesystem;
    the checkpoint the chief writes there is what all of them resume from.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    old_cwd = os.getcwd()
    try:
        os.chdir(run_dir)

        def make_config(numb_steps: int) -> dict:
            config = _make_config(data_dir, numb_steps=numb_steps)
            config["training"]["zero_stage"] = stage
            config["training"]["save_freq"] = numb_steps
            # Exercise the clipping strategy and the divergence guard, whose
            # reductions differ once the gradients are sharded.
            config["training"]["gradient_max_norm"] = 5.0
            config = update_deepmd_input(config, warning=False)
            return normalize(config)

        get_trainer(make_config(2)).run()
        dist.barrier()

        ckpt = os.path.join(run_dir, "model.ckpt-2.pt")
        written_here = rank == 0 and os.path.exists(ckpt)
        shapes = (
            _tensor_shapes(torch.load(ckpt, weights_only=True)["model"])
            if rank == 0
            else {}
        )

        resumed = get_trainer(make_config(4), restart_model=ckpt)
        # The momenta the first run accumulated must survive the round trip,
        # whichever way the stage shards the optimizer state. The state is read
        # off the optimizer that performs this rank's update, since a
        # redundancy-sharded one exposes nothing before consolidation.
        restored_optimizer_state = len(resumed._local_optimizer.state)
        resumed.run()

        result_dict[rank] = {
            "written_here": written_here,
            "shapes": shapes,
            "resumed_step": resumed.start_step,
            "restored_optimizer_state": restored_optimizer_state,
        }
    finally:
        os.chdir(old_cwd)
        dist.destroy_process_group()


def _worker_zero_stage_muon(rank, world_size, port, data_dir, run_dir, result_dict):
    """Worker: checkpoint a ZeRO-1 run driven by the name-routed optimizer."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    old_cwd = os.getcwd()
    try:
        os.chdir(run_dir)
        config = _make_config(data_dir)
        config["training"]["zero_stage"] = 1
        config["training"]["training_data"]["systems"] = data_dir
        config["training"].pop("validation_data")
        config["optimizer"] = {"type": "HybridMuon"}
        config = normalize(update_deepmd_input(config, warning=False))
        trainer = get_trainer(deepcopy(config))
        trainer.on_train_begin(trainer.training_tasks)
        if DEVICE.type == "cuda":
            assert trainer.wrapper.gradient_as_bucket_view
            assert trainer.optimizer.parameters_as_bucket_view
            assert trainer._prefetch is not None
            trainer._prefetch.submit()
        task = next(iter(trainer.training_tasks))
        trainer.train_step(task, 0)
        trainer.save_checkpoint(1)
        if trainer._prefetch is not None:
            trainer._prefetch.close()
        dist.barrier()
        path = os.path.join(run_dir, "model.ckpt-1.pt")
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
        if rank != 0:
            result_dict[rank] = {}
            return
        state = torch.load(path, map_location="cpu", weights_only=True)
        result_dict[rank] = {
            "group_keys": sorted(state["optimizer"]["param_groups"][0]),
            "tensor_valued_keys": sorted(
                key
                for group in state["optimizer"]["param_groups"]
                for key, value in group.items()
                if _holds_tensor(value)
            ),
        }
    finally:
        os.chdir(old_cwd)
        dist.destroy_process_group()


def _holds_tensor(value) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    return False


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestDDPZeroStage(unittest.TestCase):
    """Train, checkpoint and restart under each ZeRO stage."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")
        cls.reference = _unsharded_parameter_shapes(cls.data_dir)

    def _assert_round_trip(self, zero_stage: int) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        run_dir = tempfile.mkdtemp(prefix=f"ddp_zero{zero_stage}_")
        try:
            mp.spawn(
                launch_worker,
                args=(
                    "_worker_zero_stage",
                    2,
                    port,
                    self.data_dir,
                    run_dir,
                    zero_stage,
                    result_dict,
                ),
                nprocs=2,
                join=True,
            )
            results = dict(result_dict)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

        self.assertTrue(results[0]["written_here"], "the chief writes the checkpoint")
        # A checkpoint records the whole model, never one rank's shard, so a
        # run at any stage can resume a run at any other.
        self.assertEqual(results[0]["shapes"], self.reference)
        for rank in (0, 1):
            self.assertEqual(results[rank]["resumed_step"], 2)
            self.assertGreater(
                results[rank]["restored_optimizer_state"],
                0,
                "the resumed optimizer should carry the recorded state",
            )

    def test_zero_stage_1_shards_optimizer_state(self) -> None:
        self._assert_round_trip(1)

    def test_zero_stage_2_shards_gradients(self) -> None:
        self._assert_round_trip(2)

    def test_zero_stage_3_shards_parameters(self) -> None:
        self._assert_round_trip(3)

    def test_zero_stage_1_keeps_weights_out_of_the_optimizer_state(self) -> None:
        # A redundancy-sharded optimizer turns every constructor keyword into a
        # param-group default, which the checkpoint then records. Parameter
        # names must therefore reach the name-routed optimizer some other way,
        # or each checkpoint would carry a second copy of the model.
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        from .test_lmdb_training import (
            _create_test_lmdb,
        )

        run_dir = tempfile.mkdtemp(prefix="ddp_zero1_muon_")
        try:
            data = os.path.join(run_dir, "train.lmdb")
            _create_test_lmdb(data, nframes=8, natoms=6)
            mp.spawn(
                launch_worker,
                args=(
                    "_worker_zero_stage_muon",
                    2,
                    port,
                    data,
                    run_dir,
                    result_dict,
                ),
                nprocs=2,
                join=True,
            )
            chief = dict(result_dict)[0]
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

        self.assertNotIn("named_parameters", chief["group_keys"])
        self.assertEqual(
            chief["tensor_valued_keys"],
            ["beta1_pow_device", "beta2_pow_device", "lr_device"],
        )


class TestDDPEpochSchedule(unittest.TestCase):
    """An epoch spans the dataset once across the whole world, not per rank."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")

    def _run(self, drifted: bool) -> dict:
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=(
                "_worker_epoch_schedule",
                2,
                port,
                self.data_dir,
                drifted,
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        return dict(result_dict)

    def test_ranks_share_an_epoch(self) -> None:
        results = self._run(drifted=False)

        # DistributedSampler gives each rank ceil(nframes / 2) samples, and
        # the system is read one frame per batch.
        nframes = np.load(os.path.join(self.data_dir, "set.000", "coord.npy")).shape[0]
        self.assertEqual(results[0]["num_steps"], int(np.ceil(nframes / 2)))
        self.assertEqual(results[1]["num_steps"], results[0]["num_steps"])

    def test_drifting_epoch_lengths_are_pinned_to_rank_zero(self) -> None:
        """Ranks that round differently still agree on the run length.

        A run length that drifts by one step across ranks desynchronizes the
        full-validation start step and deadlocks the mismatched collectives,
        so rank 0's value must win everywhere.
        """
        results = self._run(drifted=True)

        self.assertEqual(results[0]["num_steps"], _DRIFTED_EPOCH_LENGTH)
        self.assertEqual(results[1]["num_steps"], _DRIFTED_EPOCH_LENGTH)


class TestDDPMinPairDistFilter(unittest.TestCase):
    """`min_pair_dist` filters per rank without breaking the DDP lockstep."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")

    def test_ranks_stay_in_lockstep(self) -> None:
        results = _run_two_ranks("_worker_filtered_train", self.data_dir)
        # Every rank contributes a non-empty batch to every step, and the
        # filter is active: at least one batch lost a frame.
        for rank in (0, 1):
            self.assertGreaterEqual(len(results[rank]["sizes"]), 4)
            self.assertTrue(all(size >= 1 for size in results[rank]["sizes"]))
        self.assertLess(
            min(results[0]["sizes"] + results[1]["sizes"]),
            2,
        )
        torch.testing.assert_close(results[0]["weights"], results[1]["weights"])


class TestDDPTraining(unittest.TestCase):
    """Every rank applies the same update, even when the active heads differ."""

    def _train(self, config: dict) -> tuple[list[str], list[str]]:
        first, second = _run_two_ranks("_worker_train", config)
        torch.testing.assert_close(first["weights"], second["weights"])
        self.assertEqual(len(first["gradients"]), config["training"]["numb_steps"])
        self.assertTrue(all(first["gradients"]))
        torch.testing.assert_close(
            first["gradients"], second["gradients"], atol=0, rtol=0
        )
        return first["tasks"], second["tasks"]

    def test_ddp_multitask_gradient(self) -> None:
        config = _make_multitask_config(_descriptor_se_e2_a, numb_steps=2)
        first, second = self._train(config)
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"model_1", "model_2"})

    @REQUIRES_SUPPORTED_COMPILE
    def test_ddp_compile_single_task(self) -> None:
        config = _make_config(os.path.join(EXAMPLE_DIR, "data", "data_0"))
        config["training"]["enable_compile"] = True
        self._train(config)

    @REQUIRES_SUPPORTED_COMPILE
    def test_ddp_compile_multitask(self) -> None:
        config = _make_multitask_config(_descriptor_se_e2_a, numb_steps=2)
        # With this seed each rank visits both heads in a different order.
        config["training"].update(enable_compile=True, task_sampling="independent")
        first, second = self._train(config)
        self.assertNotEqual(first, second)
        for sequence in (first, second):
            self.assertEqual(set(sequence), {"model_1", "model_2"})


class TestDDPGradientAveraging(unittest.TestCase):
    """Core DDP correctness: gradient averaging matches manual computation.

    Each DDP rank processes different data. After all-reduce, all ranks have
    the averaged gradient. We verify:
    1. Both ranks have identical gradients (DDP guarantee)
    2. The DDP gradient equals the average of per-rank single-process gradients
    """

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")

    def test_joint_gradient_slots(self) -> None:
        mp.spawn(
            launch_worker, args=("_worker_gradient_slots", _find_free_port()), nprocs=2
        )

    @REQUIRES_SUPPORTED_COMPILE
    def test_joint_recompile(self) -> None:
        mp.spawn(
            launch_worker, args=("_worker_joint_recompile", _find_free_port()), nprocs=2
        )

    def test_cuda_graph_missing_rank(self) -> None:
        """A worker lost during local compilation cannot strand its peers."""
        from deepmd.pt_expt.train.graph_policy import (
            wait_for_compilation,
        )

        with (
            patch.object(
                dist.distributed_c10d,
                "_get_default_store",
                return_value=dist.HashStore(),
            ),
            self.assertRaises(RuntimeError),
        ):
            wait_for_compilation(2, timeout=timedelta(milliseconds=50))

    @unittest.skipUnless(
        _DDP_BACKEND == "nccl" and torch.version.cuda, "requires NVIDIA CUDA"
    )
    def test_cuda_graph_ddp(self) -> None:
        mp.spawn(
            launch_worker,
            args=("_worker_cuda_graph", _find_free_port(), self.data_dir, False),
            nprocs=2,
        )

    @unittest.skipUnless(
        _DDP_BACKEND == "nccl" and torch.version.cuda, "requires NVIDIA CUDA"
    )
    @REQUIRES_SUPPORTED_COMPILE
    def test_cuda_graph_ddp_force_only_compiled(self) -> None:
        mp.spawn(
            launch_worker,
            args=("_worker_cuda_graph", _find_free_port(), self.data_dir, True),
            nprocs=2,
        )

    def test_ddp_gradient_equals_average(self) -> None:
        first, second = _run_two_ranks("_worker_gradient_test", self.data_dir)
        self.assertFalse(
            torch.equal(first["inputs"]["coord"], second["inputs"]["coord"])
        )
        torch.testing.assert_close(first["grads"], second["grads"], atol=0, rtol=0)

        workdir = tempfile.TemporaryDirectory(prefix="ddp_grad_verify_")
        self.addCleanup(workdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir.name)
        trainer = get_trainer(first["config"])
        state = trainer._unwrapped.state_dict()
        state.update(first["init_state"])
        trainer._unwrapped.load_state_dict(state)
        local = []
        for rank in (first, second):
            inputs = {key: value.to(DEVICE) for key, value in rank["inputs"].items()}
            labels = {key: value.to(DEVICE) for key, value in rank["labels"].items()}
            local.append(_backward(trainer, inputs, labels))

        self.assertTrue(local[0])
        self.assertEqual(local[0].keys(), local[1].keys())
        expected = {key: (local[0][key] + local[1][key]) / 2 for key in local[0]}
        torch.testing.assert_close(first["grads"], expected, atol=1e-10, rtol=1e-10)


class TestDDPRestart(unittest.TestCase):
    """Load one single-process checkpoint under each DDP resume policy."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")

        cls._tmpdir = tempfile.mkdtemp(prefix="ddp_resume_setup_")
        old_cwd = os.getcwd()
        os.chdir(cls._tmpdir)
        try:
            config = _make_config(cls.data_dir, numb_steps=2)
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)
            trainer = get_trainer(config)
            trainer.run()

            cls.ckpt_path = os.path.join(cls._tmpdir, "model.ckpt.pt")
            assert os.path.exists(cls.ckpt_path), "Checkpoint not created"

            # Record phase-1 final weights for comparison
            cls.phase1_weights = {
                name: p.detach().cpu().clone()
                for name, p in trainer.wrapper.named_parameters()
            }
            cls.lr_config = config["learning_rate"].copy()
        finally:
            os.chdir(old_cwd)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def test_ddp_init_model(self) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=(
                "_worker_check_resume",
                2,
                port,
                self.data_dir,
                self.ckpt_path,
                2,  # numb_steps: train 2 fresh steps from step 0
                False,  # is_restart=False → init_model
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        from deepmd.dpmodel.train.learning_rate import (
            LearningRateExp,
        )

        # init_model resets step to 0
        self.assertEqual(r0["start_step"], 0)
        self.assertEqual(r1["start_step"], 0)

        # LR should be lr_schedule(0), i.e. start_lr
        lr_params = self.lr_config.copy()
        lr_params["num_steps"] = 2  # init_model config uses numb_steps=2
        expected_lr = LearningRateExp(**lr_params).value(0)
        self.assertAlmostEqual(r0["init_lr"], expected_lr, places=10)

        # Only rank 0 produces lcurve
        self.assertTrue(r0["lcurve_exists"])
        self.assertFalse(r1["lcurve_exists"])

        # Initial weights (after checkpoint load) must match phase-1 final weights
        for name in self.phase1_weights:
            self.assertIn(name, r0["init_weights"], f"Missing param: {name}")
            torch.testing.assert_close(
                r0["init_weights"][name],
                self.phase1_weights[name],
                msg=f"init_model did not inherit weights correctly: {name}",
            )

        # Initial weights identical across ranks
        for name in r0["init_weights"]:
            torch.testing.assert_close(
                r0["init_weights"][name],
                r1["init_weights"][name],
                msg=f"init_model weights differ across ranks: {name}",
            )

    def test_ddp_restart(self) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=(
                "_worker_check_resume",
                2,
                port,
                self.data_dir,
                self.ckpt_path,
                4,  # numb_steps: continue to step 4
                True,  # is_restart=True → restart_model
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        from deepmd.dpmodel.train.learning_rate import (
            LearningRateExp,
        )

        # restart restores the step counter
        self.assertEqual(r0["start_step"], 2)
        self.assertEqual(r1["start_step"], 2)

        # LR should be lr_schedule(2) with num_steps=4 (the restart config)
        lr_params = self.lr_config.copy()
        lr_params["num_steps"] = 4  # restart config uses numb_steps=4
        lr_sched = LearningRateExp(**lr_params)
        expected_lr = lr_sched.value(2)
        start_lr = lr_sched.value(0)
        self.assertAlmostEqual(r0["init_lr"], expected_lr, places=10)
        # Verify it is NOT equal to start_lr (i.e. the LR actually decayed)
        self.assertNotAlmostEqual(
            r0["init_lr"],
            start_lr,
            places=10,
            msg="restart LR should differ from start_lr",
        )

        # Only rank 0 produces lcurve
        self.assertTrue(r0["lcurve_exists"])
        self.assertFalse(r1["lcurve_exists"])

        # Initial weights (after checkpoint load) must match phase-1 final weights
        for name in self.phase1_weights:
            self.assertIn(name, r0["init_weights"], f"Missing param: {name}")
            torch.testing.assert_close(
                r0["init_weights"][name],
                self.phase1_weights[name],
                msg=f"restart did not load weights correctly: {name}",
            )

        # Initial weights identical across ranks
        for name in r0["init_weights"]:
            torch.testing.assert_close(
                r0["init_weights"][name],
                r1["init_weights"][name],
                msg=f"restart weights differ across ranks: {name}",
            )


# ---------------------------------------------------------------------------
# Finetune + DDP tests
# ---------------------------------------------------------------------------


class TestDDPFinetune(unittest.TestCase):
    """Transfer one trained descriptor with inherited or fresh fitting weights."""

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        cls.data_dir = os.path.join(data_dir, "data_0")

        cls._tmpdir = tempfile.mkdtemp(prefix="ddp_ft_setup_")
        old_cwd = os.getcwd()
        os.chdir(cls._tmpdir)
        try:
            config = _make_config(cls.data_dir, numb_steps=1)
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)
            trainer = get_trainer(config)
            trainer.run()

            cls.ckpt_path = os.path.join(cls._tmpdir, "model.ckpt.pt")
            assert os.path.exists(cls.ckpt_path), "Pretrained checkpoint not created"

            # Save pretrained state for comparison (excluding _extra_state)
            state = torch.load(cls.ckpt_path, map_location="cpu", weights_only=True)
            model_state = state["model"] if "model" in state else state
            cls.pretrained_state = {
                k: v.clone() for k, v in model_state.items() if k != "_extra_state"
            }
        finally:
            os.chdir(old_cwd)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def test_ddp_finetune(self) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()

        config = _make_config(self.data_dir, numb_steps=2)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        mp.spawn(
            launch_worker,
            args=(
                "_worker_finetune",
                2,
                port,
                self.ckpt_path,
                config,
                None,
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        # Only rank 0 writes output
        self.assertTrue(r0["lcurve_exists"], "rank 0 should produce lcurve.out")
        self.assertFalse(r1["lcurve_exists"], "rank 1 should NOT produce lcurve.out")
        self.assertGreater(len(r0["ckpt_files"]), 0, "rank 0 should save checkpoints")
        self.assertEqual(len(r1["ckpt_files"]), 0, "rank 1 should NOT save checkpoints")

        # Descriptor + fitting weights must match pretrained
        for key in self.pretrained_state:
            if key in r0["init_state"] and (".descriptor." in key or ".fitting" in key):
                torch.testing.assert_close(
                    r0["init_state"][key],
                    self.pretrained_state[key],
                    msg=f"Weight should match pretrained: {key}",
                )

        # Init state identical across ranks
        for name in r0["init_state"]:
            torch.testing.assert_close(
                r0["init_state"][name],
                r1["init_state"][name],
                msg=f"Finetune init state differs across ranks: {name}",
            )

    def test_ddp_finetune_random_fitting(self) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()

        config = _make_config(self.data_dir, numb_steps=2)
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        mp.spawn(
            launch_worker,
            args=(
                "_worker_finetune",
                2,
                port,
                self.ckpt_path,
                config,
                "RANDOM",
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        # Descriptor weights must match pretrained
        for key in self.pretrained_state:
            if key in r0["init_state"] and ".descriptor." in key:
                torch.testing.assert_close(
                    r0["init_state"][key],
                    self.pretrained_state[key],
                    msg=f"Descriptor weight should match pretrained: {key}",
                )

        # Fitting weights should NOT match pretrained (random init)
        # bias_atom_e is set by bias adjustment, not random init — skip it
        has_fitting_diff = False
        for key in self.pretrained_state:
            if (
                key in r0["init_state"]
                and ".fitting" in key
                and "bias_atom_e" not in key
                and r0["init_state"][key].is_floating_point()
            ):
                if not torch.equal(r0["init_state"][key], self.pretrained_state[key]):
                    has_fitting_diff = True
        self.assertTrue(
            has_fitting_diff, "Random fitting should produce different weights"
        )

        # Init state identical across ranks
        for name in r0["init_state"]:
            torch.testing.assert_close(
                r0["init_state"][name],
                r1["init_state"][name],
                msg=f"Finetune random fitting state differs across ranks: {name}",
            )


class TestDDPFinetuneNewType(unittest.TestCase):
    """DDP finetune with type_map change (new type).

    Exercises the ``_unwrapped.model["Default"]`` path (line 712) when
    ``finetune_rule.get_has_new_type()`` is True, plus stat recomputation
    and broadcast for the new type.  Uses DPA1 (mixed_types) which supports
    ``change_type_map``.
    """

    @classmethod
    def setUpClass(cls) -> None:
        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        raw_data = os.path.join(data_dir, "data_0")

        # Subsample data for faster DPA1 test
        cls._data_tmpdir = tempfile.mkdtemp(prefix="ddp_ft_nt_data_")
        _subsample_data(raw_data, os.path.join(cls._data_tmpdir, "data_0"))
        cls.data_dir = os.path.join(cls._data_tmpdir, "data_0")

        # Train pretrained DPA1 with type_map=["O", "H"]
        cls._train_tmpdir = tempfile.mkdtemp(prefix="ddp_ft_nt_train_")
        old_cwd = os.getcwd()
        os.chdir(cls._train_tmpdir)
        try:
            config = _make_dpa1_config(cls.data_dir, numb_steps=1)
            config = update_deepmd_input(config, warning=False)
            config = normalize(config)
            trainer = get_trainer(config)
            trainer.run()

            cls.ckpt_path = os.path.join(cls._train_tmpdir, "model.ckpt.pt")
            assert os.path.exists(cls.ckpt_path), (
                "DPA1 pretrained checkpoint not created"
            )
        finally:
            os.chdir(old_cwd)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._data_tmpdir, ignore_errors=True)
        shutil.rmtree(cls._train_tmpdir, ignore_errors=True)

    def test_ddp_finetune_new_type(self) -> None:
        """Finetune DPA1 from ["O","H"] to ["O","H","B"] under DDP."""
        port = _find_free_port()
        result_dict = mp.Manager().dict()

        # Finetune config with new type "B" added
        config = _make_dpa1_config(self.data_dir, numb_steps=2)
        config["model"]["type_map"] = ["O", "H", "B"]
        config = update_deepmd_input(config, warning=False)
        config = normalize(config)

        mp.spawn(
            launch_worker,
            args=(
                "_worker_finetune",
                2,
                port,
                self.ckpt_path,
                config,
                None,
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        # Training completes without error
        self.assertTrue(r0["lcurve_exists"], "rank 0 should produce lcurve.out")
        self.assertFalse(r1["lcurve_exists"], "rank 1 should NOT produce lcurve.out")

        # Init state identical across ranks (stat broadcast worked)
        for name in r0["init_state"]:
            torch.testing.assert_close(
                r0["init_state"][name],
                r1["init_state"][name],
                msg=f"Finetune new_type init state differs across ranks: {name}",
            )


def _make_dpa1_multitask_config(
    data_dir: str, numb_steps: int = 2, type_map: list | None = None
) -> dict:
    """Build a minimal multi-task DPA1 config (mixed_types) for finetune tests."""
    if type_map is None:
        type_map = ["O", "H"]
    descriptor = {
        "type": "dpa1",
        "sel": 12,
        "rcut_smth": 0.50,
        "rcut": 3.00,
        "neuron": [4, 8],
        "axis_neuron": 4,
        "attn": 4,
        "attn_layer": 1,
        "attn_dotr": True,
        "seed": 1,
    }
    fitting = {
        "neuron": [8, 8],
        "resnet_dt": True,
        "seed": 1,
    }
    return {
        "model": {
            "shared_dict": {
                "my_type_map": list(type_map),
                "my_descriptor": deepcopy(descriptor),
            },
            "model_dict": {
                "model_1": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": deepcopy(fitting),
                    "data_stat_nbatch": 1,
                },
                "model_2": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": deepcopy(fitting),
                    "data_stat_nbatch": 1,
                },
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss_dict": {
            "model_1": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
            "model_2": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
        },
        "training": {
            "model_prob": {
                "model_1": 0.5,
                "model_2": 0.5,
            },
            "data_dict": {
                "model_1": {
                    "stat_file": "./stat_files/model_1",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
                "model_2": {
                    "stat_file": "./stat_files/model_2",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }


def _worker_multitask_finetune(
    rank, world_size, port, data_dir, ckpt_path, finetune_config, result_dict
):
    """Worker: DDP multi-task finetune from checkpoint."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_mt_ft_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = deepcopy(finetune_config)
            config["model"], shared_links = preprocess_shared_params(config["model"])
            config = update_deepmd_input(config, warning=False)
            config = normalize(config, multi_task=True)
            source = TrainingSource.load(finetune_model=ckpt_path)
            config["model"], finetune_links = get_finetune_rules(
                source, config["model"]
            )
            trainer = get_trainer(
                config,
                source=source,
                finetune_links=finetune_links,
                shared_links=shared_links,
            )
            # Capture init state before training
            init_state = {
                k: v.detach().cpu().clone()
                for k, v in trainer._unwrapped.state_dict().items()
                if k != "_extra_state"
            }
            trainer.run()
            result_dict[rank] = {
                "init_state": init_state,
                "lcurve_exists": os.path.exists("lcurve.out"),
                "ckpt_files": [f for f in os.listdir(".") if f.endswith(".pt")],
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


_EXPERTS_PRESET = "dpa4.5-nano-v20261111"
_EXPERTS_DESCRIPTOR = {
    "sel": 40,
    "seed": 1,
    "use_amp": False,
    # The router of the descriptor reads the frame charge/spin state.
    "add_chg_spin_ebd": True,
    "default_chg_spin": [0.0, 1.0],
    # Every frame uses the weights of its elements, so the few steps of a
    # test train them.
    "moe": {"n_experts": 3, "mat_prob": 0.0},
}
_EXPERTS_FITTING = {"seed": 1, "moe": {"n_experts": 2, "mat_prob": 0.0}}


def _make_experts_config(
    data_dir: str, multi_task: bool, compiled: bool, zero_stage: int
) -> dict:
    """DPA4.5-Nano with MoE, on the DDP configuration."""
    if multi_task:
        config = _make_multitask_config(_descriptor_se_e2_a, data_dir, numb_steps=4)
        config["model"]["preset"] = _EXPERTS_PRESET
        config["model"]["shared_dict"].update(
            my_descriptor=copy.deepcopy(_EXPERTS_DESCRIPTOR),
            my_fitting=copy.deepcopy(_EXPERTS_FITTING),
        )
        for branch in config["model"]["model_dict"].values():
            branch.update(
                descriptor="my_descriptor",
                fitting_net="my_fitting",
                data_stat_nbatch=1,
            )
    else:
        config = _make_config(data_dir, numb_steps=4)
        config["model"] = {
            "preset": _EXPERTS_PRESET,
            "type_map": ["O", "H"],
            "descriptor": copy.deepcopy(_EXPERTS_DESCRIPTOR),
            "fitting_net": copy.deepcopy(_EXPERTS_FITTING),
            "data_stat_nbatch": 1,
        }
    config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.03}
    config["training"]["enable_compile"] = compiled
    config["training"]["zero_stage"] = zero_stage
    return config


def _worker_experts_train(
    rank, world_size, port, data_dir, multi_task, compiled, zero_stage, result_dict
):
    """Worker: DDP training of a DPA4.5 MoE model."""
    from deepmd.config.presets import (
        expand_model_preset,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_experts_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_experts_config(data_dir, multi_task, compiled, zero_stage)
            config["model"] = expand_model_preset(config["model"])
            shared_links = None
            if multi_task:
                config["model"], shared_links = preprocess_shared_params(
                    config["model"]
                )
            config = update_deepmd_input(config, warning=False)
            config = normalize(config, multi_task=multi_task)
            trainer = get_trainer(config, shared_links=shared_links)
            trainer.run()

            # A compiled branch keeps its eager model as ``original_model``.
            models = {
                key: getattr(model, "original_model", model)
                for key, model in trainer._unwrapped.model.items()
            }
            result_dict[rank] = {
                "weights": {
                    name: p.detach().cpu().clone()
                    for name, p in trainer._unwrapped.named_parameters()
                },
                "task_shared": len(
                    {
                        id(parameter)
                        for model in models.values()
                        for parameter in branch_local_parameters(model)
                    }
                )
                < sum(len(branch_local_parameters(model)) for model in models.values()),
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


def _worker_experts_gradients(rank, world_size, port, data_dir, result_dict):
    """Worker: reduced gradients of one step against their average over the ranks."""
    from deepmd.config.presets import (
        expand_model_preset,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=_DDP_BACKEND, rank=rank, world_size=world_size)
    try:
        tmpdir = tempfile.mkdtemp(prefix=f"ddp_experts_rank{rank}_")
        old_cwd = os.getcwd()
        os.chdir(tmpdir)
        try:
            config = _make_experts_config(
                data_dir, multi_task=False, compiled=False, zero_stage=0
            )
            # No rank sees B or C.
            config["model"]["type_map"] = ["O", "H", "B", "C"]
            config["model"] = expand_model_preset(config["model"])
            config = normalize(update_deepmd_input(config, warning=False))
            trainer = get_trainer(config)
            inputs, labels = trainer.get_data(is_train=True)
            if rank == 1:
                # Only the other rank sees H.
                inputs["atype"] = torch.zeros_like(inputs["atype"])
            parameters = [p for p in trainer.wrapper.parameters() if p.requires_grad]

            def loss(module):
                torch.manual_seed(rank)
                value, _, _ = module(
                    **inputs, cur_lr=1e-3, label=labels, task_key="Default"
                )
                return value

            expected = []
            for parameter, gradient in zip(
                parameters,
                torch.autograd.grad(
                    loss(trainer._unwrapped), parameters, allow_unused=True
                ),
                strict=True,
            ):
                whole = torch.zeros_like(
                    parameter, memory_format=torch.contiguous_format
                )
                if gradient is not None:
                    whole.copy_(gradient)
                dist.all_reduce(whole)
                expected.append(whole / world_size)

            reduced = 0
            all_reduce = dist.all_reduce

            def counting_all_reduce(tensor, *args, **kwargs):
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
            result_dict[rank] = {
                "error": max(errors),
                "reduced": reduced,
                "whole": sum(parameter.numel() for parameter in parameters),
            }
        finally:
            os.chdir(old_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)
    finally:
        dist.destroy_process_group()


class TestDDPExperts(unittest.TestCase):
    """DDP training of DPA4.5 with MoE, with HybridMuon."""

    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.isdir(_PT_DATA):
            raise unittest.SkipTest(f"Test data not found: {_PT_DATA}")
        cls.data_dir = _PT_DATA

    def _train(self, multi_task: bool, compiled: bool, zero_stage: int = 0) -> None:
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=(
                "_worker_experts_train",
                2,
                port,
                self.data_dir,
                multi_task,
                compiled,
                zero_stage,
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        weights = results[0]["weights"]
        for name in weights:
            torch.testing.assert_close(
                weights[name],
                results[1]["weights"][name],
                msg=f"Weights differ across ranks: {name}",
            )
        # The MoE weights start at zero; training moves them.
        trained = {name for name, value in weights.items() if value.abs().max() > 0}
        for key in ("element_weight", "expert_weight"):
            self.assertTrue(any(key in name for name in trained), key)
        # The task of a model trained alone repeats its shared weights and
        # stays fixed; several tasks train theirs.
        task = [
            name
            for name in weights
            if "task_weight" in name or "adam_task_embedding" in name
        ]
        self.assertTrue(task)
        self.assertEqual(any(name in trained for name in task), multi_task)
        self.assertFalse(results[0]["task_shared"])

    def test_element_rows_reduce_to_the_whole_average(self) -> None:
        """Reducing the rows of the present elements gives the full average."""
        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=("_worker_experts_gradients", 2, port, self.data_dir, result_dict),
            nprocs=2,
            join=True,
        )
        for result in dict(result_dict).values():
            self.assertLess(result["error"], 1e-4)
            self.assertGreater(result["reduced"], 0)
            self.assertLess(result["reduced"], result["whole"])

    def test_single_task(self) -> None:
        self._train(multi_task=False, compiled=False)

    def test_multi_task(self) -> None:
        self._train(multi_task=True, compiled=False)

    def test_multi_task_zero_stage_1(self) -> None:
        self._train(multi_task=True, compiled=False, zero_stage=1)

    def test_single_task_zero_stage_1(self) -> None:
        self._train(multi_task=False, compiled=False, zero_stage=1)

    @REQUIRES_SUPPORTED_COMPILE
    def test_single_task_compiled(self) -> None:
        self._train(multi_task=False, compiled=True)


class TestDDPMultiTaskFinetune(unittest.TestCase):
    """DDP multi-task finetune with type_map change (new type).

    Trains a 2-branch multi-task DPA1 model with type_map ["O","H"], then
    finetunes 4 branches with extended type_map ["O","H","B"] under DDP.
    Builds a reference state_dict by manually replicating the trainer's
    finetune operations (load pretrained, change_type_map with computed
    model_with_new_type_stat, weight copy) to verify correctness.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from deepmd.data.fields import (
            DataRequirementItem,
        )
        from deepmd.data.paths import (
            process_systems,
        )
        from deepmd.data.system import (
            DeepmdDataSystem,
        )
        from deepmd.dpmodel.stats.samples import (
            make_stat_input,
        )
        from deepmd.pt_expt.model import (
            get_model,
        )
        from deepmd.pt_expt.model.state import (
            ModelState,
        )
        from deepmd.pt_expt.runtime.env import (
            DEVICE,
        )

        data_dir = os.path.join(EXAMPLE_DIR, "data")
        if not os.path.isdir(data_dir):
            raise unittest.SkipTest(f"Example data not found: {data_dir}")
        raw_data = os.path.join(data_dir, "data_0")

        # Subsample data for faster test
        cls._data_tmpdir = tempfile.mkdtemp(prefix="ddp_mt_ft_data_")
        _subsample_data(raw_data, os.path.join(cls._data_tmpdir, "data_0"))
        cls.data_dir = os.path.join(cls._data_tmpdir, "data_0")

        ft_type_map = ["O", "H", "B"]

        # Train pretrained 2-branch multi-task DPA1 model
        cls._train_tmpdir = tempfile.mkdtemp(prefix="ddp_mt_ft_train_")
        old_cwd = os.getcwd()
        os.chdir(cls._train_tmpdir)
        try:
            config = _make_dpa1_multitask_config(cls.data_dir, numb_steps=2)
            config["model"], shared_links = preprocess_shared_params(config["model"])
            config = update_deepmd_input(config, warning=False)
            config = normalize(config, multi_task=True)
            trainer = get_trainer(config, shared_links=shared_links)
            trainer.run()

            cls.ckpt_path = os.path.join(cls._train_tmpdir, "model.ckpt.pt")
            assert os.path.exists(cls.ckpt_path), (
                "DPA1 multi-task pretrained checkpoint not created"
            )

            # Build reference state_dict with extended type_map
            state_dict_full = torch.load(
                cls.ckpt_path, map_location=DEVICE, weights_only=True
            )
            state_dict_ckpt = (
                state_dict_full["model"]
                if "model" in state_dict_full
                else state_dict_full
            )
            pretrained_model_params = state_dict_ckpt["_extra_state"]["model_params"]

            pretrained_models = {}
            for pk in pretrained_model_params["model_dict"]:
                pretrained_models[pk] = get_model(
                    deepcopy(pretrained_model_params["model_dict"][pk])
                ).to(DEVICE)
            pretrained_wrapper = ModelState(pretrained_models)
            pretrained_wrapper.load_state_dict(state_dict_ckpt)

            # Record pretrained state BEFORE change_type_map for O/H
            # inheritance verification
            cls.pretrained_oh_state = {
                k: v.cpu().clone()
                for k, v in pretrained_wrapper.model.state_dict().items()
            }

            # Build model_with_new_type_stat with computed stats
            ref_model_params = deepcopy(
                pretrained_model_params["model_dict"]["model_1"]
            )
            ref_model_params["type_map"] = ft_type_map
            ref_model = get_model(ref_model_params).to(DEVICE)

            energy_data_req = [
                DataRequirementItem(
                    "energy", ndof=1, atomic=False, must=False, high_prec=True
                ),
                DataRequirementItem(
                    "force", ndof=3, atomic=True, must=False, high_prec=False
                ),
                DataRequirementItem(
                    "virial", ndof=9, atomic=False, must=False, high_prec=False
                ),
            ]
            data_systems = process_systems([cls.data_dir])
            data = DeepmdDataSystem(
                systems=data_systems,
                batch_size=1,
                test_size=1,
                type_map=ft_type_map,
                trn_all_set=True,
            )
            data.add_data_requirements(energy_data_req)
            ref_model.compute_or_load_stat(
                sampled_func=lambda: make_stat_input(data, 1),
                stat_file_path=None,
            )

            for pk in pretrained_model_params["model_dict"]:
                pretrained_wrapper.model[pk].change_type_map(
                    ft_type_map,
                    model_with_new_type_stat=ref_model,
                )

            # The ranks report their states on the CPU.
            cls.ref_state_dict = {
                key: value.detach().cpu()
                for key, value in pretrained_wrapper.model.state_dict().items()
            }
        finally:
            os.chdir(old_cwd)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._data_tmpdir, ignore_errors=True)
        shutil.rmtree(cls._train_tmpdir, ignore_errors=True)

    def test_ddp_multitask_finetune(self) -> None:
        """Finetune 4-branch DPA1 from 2-branch with extended type_map under DDP."""
        ft_type_map = ["O", "H", "B"]
        ft_config = _make_dpa1_multitask_config(
            self.data_dir, numb_steps=1, type_map=ft_type_map
        )

        # Add model_3 and model_4
        ft_config["model"]["model_dict"]["model_3"] = deepcopy(
            ft_config["model"]["model_dict"]["model_2"]
        )
        ft_config["model"]["model_dict"]["model_4"] = deepcopy(
            ft_config["model"]["model_dict"]["model_2"]
        )
        ft_config["loss_dict"]["model_3"] = deepcopy(ft_config["loss_dict"]["model_2"])
        ft_config["loss_dict"]["model_4"] = deepcopy(ft_config["loss_dict"]["model_2"])
        ft_config["training"]["model_prob"]["model_3"] = 0.25
        ft_config["training"]["model_prob"]["model_4"] = 0.25
        ft_config["training"]["model_prob"]["model_1"] = 0.25
        ft_config["training"]["model_prob"]["model_2"] = 0.25
        ft_config["training"]["data_dict"]["model_3"] = deepcopy(
            ft_config["training"]["data_dict"]["model_2"]
        )
        ft_config["training"]["data_dict"]["model_3"]["stat_file"] = (
            "./stat_files/model_3"
        )
        ft_config["training"]["data_dict"]["model_4"] = deepcopy(
            ft_config["training"]["data_dict"]["model_2"]
        )
        ft_config["training"]["data_dict"]["model_4"]["stat_file"] = (
            "./stat_files/model_4"
        )

        # Finetune rules:
        # model_1: no finetune_head → resume
        # model_2: finetune from model_2
        ft_config["model"]["model_dict"]["model_2"]["finetune_head"] = "model_2"
        # model_3: finetune from model_2
        ft_config["model"]["model_dict"]["model_3"]["finetune_head"] = "model_2"
        # model_4: no finetune_head, new key → random fitting

        port = _find_free_port()
        result_dict = mp.Manager().dict()
        mp.spawn(
            launch_worker,
            args=(
                "_worker_multitask_finetune",
                2,
                port,
                self.data_dir,
                self.ckpt_path,
                ft_config,
                result_dict,
            ),
            nprocs=2,
            join=True,
        )
        results = dict(result_dict)
        r0, r1 = results[0], results[1]

        # Only rank 0 writes output
        self.assertTrue(r0["lcurve_exists"], "rank 0 should produce lcurve.out")
        self.assertFalse(r1["lcurve_exists"], "rank 1 should NOT produce lcurve.out")

        # Init state identical across ranks (DDP sync for finetune)
        for name in r0["init_state"]:
            torch.testing.assert_close(
                r0["init_state"][name],
                r1["init_state"][name],
                msg=f"Multi-task finetune init state differs across ranks: {name}",
            )

        # Verify weight inheritance against reference (with extended type_map)
        # Keys in init_state have "model." prefix from wrapper; ref_state_dict
        # is from wrapper.model.state_dict() so keys don't have "model." prefix
        ref = self.ref_state_dict
        init = r0["init_state"]
        for key in init:
            # Skip type_embedding (random init for new type B differs)
            if "type_embedding" in key:
                continue
            # Strip "model." prefix
            model_key = key.split("model.", 1)[-1] if key.startswith("model.") else key
            if "model_1" in key:
                # model_1: resume — ALL weights match reference
                if model_key in ref:
                    torch.testing.assert_close(
                        ref[model_key],
                        init[key],
                        msg=f"model_1 (resume) DDP mismatch: {key}",
                    )
            elif "model_2" in key and "out_bias" not in key and "out_std" not in key:
                if model_key in ref:
                    torch.testing.assert_close(
                        ref[model_key],
                        init[key],
                        msg=f"model_2 (finetune) DDP mismatch: {key}",
                    )
            elif "model_3" in key and "out_bias" not in key and "out_std" not in key:
                ref_key = model_key.replace("model_3", "model_2")
                if ref_key in ref:
                    torch.testing.assert_close(
                        ref[ref_key],
                        init[key],
                        msg=f"model_3 (from model_2) DDP mismatch: {key}",
                    )
            elif (
                "model_4" in key
                and "fitting_net" not in key
                and "out_bias" not in key
                and "out_std" not in key
            ):
                ref_key = model_key.replace("model_4", "model_2")
                if ref_key in ref:
                    torch.testing.assert_close(
                        ref[ref_key],
                        init[key],
                        msg=f"model_4 (random) descriptor DDP mismatch: {key}",
                    )

        # Verify O/H descriptor stats are inherited from pretrained (not
        # recomputed).  pretrained_oh_state has shape [2,...] for O,H;
        # finetuned init has shape [3,...] for O,H,B.
        _STAT_SUFFIXES = ("mean", "stddev", "davg", "dstd")
        n_old = 2  # ["O", "H"]
        n_new = 3  # ["O", "H", "B"]
        checked_count = 0
        pretrained_oh = self.pretrained_oh_state
        for key in init:
            if "type_embedding" in key:
                continue
            if not any(key.endswith(s) for s in _STAT_SUFFIXES):
                continue
            # Use model_1 (all branches share descriptor after share_params)
            if "model_1" not in key:
                continue
            # init_state has "model." prefix; pretrained_oh_state doesn't
            pre_key = key.split("model.", 1)[-1] if key.startswith("model.") else key
            if pre_key not in pretrained_oh:
                continue
            pre_val = pretrained_oh[pre_key]
            ft_val = init[key]
            # Find the type axis (size grew from n_old to n_new)
            for ax in range(pre_val.ndim):
                if pre_val.shape[ax] == n_old and ft_val.shape[ax] == n_new:
                    for ti, tname in enumerate(["O", "H"]):
                        torch.testing.assert_close(
                            ft_val.select(ax, ti),
                            pre_val.select(ax, ti),
                            msg=(f"{tname} stat not inherited from pretrained: {key}"),
                        )
                    checked_count += 1
                    break
        self.assertGreater(
            checked_count,
            0,
            "No descriptor stat keys found for O/H inheritance check",
        )


if __name__ == "__main__":
    unittest.main()
