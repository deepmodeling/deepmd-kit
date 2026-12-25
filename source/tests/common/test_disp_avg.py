# SPDX-License-Identifier: LGPL-3.0-or-later
"""End-to-end display-window contracts shared by PT and PT-expt."""

import math
from contextlib import (
    nullcontext,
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

from deepmd.utils.argcheck import (
    normalize,
)
from deepmd.utils.compat import (
    update_deepmd_input,
)

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _cpu_device():
    with torch.device("cpu"):
        yield


def _config(
    multi_task: bool, validation: bool, disp_avg: bool, optimizer: str = "Adam"
) -> dict[str, Any]:
    model = {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 8],
            "rcut": 3.0,
            "rcut_smth": 0.5,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"neuron": [8], "precision": "float64", "seed": 1},
        "data_stat_nbatch": 1,
    }
    data = {
        "training_data": {
            "systems": [str(Path(__file__).parents[1] / "pt/water/data/data_0")],
            "batch_size": 1,
        }
    }
    if validation:
        data["validation_data"] = {**data["training_data"], "numb_batch": 1}
    loss = {
        "type": "ener",
        "start_pref_e": 1.0,
        "limit_pref_e": 1.0,
        "start_pref_f": 1.0,
        "limit_pref_f": 1.0,
    }
    config = {
        "model": model,
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-4,
            "stop_lr": 1e-6,
            "decay_steps": 100,
        },
        "loss": loss,
        "training": {
            **data,
            "numb_steps": 6,
            "disp_freq": 3,
            "disp_avg": disp_avg,
            "save_freq": 6,
            "seed": 1,
        },
    }
    if multi_task:
        config["model"] = {"model_dict": {"a": deepcopy(model), "b": deepcopy(model)}}
        del config["loss"]
        config["loss_dict"] = {"a": loss, "b": {**loss, "loss_func": "mae"}}
        for key in data:
            del config["training"][key]
        config["training"]["data_dict"] = {"a": deepcopy(data), "b": deepcopy(data)}
        config["training"]["model_prob"] = {"a": 0.5, "b": 0.5}
    config["optimizer"] = {"type": optimizer}
    return normalize(update_deepmd_input(config, warning=False), multi_task=multi_task)


@pytest.mark.parametrize("backend", ["pt", "pt_expt"])
@pytest.mark.parametrize(
    "multi_task,disp_avg,validation",
    [
        (False, False, False),
        (False, True, True),
        (True, True, False),
        (True, True, True),
    ],
)
def test_display_matches_optimization_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    multi_task: bool,
    disp_avg: bool,
    validation: bool,
) -> None:
    """Unequal task counts, unseen tasks and window resets preserve batch order."""
    if backend == "pt":
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )
    else:
        from deepmd.pt_expt.entrypoints.main import (
            get_trainer,
        )

    monkeypatch.chdir(tmp_path)
    config = _config(multi_task, validation, disp_avg)
    config["training"]["numb_steps"] = 5
    trainer = get_trainer(config)
    forward = trainer.wrapper.forward
    observations: list[tuple[str, dict[str, float]]] = []

    def record_forward(*args: Any, **kwargs: Any) -> Any:
        result = forward(*args, **kwargs)
        if trainer.wrapper.training:
            observations.append(
                (
                    kwargs.get("task_key", "Default"),
                    {
                        key: float(value.detach())
                        if torch.is_tensor(value)
                        else float(value)
                        for key, value in result[2].items()
                        if "l2_" not in key
                    },
                )
            )
        return result

    task_order = ["a", "a", "a", "b", "b"]
    sampling = nullcontext()
    if multi_task:
        if backend == "pt":
            sampling = patch(
                "deepmd.pt.train.training.dp_random.choice",
                side_effect=[0, 0, 0, 1, 1],
            )
        else:
            sampling = patch.object(
                trainer,
                "select_task",
                side_effect=[trainer.training_tasks[key] for key in task_order],
            )
    with (
        sampling,
        patch.object(trainer.wrapper, "forward", side_effect=record_forward),
        patch.object(trainer, "get_data", wraps=trainer.get_data) as get_data,
    ):
        trainer.run()

    training_reads = [
        call.kwargs.get("task_key", "Default")
        for call in get_data.call_args_list
        if call.kwargs.get("is_train", True)
    ]
    expected_tasks = task_order if multi_task else ["Default"] * 5
    assert training_reads == expected_tasks
    assert [key for key, _ in observations] == expected_tasks
    lines = (tmp_path / "lcurve.out").read_text().splitlines()
    columns = lines[0].split()[1:]
    rows = [line.split() for line in lines if not line.startswith("#")]
    assert [int(row[0]) for row in rows] == ([1, 3, 5] if disp_avg else [1, 3])
    assert any("_val" in column for column in columns) is validation
    previous_step = 0
    for row in rows:
        assert len(row) == len(columns)
        step = int(row[0])
        window = (
            observations[previous_step:step]
            if disp_avg
            else observations[step - 1 : step]
        )
        for index, column in enumerate(columns):
            if "_trn" not in column:
                continue
            metric, suffix = column.split("_trn", 1)
            key = suffix[1:] if multi_task else "Default"
            values = [metrics[metric] for task, metrics in window if task == key]
            if values:
                assert float(row[index]) == pytest.approx(
                    sum(values) / len(values), rel=5e-3
                )
            else:
                assert math.isnan(float(row[index])), column
        previous_step = step


@pytest.mark.parametrize(
    ("end", "frequency", "steps"), [(3, 3, [1, 2, 3]), (4, 2, [1, 2, 4])]
)
@pytest.mark.parametrize("backend", ["pt", "pt_expt"])
def test_restart_starts_a_fresh_metric_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    end: int,
    frequency: int,
    steps: list[int],
) -> None:
    """An unfinished pre-checkpoint window does not affect resumed averages."""
    if backend == "pt":
        from deepmd.pt.entrypoints.main import (
            get_trainer,
        )
    else:
        from deepmd.pt_expt.entrypoints.main import (
            get_trainer,
        )

    monkeypatch.chdir(tmp_path)
    config = _config(multi_task=True, validation=False, disp_avg=True)
    config["training"].update(numb_steps=2, save_freq=2)
    initial = get_trainer(deepcopy(config))
    if backend == "pt":
        sampling = patch("deepmd.pt.train.training.dp_random.choice", return_value=0)
    else:
        sampling = patch.object(
            initial, "select_task", return_value=initial.training_tasks["a"]
        )
    with sampling:
        initial.run()

    config["training"].update(numb_steps=end, disp_freq=frequency, save_freq=3)
    resumed = get_trainer(config, restart_model=str(tmp_path / "model.ckpt.pt"))
    assert resumed.start_step == 2
    forward = resumed.wrapper.forward
    observed: list[dict[str, float]] = []

    def record_forward(*args: Any, **kwargs: Any) -> Any:
        result = forward(*args, **kwargs)
        if resumed.wrapper.training:
            observed.append(
                {
                    key: float(value.detach())
                    if torch.is_tensor(value)
                    else float(value)
                    for key, value in result[2].items()
                    if "l2_" not in key
                }
            )
        return result

    if backend == "pt":
        sampling = patch("deepmd.pt.train.training.dp_random.choice", return_value=1)
    else:
        sampling = patch.object(
            resumed, "select_task", return_value=resumed.training_tasks["b"]
        )
    with sampling, patch.object(resumed.wrapper, "forward", side_effect=record_forward):
        resumed.run()
    assert len(observed) == end - 2
    if end == 4:
        assert (tmp_path / "model.ckpt-3.pt").is_file()

    lines = (tmp_path / "lcurve.out").read_text().splitlines()
    columns = lines[0].split()[1:]
    rows = [line.split() for line in lines if not line.startswith("#")]
    assert [int(row[0]) for row in rows] == steps
    assert len(rows[-1]) == len(columns)
    for index, column in enumerate(columns):
        if "_trn" not in column:
            continue
        metric, suffix = column.split("_trn", 1)
        if suffix == "_a":
            assert math.isnan(float(rows[-1][index]))
        else:
            expected = sum(metrics[metric] for metrics in observed) / len(observed)
            assert float(rows[-1][index]) == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("completed", [0, 1])
@pytest.mark.parametrize(
    ("optimizer", "matrix_only"),
    [
        ("Adam", False),
        ("HybridMuon", False),
        ("HybridMuon", True),
        ("AdaMuon", False),
        ("AdaMuon", True),
    ],
)
def test_pt_legacy_zero_lr_restart(
    tmp_path, monkeypatch, completed, optimizer, matrix_only
):
    from deepmd.pt.entrypoints.main import (
        get_trainer,
    )

    monkeypatch.chdir(tmp_path)
    config = _config(
        multi_task=False, validation=False, disp_avg=True, optimizer=optimizer
    )
    config["training"].update(numb_steps=completed, save_freq=1)
    trainer = get_trainer(deepcopy(config))
    if matrix_only:
        for param in trainer.wrapper.parameters():
            if param.ndim != 2 or min(param.shape) < 2:
                param.requires_grad_(False)
    trainer.run()
    checkpoint = torch.load("model.ckpt.pt", map_location="cpu", weights_only=True)
    info = checkpoint["model"]["_extra_state"]["train_infos"]
    if matrix_only:
        states = checkpoint["optimizer"]["state"].values()
        assert bool(states) == bool(completed)
        for state in states:
            assert "momentum_buffer" in state
            assert ("v_buffer" in state) == (optimizer == "AdaMuon")
            assert "step" not in state and "bias_correction1" not in state
        assert all(
            float(group.get("beta1_pow_device", 1.0)) == 1.0
            for group in checkpoint["optimizer"]["param_groups"]
        )
    saved_steps = info.pop("completed_steps")
    assert saved_steps == completed
    info["lr"] = 0.0
    torch.save(checkpoint, "legacy.pt")
    config["training"]["numb_steps"] = 3
    resumed = get_trainer(config, restart_model=str(tmp_path / "legacy.pt"))
    assert resumed.start_step == completed
    resumed.run()
    if optimizer == "AdaMuon":
        buffers = {
            key: value.dtype
            for state in resumed.optimizer.state.values()
            for key, value in state.items()
            if key in ("exp_avg", "exp_avg_sq", "v_buffer")
        }
        assert buffers == dict.fromkeys(
            ["exp_avg", "exp_avg_sq", "v_buffer"], torch.float32
        )
        return
    if optimizer == "HybridMuon":
        adam_steps = 3 - completed if matrix_only else 3
        assert any(
            float(g.get("beta1_pow_device", 1.0)) == pytest.approx(0.9**adam_steps)
            for g in resumed.optimizer.param_groups
        )
        return
    counters = [int(state["step"]) for state in resumed.optimizer.state.values()]
    assert counters and set(counters) == {3}


@pytest.mark.parametrize(
    ("key", "value"), [("beta1_pow", 0.9), ("bias_correction1", 0.1)]
)
def test_legacy_per_parameter_clock(key, value):
    from deepmd.pt.train.training import (
        _optimizer_has_updates,
    )

    assert _optimizer_has_updates({"state": {0: {key: value}}})
    assert not _optimizer_has_updates({"state": {0: {"P": torch.eye(1, device="cpu")}}})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_muon_restore_preserves_values(dtype):
    from deepmd.pt.optimizer.hybrid_muon import (
        HybridMuonOptimizer,
    )

    def make_optimizer():
        params = [
            torch.nn.Parameter(torch.ones(shape, device="cpu", dtype=dtype))
            for shape in ((4, 4), (4,))
        ]
        return HybridMuonOptimizer(params), params

    optimizer, params = make_optimizer()
    for param in params:
        param.grad = torch.full_like(param, 0.123)
    optimizer.step()
    params[1].grad = None
    optimizer.step()
    restored, targets = make_optimizer()
    restored.load_state_dict(optimizer.state_dict())
    checked = set()
    for param, target in zip(params, targets, strict=True):
        for key, value in optimizer.state[param].items():
            if torch.is_tensor(value) and value.dtype == torch.float32:
                torch.testing.assert_close(
                    restored.state[target][key], value, rtol=0, atol=0
                )
                checked.add(key)
    assert {"bias_correction1", "bias_correction2", "magma_score"} <= checked


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_adamuon_restore_preserves_small_buffer(dtype):
    from deepmd.pt.optimizer.adamuon import (
        AdaMuonOptimizer,
    )

    param = torch.nn.Parameter(torch.ones(4, 4, device="cpu", dtype=dtype))
    optimizer = AdaMuonOptimizer([param])
    param.grad = torch.ones_like(param)
    optimizer.step()
    expected = torch.full_like(optimizer.state[param]["v_buffer"], 1e-8)
    optimizer.state[param]["v_buffer"].copy_(expected)
    restored = AdaMuonOptimizer([param])
    restored.load_state_dict(optimizer.state_dict())
    torch.testing.assert_close(
        restored.state[param]["v_buffer"], expected, rtol=0, atol=0
    )


def test_host_label_flag_preserves_tensor():
    from deepmd.dpmodel.train import (
        TrainingMetricAccumulator,
    )

    metrics = TrainingMetricAccumulator({"task": ["rmse_e"]})
    for flag, value in [(1, 2.0), (0, float("nan"))]:
        metrics.add(
            "task", {"rmse_e": torch.tensor(value)}, {"rmse_e": np.float32(flag)}
        )
    assert isinstance(metrics._totals["task"]["rmse_e"], torch.Tensor)
    assert metrics.average("task")["rmse_e"] == 2.0


def _distributed_window(rank, rendezvous, backend):
    from unittest.mock import (
        patch,
    )

    import torch.distributed as dist

    from deepmd.dpmodel.train import (
        TrainingMetricAccumulator,
    )
    from deepmd.pt.utils.training_metrics import (
        reduce_metric_sums,
    )

    if "nccl" in backend:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if "nccl" in backend else torch.device("cpu")
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2)
    try:
        metrics = TrainingMetricAccumulator(
            {"a": ["v", "missing"], "b": ["v"]},
            reduce_sum=lambda values: reduce_metric_sums(values, device),
        )
        for length in (4, 3):
            for step in range(length):
                value = (
                    [2.0, float("nan"), 4.0, float("nan")]
                    if rank == 0
                    else [12.0, float("nan"), float("nan"), float("nan")]
                )[step]
                metrics.add(
                    "a",
                    {"v": torch.tensor(value, device=device)},
                    {
                        "v": torch.tensor(
                            step == 0 or (rank == 0 and step == 2), device=device
                        )
                    },
                )
                if rank == 0:
                    metrics.add(
                        "b",
                        {
                            "v": torch.tensor(
                                [2.0, float("nan"), 4.0, float("nan")][step],
                                device=device,
                            )
                        },
                        {"v": step % 2 == 0},
                    )
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                metrics.synchronize()
                assert reduce.call_count == 1
                assert reduce.call_args.args[0].device == device
            assert metrics.average("a")["v"] == 6.0
            assert math.isnan(metrics.average("a")["missing"])
            assert metrics.average("b")["v"] == 3.0
            assert metrics.count("b") == length
            metrics.reset()
            if rank == 0:
                for step in range(length):
                    metrics.add(
                        "a",
                        {
                            "v": torch.tensor(
                                float("nan") if step == 1 else 2.0, device=device
                            )
                        },
                    )
            with pytest.raises(RuntimeError, match="a/v"):
                metrics.synchronize()
            metrics.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", "nccl", "cuda:nccl,cpu:gloo"])
def test_distributed_windows(tmp_path, backend):
    if (
        not torch.distributed.is_available()
        or ("nccl" in backend and not torch.distributed.is_nccl_available())
        or ("gloo" in backend and not torch.distributed.is_gloo_available())
    ):
        pytest.skip("Distributed backend unavailable")
    if "nccl" in backend and torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs required")
    torch.multiprocessing.spawn(
        _distributed_window, args=((tmp_path / "init").as_uri(), backend), nprocs=2
    )
