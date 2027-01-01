# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optimizer sharding, overflow agreement and per-row clocks."""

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

import pytest
import torch
import torch.distributed as dist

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
    TrainingBindings,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.model_inputs.se_a import (
    se_a_water_model,
)
from tests.cases.sources.lmdb import (
    write_training_lmdb,
)
from tests.cases.training.config import (
    _make_config,
)
from tests.integration.distributed.training import (
    _gradients,
    _weights,
)
from tests.integration.distributed.training import data as data
from tests.integration.distributed.training import pretrained as pretrained
from tests.integration.distributed.two_ranks import (
    run_two_ranks,
    spawn_two_ranks,
)
from tests.support.training.restart import (
    _assert_records_equal,
    _record_training,
)

pytestmark = pytest.mark.skipif(
    default_device().type == "cuda" and torch.cuda.device_count() < 2,
    reason="NCCL training tests require at least two GPUs",
)


def _tensor_shapes(state: dict) -> dict[str, list[int]]:
    return {
        key: list(value.shape)
        for key, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _local_moments(trainer: Trainer) -> dict[str, dict[str, torch.Tensor]]:
    """Identify optimizer moments by their owning parameter names."""
    optimizer = trainer.optimizer
    if trainer.shard_optimizer:
        optimizer = optimizer.optim
    return {
        name: {
            key: value
            for key, value in optimizer.state[parameter].items()
            if key in ("exp_avg", "exp_avg_sq")
        }
        for name, parameter in trainer.wrapper.named_parameters()
        if parameter in optimizer.state
    }


def _worker_zero_stage(rank: int, data: tuple[str, str], stage: int) -> None:
    """Resume the third update from the second step on each rank."""
    # Spawned ranks do not inherit the parent's reduction policy.
    torch.use_deterministic_algorithms(True)
    config = _make_config(*data, numb_steps=3)
    config["training"].update(zero_stage=stage, gradient_max_norm=5.0, save_freq=2)
    config = resolve_training(config)[0]
    trainer = Trainer(deepcopy(config))
    assert next(trainer.wrapper.parameters()).device == default_device()
    steps = []

    def record_step(
        optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        steps.append((_weights(trainer), trainer.learning_rate))

    with trainer.optimizer.register_step_pre_hook(record_step):
        batches = _record_training(trainer)
    dist.barrier()
    checkpoint = "model.ckpt-2.pt"
    assert len(steps) == len(batches) == 3
    trained, learning_rate = steps[-1]
    source = TrainingSource.load(restart_model=checkpoint)
    saved = source.progress.optimizer["state"]
    counters = [slot["step"] for slot in saved.values()]
    before = [step.clone() for step in counters]
    config["training"]["save_dir"] = "replay"
    resumed = Trainer(config, TrainingBindings(source=source))
    assert resumed.start_step == 2
    assert resumed.learning_rate == learning_rate
    torch.testing.assert_close(_weights(resumed), trained, rtol=0, atol=0)
    _assert_records_equal(batches[-1:], _record_training(resumed))
    torch.testing.assert_close(counters, before, rtol=0, atol=0)
    updated = _weights(resumed)
    assert any(not torch.equal(value, updated[name]) for name, value in trained.items())
    torch.testing.assert_close(updated, _weights(trainer), rtol=0, atol=0)
    moments = _local_moments(trainer)
    assert moments and all(
        set(slot) == {"exp_avg", "exp_avg_sq"} for slot in moments.values()
    )
    torch.testing.assert_close(_local_moments(resumed), moments, rtol=0, atol=0)


@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.usefixtures("deterministic_reductions")
def test_checkpoint_restores_whole_model(
    data: tuple[str, str], pretrained: tuple[Path, dict], stage: int, tmp_path: Path
) -> None:
    _, unsharded = pretrained
    spawn_two_ranks(
        _worker_zero_stage, tmp_path, data, stage, device=default_device().type
    )
    checkpoint = torch.load(
        tmp_path / "model.ckpt-2.pt", map_location="cpu", weights_only=True
    )
    assert _tensor_shapes(checkpoint["model"]) == _tensor_shapes(unsharded)


def _worker_fp16_overflow(rank: int, data: tuple[str, str]) -> dict[str, Any]:
    """Keep scale, learning rate and optimizer state synchronized on overflow."""

    def make_config() -> dict[str, Any]:
        config = _make_config(*data, numb_steps=3, model=se_a_water_model())
        config["training"].pop("validation_data", None)
        for key in ("descriptor", "fitting_net"):
            config["model"][key]["precision"] = "float32"
        config["learning_rate"].update(decay_steps=1, decay_rate=0.5)
        config["training"].update(
            zero_stage=1,
            enable_amp="fp16",
            gradient_max_norm=5.0,
            save_freq=1,
            disp_freq=1,
        )
        for bound in ("start", "limit"):
            config["loss"].update({f"{bound}_pref_e": 0.001, f"{bound}_pref_f": 0.001})
        return resolve_training(config)[0]

    config = make_config()
    trainer = Trainer(deepcopy(config))
    resumed = None
    try:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        scaler = trainer.training_amp.scaler
        assert scaler is not None
        initial_scale = scaler.get_scale()
        initial_local = _weights(trainer)

        # Inject upstream of the gradient reduction, on one rank only.
        def overflow(grad: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad, float("inf")) if rank else grad

        parameter = next(p for p in trainer.wrapper.parameters() if p.requires_grad)
        with parameter.register_hook(overflow):
            step0 = trainer.train_step(task, 0)
        assert not step0.step_applied
        assert not trainer.optimizer.optim.state
        assert trainer.clock.updates_applied == 0
        scale0 = scaler.get_scale()
        assert scale0 == initial_scale / 2
        lr0 = float(trainer.learning_rate)
        torch.testing.assert_close(_weights(trainer), initial_local, rtol=0, atol=0)
        trainer.save_checkpoint(1)
        dist.barrier()

        step1 = trainer.train_step(task, 1)
        assert step1.step_applied
        after_step1 = _weights(trainer)
        scale1 = scaler.get_scale()
        lr1 = float(trainer.learning_rate)
        epoch1 = trainer.clock.updates_applied
        assert any(
            value.numel() and not torch.equal(value, initial_local[name])
            for name, value in after_step1.items()
        )

        # Restarting from the step-0 overflow checkpoint must match step 1.
        source = TrainingSource.load(restart_model="model.ckpt-1.pt")
        resumed = Trainer(deepcopy(config), TrainingBindings(source=source))
        resumed.on_train_begin()
        assert resumed.start_step == 1
        assert resumed.clock.updates_applied == 0
        assert resumed.training_amp.scaler is not None
        assert resumed.training_amp.scaler.get_scale() == scale0
        resumed_step1 = resumed.train_step(resumed.tasks["Default"], 1)
        assert resumed_step1.step_applied
        assert resumed.clock.updates_applied == epoch1
        assert float(resumed.learning_rate) == lr1
        assert resumed.training_amp.scaler.get_scale() == scale1
        torch.testing.assert_close(_weights(resumed), after_step1, atol=1e-6, rtol=1e-6)

        torch.testing.assert_close(
            _local_moments(resumed), _local_moments(trainer), atol=1e-6, rtol=1e-6
        )
        trainer.save_checkpoint(2)
        dist.barrier()
        step2 = trainer.train_step(task, 2)
        assert step2.step_applied
        after_step2 = _weights(trainer)
        # Restore the full Adam state without partitioning the optimizer.
        config["training"]["zero_stage"] = 0
        source = TrainingSource.load(restart_model="model.ckpt-2.pt")
        with closing(Trainer(config, TrainingBindings(source=source))) as replica:
            replica.on_train_begin()
            result = replica.train_step(replica.tasks["Default"], 2)
            assert result.step_applied
            assert replica.learning_rate == trainer.learning_rate
            assert replica.training_amp.scaler.state_dict() == scaler.state_dict()
            torch.testing.assert_close(
                _weights(replica), _weights(trainer), atol=1e-6, rtol=1e-6
            )
        assert any(
            value.numel() and not torch.equal(value, after_step1[name])
            for name, value in after_step2.items()
        )
        _check_cutoff_restart(rank, make_config())
        return {
            "scales": (scale0, scale1, scaler.get_scale()),
            "lrs": (lr0, lr1, float(trainer.learning_rate)),
            "epochs": (0, epoch1, trainer.clock.updates_applied),
            "weights": {k: v.cpu() for k, v in _weights(trainer).items()},
        }
    finally:
        if resumed is not None:
            resumed.close()
        trainer.close()


def _check_cutoff_restart(rank: int, config: dict) -> None:
    """Resume immediately after a single-rank overflow at the FP16 cutoff."""
    config["training"].update(
        numb_steps=10,
        enable_amp="fp16:0.8",
        enable_ema=True,
        save_ckpt="cutoff",
        disp_training=False,
    )
    with closing(Trainer(deepcopy(config))) as trainer:
        trainer.on_train_begin()
        task = trainer.tasks["Default"]
        for step in range(7):
            assert trainer.train_step(task, step).step_applied
        rate = trainer.learning_rate
        prior = _weights(trainer)
        shadow = trainer.model_ema.state_dict()

        def overflow(grad: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad, float("inf")) if rank else grad

        parameter = next(p for p in trainer.wrapper.parameters() if p.requires_grad)
        with parameter.register_hook(overflow):
            assert not trainer.train_step(task, 7).step_applied
        torch.testing.assert_close(_weights(trainer), prior, atol=0, rtol=0)
        torch.testing.assert_close(
            trainer.model_ema.state_dict(), shadow, atol=0, rtol=0
        )
        assert trainer.clock.batches_consumed == 8
        assert trainer.clock.updates_applied == 7
        assert trainer.learning_rate == rate
        trainer.save_checkpoint(8)
        source = TrainingSource.load(restart_model="cutoff-8.pt")
        with closing(Trainer(config, TrainingBindings(source=source))) as resumed:
            resumed.on_train_begin()
            assert resumed.start_step == 8
            assert resumed.clock.updates_applied == 7
            batches = []

            def record(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
                batches.append(kwargs["coord"].detach().clone())

            for run in (trainer, resumed):
                with run.wrapper.register_forward_pre_hook(record, with_kwargs=True):
                    result = run.train_step(run.tasks["Default"], 8)
                assert result.learning_rate == rate and result.step_applied
                assert run.training_amp.scaler is None
                assert run.clock.batches_consumed == 9
                assert run.clock.updates_applied == 8
            torch.testing.assert_close(batches[0], batches[1], atol=0, rtol=0)
            for collect in (_weights, _gradients, _local_moments):
                torch.testing.assert_close(
                    collect(resumed), collect(trainer), atol=1e-6, rtol=1e-6
                )
            torch.testing.assert_close(
                resumed.model_ema.shadow_params,
                trainer.model_ema.shadow_params,
                atol=1e-6,
                rtol=1e-6,
            )


@pytest.mark.cuda_ci
def test_zero_stage_1_fp16_single_rank_overflow(
    data: tuple[str, str], tmp_path: Path
) -> None:
    if default_device().type != "cuda" or torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("FP16 AMP requires CUDA compute capability 7.0")
    spawn_two_ranks(
        _worker_fp16_overflow,
        tmp_path,
        data,
        device=default_device().type,
        shared=True,
        timeout=60,
    )
    first = torch.load(tmp_path / "0.pt", weights_only=True)
    second = torch.load(tmp_path / "1.pt", weights_only=True)
    assert first["scales"] == second["scales"]
    assert first["lrs"] == second["lrs"]
    assert first["epochs"] == second["epochs"] == (0, 1, 2)
    assert first["lrs"][0] > first["lrs"][1] > first["lrs"][2]
    torch.testing.assert_close(first["weights"], second["weights"], rtol=0, atol=0)


def _worker_zero_stage_muon(rank: int, data: Path) -> dict:
    """Checkpoint a ZeRO-1 run with HybridMuon parameter roles."""
    config = _make_config(str(data), numb_steps=2)
    config["training"]["zero_stage"] = 1
    config["training"]["training_data"]["systems"] = str(data)
    config["training"].pop("validation_data")
    config["optimizer"] = {"type": "HybridMuon"}
    config = resolve_training(config)[0]
    trainer = Trainer(deepcopy(config))
    assert next(trainer.wrapper.parameters()).device == default_device()
    trainer.on_train_begin()
    if default_device().type == "cuda":
        assert trainer.optimizer.parameters_as_bucket_view
        assert trainer._prefetch is not None
        trainer._prefetch.submit()
    trainer.train_step(trainer.tasks["Default"], 0)
    trainer.save_checkpoint(1)
    prefetched = None
    if trainer._prefetch is not None:
        trainer._prefetch.submit()
        prefetched = trainer._prefetch.take()
        assert prefetched is not None
    dist.barrier()
    path = "model.ckpt-1.pt"
    source = TrainingSource.load(restart_model=path)
    resumed = Trainer(config, TrainingBindings(source=source))
    if prefetched is not None:
        fresh = resumed.next_batch()
        torch.testing.assert_close(
            fresh.inputs["coord"], prefetched.inputs["coord"], rtol=0, atol=0
        )
        torch.testing.assert_close(fresh.labels, prefetched.labels, rtol=0, atol=0)
    # Identical next gradients isolate optimizer restoration from the sampler.
    for run in (trainer, resumed):
        for param in run.wrapper.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        for table in run._element_rows.selected:
            run._element_rows.selected[table] = tuple(range(len(table)))
        run.optimizer.step()
    for a, b in zip(
        trainer.wrapper.parameters(), resumed.wrapper.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    trainer.close()
    resumed.close()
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
    write_training_lmdb(str(data), nframes=8, natoms=6)
    for rank in run_two_ranks(_worker_zero_stage_muon, data, shared=True):
        assert rank["tensor_keys"] == [
            "bias_correction1",
            "bias_correction2",
            "lr_device",
        ]


def _worker_zero_stage_muon_split_clock(_rank: int, data: tuple[str, str]) -> dict:
    """Reconcile HybridMuon Adam clocks when only rank 0 splits under ZeRO-1."""

    def make_config(numb_steps: int, *, with_energy: bool) -> dict:
        config = _make_config(*data, numb_steps=numb_steps)
        config["model"] = {
            "type_map": ["O", "H"],
            "descriptor": {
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
            },
            "fitting_net": {"neuron": [6, 6], "seed": 1},
            "data_stat_nbatch": 1,
        }
        config["learning_rate"].update(start_lr=0.05, stop_lr=0.05, decay_steps=100)
        config["loss"].update(
            start_pref_e=1.0 if with_energy else 0.0,
            limit_pref_e=1.0 if with_energy else 0.0,
            start_pref_f=10.0,
            limit_pref_f=10.0,
        )
        config["optimizer"] = {"type": "HybridMuon", "weight_decay": 0.0}
        config["training"].update(zero_stage=1, disp_freq=100, save_freq=100)
        return resolve_training(config)[0]

    # Phase 1: force-only training leaves the fitting output bias without a gradient.
    phase1 = Trainer(make_config(2, with_energy=False))
    phase1.run()
    phase1.close()
    dist.barrier()

    ckpt2 = torch.load("model.ckpt-2.pt", map_location="cpu", weights_only=True)
    beta1, beta2 = ckpt2["optimizer"]["param_groups"][0]["adam_betas"]
    torch.testing.assert_close(
        ckpt2["optimizer"]["param_groups"][0]["bias_correction1"],
        torch.tensor(1.0 - beta1**2),
        rtol=0.0,
        atol=1e-6,
    )
    names = [aliases[0] for aliases, _ in ckpt2["optimizer_parameters"]]
    delayed_slots = [
        i for i in range(len(names)) if i not in ckpt2["optimizer"]["state"]
    ]
    assert len(delayed_slots) == 1

    # Phase 2: enabling energy activates the delayed bias on rank 0 while rank 1's
    # Adam parameters stay on the shared group clock across two updates.
    source2 = TrainingSource.load(restart_model="model.ckpt-2.pt")
    phase2 = Trainer(make_config(5, with_energy=True), TrainingBindings(source=source2))
    phase2.on_train_begin()
    phase2.train_step(phase2.tasks["Default"], 2)
    phase2.train_step(phase2.tasks["Default"], 3)
    phase2.save_checkpoint(4)
    dist.barrier()

    local = phase2.optimizer.optim
    # Record rank-local ownership before restart. Check it in the parent after
    # both ranks complete the collectives for the next update and checkpoint.
    split = local._per_parameter_adam_clock
    live_unsplit_adam = sum(
        1
        for slot in local.state.values()
        if "exp_avg" in slot and "bias_correction1" not in slot
    )

    ckpt4 = torch.load("model.ckpt-4.pt", map_location="cpu", weights_only=True)
    group4 = ckpt4["optimizer"]["param_groups"][0]
    assert "bias_correction1" not in group4 and "bias_correction2" not in group4
    delayed = delayed_slots[0]
    for slot_id, slot in ckpt4["optimizer"]["state"].items():
        if "exp_avg" not in slot:
            continue
        steps = 2 if slot_id == delayed else 4
        torch.testing.assert_close(
            slot["bias_correction1"],
            torch.tensor(1.0 - beta1**steps),
            rtol=0.0,
            atol=1e-6,
        )
        torch.testing.assert_close(
            slot["bias_correction2"],
            torch.tensor(1.0 - beta2**steps),
            rtol=0.0,
            atol=1e-6,
        )

    # Phase 3: restarting from ckpt-4 must match uninterrupted continuation on step 5.
    source4 = TrainingSource.load(restart_model="model.ckpt-4.pt")
    resumed = Trainer(
        make_config(5, with_energy=True), TrainingBindings(source=source4)
    )
    resumed.on_train_begin()
    phase2.train_step(phase2.tasks["Default"], 4)
    resumed.train_step(resumed.tasks["Default"], 4)
    for expected, actual in zip(
        phase2.wrapper.parameters(), resumed.wrapper.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

    # Saving again after uninterrupted continuation must still report rank 1's 5-step clock.
    phase2.save_checkpoint(5)
    dist.barrier()
    ckpt5 = torch.load("model.ckpt-5.pt", map_location="cpu", weights_only=True)
    assert "bias_correction1" not in ckpt5["optimizer"]["param_groups"][0]
    for slot_id, slot in ckpt5["optimizer"]["state"].items():
        if "exp_avg" not in slot:
            continue
        steps = 3 if slot_id == delayed else 5
        torch.testing.assert_close(
            slot["bias_correction1"],
            torch.tensor(1.0 - beta1**steps),
            rtol=0.0,
            atol=1e-6,
        )
    phase2.close()
    resumed.close()
    return {"split": split, "live_unsplit_adam": live_unsplit_adam}


def test_zero_stage_1_reconciles_split_muon_adam_clocks(
    data: tuple[str, str],
) -> None:
    first, second = run_two_ranks(
        _worker_zero_stage_muon_split_clock, data, shared=True
    )
    assert first["split"]
    assert not second["split"]
    assert first["live_unsplit_adam"] == 0
    assert second["live_unsplit_adam"] > 0
