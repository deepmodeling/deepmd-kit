# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint preflights exercise real trainer writers without a training dataset."""

from copy import (
    deepcopy,
)
from datetime import (
    timedelta,
)
from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.optim import (
    ZeroRedundancyOptimizer,
)
from torch.nn.parallel import (
    DistributedDataParallel,
)

from deepmd.model.state import (
    ModelState,
)
from deepmd.train import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    ShardingPolicy,
)
from deepmd.train.amp import (
    TrainingAmpPolicy,
)
from deepmd.train.checkpoint import (
    CheckpointWriter,
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.ema import (
    ModelEMA,
)
from deepmd.train.ema_paths import (
    EMA_CHECKPOINT_KEY,
    EMA_VALIDATION_STATE_KEY,
)
from deepmd.train.gradient import (
    NonFiniteGradGuard,
)
from deepmd.train.selection import (
    TOPK_RECORDS_INFO_KEY,
    FullValidationResult,
    FullValidator,
)
from deepmd.train.storage import (
    CheckpointStore,
)
from deepmd.train.training import (
    Trainer,
)
from deepmd.train.validation import (
    build_full_validators,
)


def _make_trainer(
    directory: Path, *, rank: int = 0, stage: int = 0, distributed: bool = False
) -> Trainer:
    """Initialize only checkpoint dependencies, retaining production methods."""
    trainer = Trainer.__new__(Trainer)
    trainer.rank = rank
    trainer.is_distributed = distributed
    trainer.tasks = {}
    trainer.task_sampling = "synchronized"
    trainer._configured_data_seed = None
    trainer._task_rng = np.random.default_rng(0)
    trainer.world_size = dist.get_world_size() if distributed else 1
    trainer.sharding = ShardingPolicy(stage=stage)
    model = torch.nn.Linear(2, 1, device="cpu")
    with torch.no_grad():
        model.weight.fill_(2.0)
        model.bias.fill_(2.0)
    trainer.model_ema = ModelEMA(model, decay=0.9)
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.bias.fill_(3.0)
    wrapper = ModelState(model)
    trainer.wrapper = DistributedDataParallel(wrapper) if distributed else wrapper
    trainer.optimizer = (
        ZeroRedundancyOptimizer(
            trainer.wrapper.parameters(), optimizer_class=torch.optim.Adam, lr=1e-3
        )
        if stage == 1
        else torch.optim.Adam(trainer.wrapper.parameters(), lr=1e-3)
    )
    trainer.training_amp = TrainingAmpPolicy(None, torch.device("cpu"))
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(
        trainer.optimizer, lambda _: 1.0
    )
    trainer.checkpoints = CheckpointWriter(
        wrapper=wrapper,
        optimizer=trainer.optimizer,
        parameters=optimizer_parameters(wrapper),
        sharding=trainer.sharding,
        rank=rank,
        amp=trainer.training_amp,
        scheduler=trainer.scheduler,
        ema=trainer.model_ema,
    )
    trainer.nonfinite_grad_guard = NonFiniteGradGuard()
    trainer.ckpt_store = CheckpointStore(directory / "model.ckpt")
    trainer.ema_ckpt_store = CheckpointStore(directory / "model_ema.ckpt")
    directory.mkdir(parents=True, exist_ok=True)
    return trainer


@pytest.mark.parametrize("named_slots", [False, True])
def test_restart_checks_order_and_aliases_before_sharding(
    tmp_path: Path, named_slots: bool
) -> None:
    """An inactive head can lack moments, but its optimizer slot must stay in order."""
    left = torch.nn.Linear(2, 2, device="cpu")
    right = torch.nn.Linear(2, 2, device="cpu")
    right.weight = left.weight
    wrapper = ModelState({"left": left, "right": right})
    parameters = optimizer_parameters(wrapper)
    optimizer = torch.optim.Adam(wrapper.parameters())
    left(torch.ones_like(left.bias)).sum().backward()
    optimizer.step()

    saved = optimizer.state_dict()
    group = saved["param_groups"][0]
    if named_slots:
        group["params"] = [names[0] for names, _ in parameters]
        saved["state"] = {
            group["params"][index]: value for index, value in saved["state"].items()
        }
    path = tmp_path / "shared.pt"
    torch.save(
        {
            "model": wrapper.state_dict(),
            "optimizer": saved,
            "optimizer_parameters": parameters,
        },
        path,
    )
    source = TrainingSource.load(restart_model=str(path))
    source.validate_parameters(wrapper, parameters)
    slots = source.run_state["optimizer"]["param_groups"][0]["params"]
    assert slots[2] not in source.run_state["optimizer"]["state"]

    # Both bias tensors have the same shape. A swapped group would move
    # moments from the active head to the inactive one on a positional load.
    slots[1], slots[2] = slots[2], slots[1]
    with pytest.raises(ValueError, match="slot order"):
        source.validate_parameters(wrapper, parameters)
    slots[1], slots[2] = slots[2], slots[1]
    source.model_state["model.right.weight"] = left.weight.detach().cpu() + 1
    with pytest.raises(ValueError, match="sharing"):
        source.validate_parameters(wrapper, parameters)


def _make_validators(
    trainer: Trainer, directory: Path, *, save_best: bool = True, restart: bool = False
) -> tuple[FullValidator, FullValidator]:
    wrapper = trainer.checkpoints.wrapper
    live, ema = build_full_validators(
        validating_params={
            "full_validation": True,
            "ema_full_validation": True,
            "validation_freq": 1,
            "full_val_start": 0.0,
            "save_best": save_best,
            "max_best_ckpt": 1,
            "validation_metric": "E:MAE",
            "full_val_file": str(directory / "val.log"),
        },
        validation_data=SimpleNamespace(data_systems=[]),
        model=wrapper.model["Default"],
        state_store=wrapper.train_infos,
        num_steps=10,
        rank=trainer.rank,
        restart_training=restart,
        checkpoint_dir=directory,
        ensure_supported=lambda: None,
        model_ema=trainer.model_ema,
        sharding=trainer.sharding,
    )
    assert live is not None and ema is not None
    return live, ema


def _validate(
    trainer: Trainer,
    validator: FullValidator,
    *,
    step: int,
    metric: float,
    ema: bool = False,
) -> FullValidationResult | None:
    def prepare() -> dict | None:
        trainer.ensure_finite_gradients_for_checkpoint()
        if not ema:
            return {"data_progress": trainer._collect_data_progress()}
        return None

    with patch.object(
        validator, "evaluate_all_systems", return_value={validator.metric_key: metric}
    ):
        return validator.run(
            step_id=step,
            display_step=step,
            lr=1e-3,
            save_checkpoint=(
                trainer.checkpoints.write_ema if ema else trainer.checkpoints.write
            ),
            prepare_checkpoint=prepare,
        )


def _record_recovered_gradients(trainer: Trainer) -> None:
    """A later finite gradient must not hide the earlier failed training step."""
    trainer.nonfinite_grad_guard.update(torch.tensor(float("nan"), device="cpu"))
    for parameter in trainer.wrapper.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))


@pytest.mark.parametrize("ema", [False, True])
def test_best_checkpoint_rejects_prior_nan_without_publication(
    ema: bool, tmp_path: Path
) -> None:
    trainer = _make_trainer(tmp_path)
    validator = _make_validators(trainer, tmp_path)[int(ema)]
    previous = _validate(trainer, validator, step=1, metric=2.0, ema=ema)
    old_path = Path(previous.saved_best_path)
    old_bytes = old_path.read_bytes()
    old_records = list(validator.topk_records)
    old_state = deepcopy(validator.state_store)
    _record_recovered_gradients(trainer)

    with (
        patch.object(
            trainer.checkpoints,
            "collect",
            wraps=trainer.checkpoints.collect,
        ) as collect,
        patch("torch.save", wraps=torch.save) as serialize,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        _validate(trainer, validator, step=2, metric=1.0, ema=ema)

    collect.assert_not_called()
    serialize.assert_not_called()
    assert validator.topk_records == old_records
    assert validator.state_store == old_state
    assert old_path.read_bytes() == old_bytes
    assert list(tmp_path.glob(f"{validator.best_checkpoint_prefix}-*.pt")) == [old_path]


def test_failed_best_write_keeps_previous_ranking(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path)
    validator, _ = _make_validators(trainer, tmp_path)
    previous = _validate(trainer, validator, step=1, metric=2.0)
    old_path = Path(previous.saved_best_path)
    old_bytes = old_path.read_bytes()
    old_state = deepcopy(validator.state_store)

    def fail_after_partial_write(state: dict, path: Path) -> None:
        assert validator.state_store == old_state
        path.write_bytes(b"partial")
        raise OSError("checkpoint write failed")

    with (
        patch("torch.save", side_effect=fail_after_partial_write),
        pytest.raises(RuntimeError, match="checkpoint write failed"),
    ):
        _validate(trainer, validator, step=2, metric=1.0)
    assert validator.state_store == old_state
    assert old_path.read_bytes() == old_bytes
    assert list(tmp_path.glob("*.pt")) == [old_path]
    retried = _validate(trainer, validator, step=3, metric=1.5)
    assert Path(retried.saved_best_path).is_file()


@pytest.mark.parametrize("ema", [False, True])
def test_run_full_validation_wires_checkpoint_preflight(
    ema: bool, tmp_path: Path
) -> None:
    trainer = _make_trainer(tmp_path)
    live_validator, ema_validator = _make_validators(trainer, tmp_path)
    trainer.full_validator = None if ema else live_validator
    trainer.ema_full_validator = ema_validator if ema else None
    validator = ema_validator if ema else live_validator
    previous_state = deepcopy(validator.state_store)
    _record_recovered_gradients(trainer)
    with (
        patch.object(
            validator,
            "evaluate_all_systems",
            return_value={validator.metric_key: 1.0},
        ),
        patch("torch.save", wraps=torch.save) as serialize,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        trainer.run_full_validation(step=0, display_step=1, learning_rate=1e-3)
    serialize.assert_not_called()
    assert validator.state_store == previous_state
    assert not validator.topk_records
    assert not list(tmp_path.glob("*.pt"))


def test_finite_best_checkpoints_serialize_topk_and_restart(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path)
    validators = _make_validators(trainer, tmp_path)
    for step, metric in ((1, 2.0), (2, 1.0)):
        for ema, validator in enumerate(validators):
            trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
            result = _validate(
                trainer, validator, step=step, metric=metric, ema=bool(ema)
            )
            checkpoint = torch.load(result.saved_best_path, weights_only=True)
            expected_weight = 2.0 if ema else 3.0
            assert torch.all(
                checkpoint["model"]["model.Default.weight"] == expected_weight
            )
            assert torch.all(trainer.checkpoints.wrapper.model["Default"].weight == 3.0)
            if not ema:
                assert checkpoint["model"]["_extra_state"]["train_infos"][
                    TOPK_RECORDS_INFO_KEY
                ] == [{"metric": metric, "step": step}]
            else:
                assert "optimizer" not in checkpoint
                assert EMA_CHECKPOINT_KEY not in checkpoint

    # A regular live checkpoint carries both validators' restart bookkeeping;
    # EMA-only deployment snapshots deliberately omit EMA/optimizer state.
    trainer.save_checkpoint(2)
    restart_path = trainer.ckpt_store.path_for(2)
    checkpoint = torch.load(restart_path, weights_only=True)
    expected_records = [{"metric": 1.0, "step": 2}]
    assert (
        checkpoint[EMA_CHECKPOINT_KEY][EMA_VALIDATION_STATE_KEY][TOPK_RECORDS_INFO_KEY]
        == expected_records
    )
    restarted = _make_trainer(tmp_path)
    restarted.wrapper.load_state_dict(checkpoint["model"])
    restarted.model_ema.load_state_dict(checkpoint[EMA_CHECKPOINT_KEY])
    for validator in _make_validators(restarted, tmp_path, restart=True):
        assert validator.state_store[TOPK_RECORDS_INFO_KEY] == expected_records
        assert [(record.metric, record.step) for record in validator.topk_records] == [
            (1.0, 2)
        ]
        paths = list(tmp_path.glob(f"{validator.best_checkpoint_prefix}-*.pt"))
        assert len(paths) == 1
        assert paths[0].name == f"{validator.best_checkpoint_prefix}-2.t-1.pt"


@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize(
    "no_save_reason", ["not_selected", "save_best_false", "not_due"]
)
def test_validation_without_save_keeps_accumulated_failure(
    ema: bool, no_save_reason: str, tmp_path: Path
) -> None:
    trainer = _make_trainer(tmp_path)
    validator = _make_validators(
        trainer, tmp_path, save_best=no_save_reason != "save_best_false"
    )[int(ema)]
    if no_save_reason == "not_selected":
        _validate(trainer, validator, step=1, metric=1.0, ema=ema)
    elif no_save_reason == "not_due":
        validator.validation_freq = 3
    _record_recovered_gradients(trainer)
    peak = trainer.nonfinite_grad_guard._peak_norm
    with (
        patch.object(
            trainer,
            "ensure_finite_gradients_for_checkpoint",
            wraps=trainer.ensure_finite_gradients_for_checkpoint,
        ) as prepare,
        patch("torch.save", wraps=torch.save) as serialize,
    ):
        result = _validate(trainer, validator, step=2, metric=2.0, ema=ema)
    assert result is None or result.saved_best_path is None
    prepare.assert_not_called()
    serialize.assert_not_called()
    assert trainer.nonfinite_grad_guard._peak_norm is peak
    with pytest.raises(RuntimeError, match="Non-finite gradient norm"):
        trainer.ensure_finite_gradients_for_checkpoint()


def test_regular_checkpoint_checks_once_for_live_and_ema(tmp_path: Path) -> None:
    trainer = _make_trainer(tmp_path)
    trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
    with patch.object(
        trainer.nonfinite_grad_guard,
        "raise_if_nonfinite",
        wraps=trainer.nonfinite_grad_guard.raise_if_nonfinite,
    ) as check:
        trainer.save_checkpoint(1)
    check.assert_called_once()
    assert trainer.ckpt_store.path_for(1).is_file()
    assert trainer.ema_ckpt_store.path_for(1).is_file()
    _record_recovered_gradients(trainer)
    with (
        patch.object(trainer.checkpoints, "collect") as collect,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        trainer.save_checkpoint(2)
    collect.assert_not_called()
    assert not trainer.ckpt_store.path_for(2).exists()
    assert not trainer.ema_ckpt_store.path_for(2).exists()


def _distributed_checkpoint_worker(rank: int, rendezvous: str, directory: str) -> None:
    """Run real Gloo and ZeRO-1 collection after a rank-local sticky failure."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        for stage in (0, 1):
            for boundary in ("live_best", "ema_best", "regular"):
                path = Path(directory) / f"{stage}-{boundary}"
                trainer = _make_trainer(path, rank=rank, stage=stage, distributed=True)
                assert trainer.checkpoint_is_collective
                ema = boundary == "ema_best"
                validator = _make_validators(trainer, path)[int(ema)]
                old_state = deepcopy(validator.state_store)

                def save(step: int) -> None:
                    if boundary == "regular":
                        trainer.save_checkpoint(step)
                    else:
                        trainer.full_validator = None if ema else validator
                        trainer.ema_full_validator = validator if ema else None
                        with patch.object(
                            validator,
                            "evaluate_all_systems",
                            return_value={validator.metric_key: 0.5},
                        ):
                            trainer.run_full_validation(
                                step=step - 1, display_step=step, learning_rate=1e-3
                            )

                # Rank 0 has no accumulated norm at all. It must still join
                # the preflight and see rank 1's historical failure before
                # any checkpoint state collection (in particular ZeRO).
                if rank == 1:
                    _record_recovered_gradients(trainer)
                with (
                    patch.object(
                        trainer.checkpoints,
                        "collect",
                        wraps=trainer.checkpoints.collect,
                    ) as collect,
                    patch("torch.save", wraps=torch.save) as serialize,
                    pytest.raises(RuntimeError, match="Non-finite gradient norm"),
                ):
                    save(1)
                collect.assert_not_called()
                serialize.assert_not_called()
                assert validator.state_store == old_state
                assert not validator.topk_records
                assert not list(path.glob("*.pt"))

                # A finite interval still saves normally. Materialize Adam
                # state so live saves exercise actual ZeRO consolidation.
                for parameter in trainer.wrapper.parameters():
                    parameter.grad = torch.ones_like(parameter)
                trainer.optimizer.step()
                trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
                with patch.object(
                    trainer.checkpoints,
                    "collect",
                    wraps=trainer.checkpoints.collect,
                ) as collect:
                    save(2)
                expected_calls = 2 if boundary == "regular" else 1
                if rank != 0:
                    if stage == 0:
                        expected_calls = 0
                    elif boundary == "regular":
                        # All ranks own a complete EMA replica under ZeRO-1.
                        expected_calls = 1
                assert collect.call_count == expected_calls
                if boundary != "regular":
                    # A tie at a later step cannot displace the earlier model.
                    with patch.object(
                        dist, "all_gather_object", wraps=dist.all_gather_object
                    ) as gather:
                        save(3)
                    gather.assert_not_called()
                if rank == 0:
                    checkpoint_path = (
                        trainer.ckpt_store.path_for(2)
                        if boundary == "regular"
                        else path / f"{validator.best_checkpoint_prefix}-2.t-1.pt"
                    )
                    checkpoint = torch.load(checkpoint_path, weights_only=True)
                    if ema:
                        assert "optimizer" not in checkpoint
                    else:
                        assert len(checkpoint["optimizer"]["state"]) == 2
                        progress = checkpoint[DATA_PROGRESS_CHECKPOINT_KEY]
                        assert progress["world_size"] == 2
                        assert len(progress["ranks"]) == 2
                    if boundary != "regular":
                        assert validator.state_store[TOPK_RECORDS_INFO_KEY] == [
                            {"metric": 0.5, "step": 2}
                        ]
                if boundary == "regular":
                    previous = {p: p.read_bytes() for p in path.glob("*.pt")}

                    def fail_ema(state: dict, target: Path, **kwargs: object) -> None:
                        if isinstance(state, dict) and set(state) == {"model"}:
                            target.write_bytes(b"partial")
                            raise OSError("incomplete EMA checkpoint")
                        original_save(state, target, **kwargs)

                    original_save = torch.save
                    with (
                        patch("torch.save", fail_ema),
                        pytest.raises(OSError if rank == 0 else RuntimeError),
                    ):
                        save(2)
                    assert {p: p.read_bytes() for p in path.glob("*.pt")} == previous
                dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_rank_local_failure_precedes_zero_checkpoint_collectives(
    tmp_path: Path,
) -> None:
    context = mp.spawn(
        _distributed_checkpoint_worker,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        join=False,
    )
    try:
        # A mismatched collective fails its process-group timeout; this outer
        # deadline also prevents a regression from wedging the test runner.
        if not context.join(timeout=90):
            if not context.join(timeout=30):
                pytest.fail("Checkpoint workers did not finish within 120 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join(timeout=10)
