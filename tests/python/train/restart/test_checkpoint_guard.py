# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoint preflight, validation ranking and publication failures."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    closing,
    contextmanager,
)
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
    TextIO,
)
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.metrics.reduction import (
    MetricTotal,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.progress import (
    EMA_CHECKPOINT_KEY,
)
from deepmd.train.progress.checkpoint import (
    TrainingProgress,
    TrainingSource,
    optimizer_parameters,
)
from deepmd.train.reporting.selection import (
    TOPK_RECORDS_INFO_KEY,
)

from ....cases.training.checkpoint_guard import (
    checkpoint_trainer,
    record_recovered_gradients,
    validate_candidate,
)


@pytest.fixture
def trainer(tmp_path: Path) -> Iterator[Trainer]:
    with closing(checkpoint_trainer(tmp_path)) as instance:
        yield instance


def test_optimizer_group_is_valid_before_the_first_update() -> None:
    """Empty moments after an overflow do not erase the optimizer's update rule."""
    from deepmd.train.update.hybrid_muon import (
        HybridMuonOptimizer,
    )
    from deepmd.train.update.optimizer import (
        OptimizerPlan,
    )

    model = torch.nn.Linear(2, 2)
    for kind, other in (("Adam", torch.optim.AdamW), ("AdamW", torch.optim.Adam)):
        config = {"type": kind, "adam_eps": 1e-8}
        for algorithm in (other, HybridMuonOptimizer):
            checkpoint = algorithm(model.parameters(), weight_decay=0.1).state_dict()
            with pytest.raises(ValueError, match=kind):
                OptimizerPlan(model, config, checkpoint=checkpoint)
        with pytest.raises(ValueError, match="adam_eps"):
            OptimizerPlan(model.half(), config)
        model.float()
        opt = getattr(torch.optim, kind)(model.parameters())
        model(torch.ones(2)).sum().backward()
        opt.step()
        for invalid in (float("nan"), -1, 1.5, [1.0]):
            checkpoint = opt.state_dict()
            checkpoint["state"][0]["step"] = torch.tensor(invalid)
            with pytest.raises(ValueError, match=r"step.*slot 0"):
                OptimizerPlan(model, config, checkpoint=checkpoint)


def test_restart_checks_order_and_aliases_before_sharding(tmp_path: Path) -> None:
    """An inactive head can lack moments, but its optimizer slot must stay in order."""
    peer = torch.nn.Linear(2, 2, bias=False, device="cpu")
    left = torch.nn.Linear(2, 2, device="cpu")
    right = torch.nn.Linear(2, 2, device="cpu")
    right.weight = left.weight
    left.register_buffer("mean", torch.zeros_like(left.bias))
    right.register_buffer("mean", left.mean)
    wrapper = ModelState({"peer": peer, "left": left, "right": right})
    parameters = optimizer_parameters(wrapper)
    optimizer = torch.optim.Adam(wrapper.parameters())
    left(torch.ones_like(left.bias)).sum().backward()
    optimizer.step()

    saved = optimizer.state_dict()
    source = TrainingSource(
        str(tmp_path / "shared.pt"),
        "restart",
        {},
        wrapper.state_dict(),
        progress=TrainingProgress(
            optimizer=saved,
            optimizer_parameters=parameters,
            scheduler_step=1,
        ),
    )
    source.validate_parameters(wrapper, parameters)
    initialized = TrainingSource(source.path, "init", {}, wrapper.state_dict())
    for key in ("mean", "weight"):
        name = "model.right." + key
        value = initialized.model_state[name]
        initialized.model_state[name] = value + 1
        with pytest.raises(ValueError, match=rf"left\.{key}.*right\.{key}"):
            initialized.validate_parameters(wrapper, parameters)
        initialized.model_state[name] = value.clone()
    initialized.validate_parameters(wrapper, parameters)
    slots = source.progress.optimizer["param_groups"][0]["params"]
    assert slots[3] not in source.progress.optimizer["state"]

    # Both bias tensors have the same shape. A swapped group would move
    # moments from the active head to the inactive one on a positional load.
    slots[2], slots[3] = slots[3], slots[2]
    with pytest.raises(ValueError, match="slot order"):
        source.validate_parameters(wrapper, parameters)
    slots[2], slots[3] = slots[3], slots[2]
    state = source.model_state
    shared = state["model.left.weight"]
    state["model.right.weight"] = shared + 1
    with pytest.raises(ValueError, match="sharing"):
        source.validate_parameters(wrapper, parameters)

    # Independent copies of one shared parameter are valid after a gather,
    # but a copy sharing storage with another slot would conflate updates.
    state["model.peer.weight"] = shared.clone()
    state["model.right.weight"] = shared.clone()
    source.validate_parameters(wrapper, parameters)
    state["model.right.weight"] = state["model.peer.weight"]
    with pytest.raises(ValueError, match="sharing"):
        source.validate_parameters(wrapper, parameters)


@pytest.mark.parametrize("ema", [False, True])
def test_best_checkpoint_rejects_prior_nan_without_publication(
    ema: bool, tmp_path: Path, trainer: Trainer
) -> None:
    validator = trainer.ema_full_validator if ema else trainer.full_validator
    old_path = validate_candidate(trainer, validator, step=1, metric=2.0, ema=ema)
    old_bytes = old_path.read_bytes()
    old_records = list(validator.topk_records)
    old_state = deepcopy(validator.state_store)
    record_recovered_gradients(trainer)

    with (
        patch.object(
            trainer.checkpoints,
            "collect",
            wraps=trainer.checkpoints.collect,
        ) as collect,
        patch("torch.save", wraps=torch.save) as serialize,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        validate_candidate(trainer, validator, step=2, metric=1.0, ema=ema)

    collect.assert_not_called()
    serialize.assert_not_called()
    assert validator.topk_records == old_records
    assert validator.state_store == old_state
    assert old_path.read_bytes() == old_bytes
    assert list(tmp_path.glob(f"{validator.store.prefix}.*.pt")) == [old_path]


def test_failed_best_write_keeps_previous_ranking(
    tmp_path: Path, trainer: Trainer
) -> None:
    validator = trainer.full_validator
    log = validator.full_val_file
    log.write_bytes(b"previous run\n")
    open_file = Path.open

    @contextmanager
    def fail_on_close(path: Path, *args: Any, **kwargs: Any) -> Iterator[TextIO]:
        with open_file(path, *args, **kwargs) as stream:
            yield stream
        if path.name == log.name:
            raise OSError("validation log close failed")

    def check_failed_log(step: int, metric: float) -> None:
        previous_log = log.read_bytes()
        previous_state = deepcopy(validator.state_store)
        previous_ranking = list(validator.topk_records)
        with (
            patch.object(Path, "open", fail_on_close),
            pytest.raises(OSError, match="validation log close failed"),
        ):
            validate_candidate(trainer, validator, step=step, metric=metric)
        assert log.read_bytes() == previous_log
        assert validator.state_store == previous_state
        assert validator.topk_records == previous_ranking

    check_failed_log(1, 2.0)
    assert not list(tmp_path.glob("*.pt"))
    old_path = validate_candidate(trainer, validator, step=1, metric=2.0)
    old_bytes = old_path.read_bytes()
    old_state = deepcopy(validator.state_store)

    def fail_after_partial_write(state: dict, path: Path) -> None:
        assert validator.state_store == old_state
        path.write_bytes(b"partial")
        raise OSError("checkpoint write failed")

    with (
        patch("torch.save", side_effect=fail_after_partial_write),
        pytest.raises(OSError, match="checkpoint write failed"),
    ):
        validate_candidate(trainer, validator, step=2, metric=1.0)
    assert validator.state_store == old_state
    check_failed_log(2, 1.0)
    assert old_path.read_bytes() == old_bytes
    assert list(tmp_path.glob("*.pt")) == [old_path]
    retried = validate_candidate(trainer, validator, step=2, metric=1.0)
    assert retried.is_file()
    assert log.read_text().count("# saved best checkpoint:") == 2


def test_finite_best_checkpoints_store_live_and_averaged_weights(
    trainer: Trainer,
) -> None:
    validators = (trainer.full_validator, trainer.ema_full_validator)
    for step, metric in ((1, 2.0), (2, 1.0)):
        for ema, validator in enumerate(validators):
            trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
            path = validate_candidate(
                trainer, validator, step=step, metric=metric, ema=bool(ema)
            )
            checkpoint = torch.load(path, weights_only=True)
            expected_weight = 2.0 if ema else 3.0
            for name, parameter in trainer.checkpoints.wrapper.named_parameters():
                assert torch.all(checkpoint["model"][name] == expected_weight)
                assert torch.all(parameter == 3.0)
            if not ema:
                (record,) = checkpoint["model"]["_extra_state"]["train_infos"][
                    TOPK_RECORDS_INFO_KEY
                ]
                assert (record["metric"], record["step"]) == (metric, step)
                assert record["file_id"] in path.name
            else:
                assert "optimizer" not in checkpoint
                assert EMA_CHECKPOINT_KEY not in checkpoint


@pytest.mark.parametrize(
    ("ema", "no_save_reason"),
    [(True, "not_selected"), (False, "save_best_false"), (False, "not_due")],
)
def test_validation_without_save_keeps_accumulated_failure(
    ema: bool, no_save_reason: str, trainer: Trainer
) -> None:
    validator = trainer.ema_full_validator if ema else trainer.full_validator
    validator.save_best = no_save_reason != "save_best_false"
    if no_save_reason == "not_selected":
        validate_candidate(trainer, validator, step=1, metric=1.0, ema=ema)
    elif no_save_reason == "not_due":
        validator.validation_freq = 3
    record_recovered_gradients(trainer)
    path = validate_candidate(trainer, validator, step=2, metric=2.0, ema=ema)
    assert path is None
    with pytest.raises(RuntimeError, match="Non-finite gradient norm"):
        trainer.ensure_finite_gradients_for_checkpoint()


def test_regular_checkpoint_checks_once_for_live_and_ema(trainer: Trainer) -> None:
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

    record_recovered_gradients(trainer)
    with (
        patch.object(trainer.checkpoints, "collect") as collect,
        pytest.raises(RuntimeError, match="Non-finite gradient norm"),
    ):
        trainer.save_checkpoint(2)
    collect.assert_not_called()
    assert not trainer.ckpt_store.path_for(2).exists()
    assert not trainer.ema_ckpt_store.path_for(2).exists()


def test_corrupt_staged_snapshot_keeps_previous_checkpoint(
    training_config: dict, tmp_path: Path
) -> None:
    """A readable archive can still be missing the optimizer's entire group."""
    from deepmd.train import (
        run,
    )

    training_config["training"].update(numb_steps=2, save_freq=1, max_ckpt_keep=1)
    save = torch.save

    def corrupt(state: dict, path: Path) -> None:
        if path.name == "model.ckpt-2.pt":
            state = {**state, "optimizer": {}}
        save(state, path)

    with patch("torch.save", corrupt), pytest.raises(ValueError, match="batch 2"):
        run(training_config)
    first = tmp_path / "model.ckpt-1.pt"
    assert first.is_file()
    assert not (tmp_path / "model.ckpt-2.pt").exists()
    result = run(training_config, restart="model.ckpt.pt")
    assert result.batches_consumed == result.updates_applied == 2


def test_joint_final_checkpoint_rolls_back_both_rankings(
    training_config: dict,
) -> None:
    """The last pointer switch fails after both new winners and logs are visible."""
    training_config["training"].update(
        numb_steps=2, save_freq=1, max_ckpt_keep=1, enable_ema=True, disp_training=False
    )
    training_config["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "full_val_start": 0.0,
        "validation_freq": 1,
        "save_best": True,
        "max_best_ckpt": 1,
    }
    trainer = Trainer(training_config)
    validators = trainer.full_validator, trainer.ema_full_validator
    previous = {}
    replace = Path.replace

    def inventory() -> dict[str, bytes]:
        return {
            file.name: file.read_bytes()
            for file in Path.cwd().iterdir()
            if file.is_file()
        }

    def reject_pointer(path: Path, destination: Path) -> Path:
        if destination.name == "checkpoint" and path.read_text().endswith("-2.pt"):
            assert all(
                list(Path.cwd().glob(f"{v.store.prefix}.*-2.t-1.pt"))
                for v in validators
            )
            raise OSError("failed final pointer")
        return replace(path, destination)

    with closing(trainer):
        trainer.on_train_begin()
        for step in (1, 2):
            scores = [{validators[0].metric_key: MetricTotal(float(3 - step), 1.0)}]
            for validator in validators:
                validator.batches = scores
                validator.compare = lambda batch: batch
            trainer.train_step(trainer.tasks["Default"], step - 1)
            with patch.object(
                trainer.checkpoints, "collect", wraps=trainer.checkpoints.collect
            ) as collect:
                if step == 1:
                    trainer._finish_step(step)
                    previous = inventory()
                else:
                    with (
                        patch.object(Path, "replace", reject_pointer),
                        pytest.raises(OSError, match="failed final"),
                    ):
                        trainer._finish_step(step)
                collect.assert_called_once()
        assert inventory() == previous
        for validator in validators:
            assert [item.step for item in validator.topk_records] == [1]
            assert validator.state_store[TOPK_RECORDS_INFO_KEY][0]["step"] == 1
        result = trainer._finish_step(2)
    with result.open() as stream:
        snapshot = torch.load(stream, map_location="cpu", weights_only=True)
    live = snapshot["model"]["_extra_state"]["train_infos"]
    averaged = snapshot["ema"]["validation_state"]
    for record, prefix in ((live, "model"), (averaged, "model_ema")):
        (winner,) = record[TOPK_RECORDS_INFO_KEY]
        assert winner["step"] == 2
        (ranked,) = Path.cwd().glob(f"*.{winner['file_id']}-2.t-1.pt")
        numbered = Path(f"{prefix}.ckpt-2.pt")
        assert ranked.read_bytes() == numbered.read_bytes()
        assert not ranked.samefile(numbered)


def test_checkpoint_rejects_nonfinite_update(trainer: Trainer) -> None:
    """A finite gradient can still overflow a stored moment or model parameter."""
    parameter = next(p for p in trainer.wrapper.parameters() if p.requires_grad)
    parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    for value in (trainer.optimizer.state[parameter]["exp_avg_sq"], parameter.detach()):
        value.fill_(float("inf"))
        with pytest.raises(RuntimeError, match="Non-finite"):
            trainer.save_checkpoint(1)
        assert not trainer.ckpt_store.path_for(1).exists()
        value.zero_()


def test_best_live_checkpoint_rejects_nonfinite_ema(trainer: Trainer) -> None:
    """The best live checkpoint also carries the shadows needed for restart."""
    validator = trainer.full_validator
    next(iter(trainer.model_ema.shadow_params.values())).fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        validate_candidate(trainer, validator, step=1, metric=1.0)
    assert not validator.topk_records
    assert not list(validator.store.directory.glob("*.pt"))
