# SPDX-License-Identifier: LGPL-3.0-or-later
"""Real training checkpoint writers with controllable live and averaged weights."""

from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
)

import torch

from deepmd.metrics.reduction import (
    MetricTotal,
)
from deepmd.train.loop import (
    Trainer,
)
from deepmd.train.progress.storage import (
    checkpoint_files,
)
from deepmd.train.reporting.selection import (
    FullValidationResult,
    FullValidator,
    propose_validations,
)
from deepmd.train.workflow import (
    resolve_training,
)

from .config import (
    _make_config,
)


def checkpoint_trainer(directory: Path, *, stage: int = 0) -> Trainer:
    """Keep distinct live and averaged weights through the real publication path."""
    config = _make_config(numb_steps=10)
    config["training"].update(
        save_ckpt=str(directory / "model.ckpt"),
        disp_file=str(directory / "lcurve.out"),
        enable_ema=True,
        zero_stage=stage,
    )
    config["validating"] = {
        "full_validation": True,
        "ema_full_validation": True,
        "validation_freq": 1,
        "full_val_start": 0.0,
        "full_val_file": str(directory / "val.log"),
    }
    trainer = Trainer(*resolve_training(config), compute_neighbor_stats=False)
    with torch.no_grad():
        for parameter in trainer.wrapper.parameters():
            parameter.fill_(3.0)
        for shadow in trainer.model_ema.shadow_params.values():
            shadow.fill_(2.0)
    return trainer


def validate_candidate(
    trainer: Trainer,
    validator: FullValidator,
    *,
    step: int,
    metric: float,
    ema: bool = False,
) -> Path | None:
    """Rank one known error through the trainer and locate a saved candidate."""
    trainer.full_validator = None if ema else validator
    trainer.ema_full_validator = validator if ema else None
    total = (
        MetricTotal(metric * metric, 1.0, "rms")
        if validator.report.selected.kind == "RMSE"
        else MetricTotal(metric, 1.0, "mean")
    )
    validator.batches = (None,)
    validator.compare = lambda _: {validator.metric_key: total}
    trainer._finish_step(step)
    return next(
        validator.store.directory.glob(f"{validator.store.prefix}.*-{step}.t-1.pt"),
        None,
    )


def publish_validation(
    validator: FullValidator, step: int, content: str = ""
) -> FullValidationResult:
    """Exercise the real ranking and log commit with controlled checkpoint bytes."""
    with ExitStack() as workspace:
        report = propose_validations((validator,), step, workspace)[validator]
        assert report is not None and report.result is not None
        with checkpoint_files((), step, reports=(report,)):
            if report.path is not None:
                torch.save(
                    {
                        "model": {"_extra_state": {"train_infos": report.state}},
                        "payload": content,
                    },
                    report.path,
                )
        report.commit()
        return report.result


def record_recovered_gradients(trainer: Trainer) -> None:
    """A later finite gradient must not hide the earlier failed training step."""
    trainer.nonfinite_grad_guard.update(torch.tensor(float("nan"), device="cpu"))
    for parameter in trainer.wrapper.parameters():
        parameter.grad = torch.ones_like(parameter)
    trainer.nonfinite_grad_guard.update(torch.tensor(1.0, device="cpu"))
