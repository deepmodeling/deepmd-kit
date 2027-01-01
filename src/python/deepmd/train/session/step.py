# SPDX-License-Identifier: LGPL-3.0-or-later
"""One training attempt from data consumption through global commit."""

from __future__ import (
    annotations,
)

from contextlib import (
    nullcontext,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.runtime import (
    env,
)
from deepmd.train.gradients.clipping import (
    clip_grad_norm_,
    prepare_gradient_scale_,
)
from deepmd.train.optimizer.plan import (
    apply_update,
)
from deepmd.train.session.parallel import (
    synchronize_contact_edges,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    from deepmd.train.gradients.reduction import (
        GradientReduction,
    )
    from deepmd.train.session.loop import (
        Trainer,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )


@dataclass
class TrainStepResult:
    """Outcome of one training batch.

    The zero-based step counts consumed batches. A rejected update advances
    this clock but contributes no training metrics. The learning rate is the
    value supplied to the loss on that batch. The detached scalar
    ``train_results`` describe the forward pass before the parameter update.
    Display reporting and interval averaging retain only the per-metric
    availability flags. Neither requires a host read until display.
    """

    task_key: str
    step: int
    learning_rate: float
    train_results: Mapping[str, Any] | None = None
    step_applied: bool = True
    available: Mapping[str, Any] | None = None

    def display_metrics(self) -> Mapping[str, Any]:
        """Return detached metrics when the current batch needs reporting."""
        if self.train_results is None:
            raise RuntimeError("train_step did not return the metrics for display.")
        return self.train_results


@torch.compiler.disable
def apply_gradients(trainer: Trainer, *, scaled: bool = False) -> bool:
    """Apply the gradient once and report whether the optimizer committed."""
    # A replicated gradient of zero counts as participation. A completely
    # inactive parameter set leaves all optimizer and scaling clocks still.
    if not any(p.grad is not None for p in trainer._step_parameters):
        return False
    local = trainer._deferred_optimizer
    # Below unit loss scale, finite gradients can overflow their storage
    # dtype during unscaling. Clipping must not hide that failure.
    fused = (
        scaled
        and local is not None
        and not trainer.training_amp.scaler.amplifies_gradients
    )
    if scaled and not fused:
        overflow = trainer.training_amp.scaler.unscale_gradients_(
            trainer._step_parameters
        )
        trainer.training_amp.scaler.record_overflow(overflow)
        if not trainer.training_amp.scaler.finish_update():
            return False
    skip = None
    if local is not None:
        norm, scale = prepare_gradient_scale_(
            trainer._step_parameters,
            trainer.gradient_max_norm,
            loss_scale=trainer.training_amp.scaler.device_scale() if fused else None,
            synchronize=trainer.is_distributed,
        )
        if fused:
            skip = trainer.training_amp.scaler.record_overflow(~torch.isfinite(norm))
        local.set_next_grad_scale(scale, skip)
    else:
        clip_grad_norm_(
            trainer._step_parameters,
            trainer.gradient_max_norm,
            synchronize=trainer.is_distributed,
        )
    try:
        apply_update(trainer.optimizer, synchronize=trainer.is_distributed)
    finally:
        if local is not None:
            local.set_next_grad_scale(None)
    if trainer.model_ema is not None:
        trainer.model_ema.update(skip)
    if fused and not trainer.training_amp.scaler.finish_update():
        return False
    return True


def _distributed_update(trainer: Trainer, reduction: GradientReduction) -> bool:
    """Average unscaled gradients only after all ranks accept the step."""
    overflow, active, flags = reduction.decision()
    rows = trainer._element_rows.select(flags, device=env.DEVICE)
    if not any(
        used and (p not in rows or len(rows[p]))
        for p, used in zip(reduction.parameters, active, strict=True)
    ):
        return False
    if overflow is not None:
        trainer.training_amp.scaler.record_overflow(overflow)
        if not trainer.training_amp.scaler.finish_update():
            return False
    reduction.average(active, rows)
    return apply_gradients(trainer)


def attempt(
    trainer: Trainer, task: TrainingTask, step: int, *, switching: bool
) -> TrainStepResult:
    """Read, differentiate and commit one batch on all participating ranks."""
    task_key = task.key
    rate = trainer.learning_rate
    reduction = trainer._reduction
    context = reduction.local_step() if reduction is not None else nullcontext()
    with context as row_flags:
        batch = trainer.next_batch(is_train=True, task_key=task_key)
        if trainer._prefetch is not None:
            trainer._prefetch.prepare(batch)
        if (
            trainer._prefetch is not None
            and not switching
            and trainer._prefetch.can_overlap
            and trainer._can_prefetch(step)
        ):
            trainer._prefetch.submit()
        report = None
        if trainer._should_display(step + 1) or (
            trainer.display_in_training and trainer.disp_avg and trainer.disp_freq > 0
        ):
            if trainer.rank_metrics is not None:
                report = "totals"
            elif trainer.rank == 0:
                report = "step"
        geometries = trainer._element_rows.geometries(task_key)
        draws = task.training_evaluator.computation.draw_mat(
            batch.inputs["coord"], batch.frames
        )
        with trainer._training_context(task_key):
            loss, train_metrics, diagnostics, positions = trainer.wrapper(
                **batch.inputs,
                cur_lr=rate,
                label=batch.labels,
                task_key=task_key,
                collect_metrics=report,
                mat_draws=draws,
                geometries=geometries,
            )
            scaled = (
                loss.requires_grad
                and trainer.training_amp.scaler is not None
                and task.training_evaluator.computation.training_autocast
                and task.loss.hessian_method is None
            )
            if loss.requires_grad:
                objective = trainer.training_amp.scaler.scale(loss) if scaled else loss
                objective.backward()
        if trainer._prefetch is not None:
            trainer._prefetch.mark_backward()
            if scaled or reduction is not None:
                trainer._prefetch.observe_overlap()
        if loss.requires_grad:
            trainer._element_rows.mark(
                row_flags,
                task_key,
                batch.inputs["atype"],
                batch.inputs.get("n_node"),
                positions,
                draws,
                geometries,
                charge_spin=batch.inputs.get("charge_spin"),
                grid=batch.inputs.get("grid"),
            )
        if reduction is not None:
            participating = any(p.grad is not None for p in trainer._step_parameters)
            overflow = (
                trainer.training_amp.scaler.unscale_gradients_(trainer._step_parameters)
                if scaled and participating
                else None
            )
            reduction.prepare(loss, overflow)

    if reduction is None:
        step_applied = apply_gradients(trainer, scaled=scaled)
        if trainer._prefetch is not None and not scaled:
            trainer._prefetch.observe_overlap()
    else:
        step_applied = _distributed_update(trainer, reduction)
    if trainer.is_distributed and trainer._contact_clamps:
        synchronize_contact_edges(trainer._contact_clamps)
    trainer.clock.commit(step_applied)
    if step_applied:
        trainer._set_learning_rate()
    available = None
    if step_applied and report:
        assert diagnostics is not None
        if trainer.rank_metrics is not None:
            trainer.rank_metrics.add(task_key, diagnostics.totals)
        else:
            available = diagnostics.available
    return TrainStepResult(
        task_key=task_key,
        step=step,
        learning_rate=rate,
        step_applied=step_applied,
        available=available,
        train_results=train_metrics
        if step_applied and report and trainer.rank == 0
        else None,
    )
