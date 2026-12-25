# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent resolution of the training-step schedule.

A run length is expressed either directly in optimizer steps
(``training.numb_steps``) or as a number of passes over the training data
(``training.numb_epoch`` for single-task runs, ``training.num_epoch_dict``
for multi-task runs).  Converting epochs into steps requires exactly one
backend-specific quantity, the epoch length of a task, which callers supply
through the ``epoch_length`` callback.  Validation of the mutually exclusive
options, the multi-task step split and the resulting task sampling weights
are shared by every backend.
"""

from __future__ import (
    annotations,
)

import logging
import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.utils.training_utils import (
    resolve_model_prob,
    resolve_model_prob_from_epochs,
)
from deepmd.loggers import (
    is_node_main_process,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )

log = logging.getLogger(__name__)

PHYSMUON_DEFAULT_START_RATIO: float = 0.2
PHYSMUON_DEFAULT_START_LR: float = 7.0e-5
_LR_SCAN_GRID_SIZE: int = 4097

__all__ = [
    "PHYSMUON_DEFAULT_START_LR",
    "PHYSMUON_DEFAULT_START_RATIO",
    "StepSchedule",
    "resolve_phys_muon_budget",
    "resolve_phys_muon_start_step",
    "resolve_step_schedule",
]


def _eval_lr_steps(lr_schedule: Any, steps: np.ndarray) -> np.ndarray:
    """Evaluate a DeePMD ``BaseLR`` schedule or step->float callable on ``steps``."""
    fn = lr_schedule.value if hasattr(lr_schedule, "value") else lr_schedule
    try:
        vals = np.asarray(fn(steps), dtype=np.float64)
        if vals.shape == steps.shape:
            return vals
    except Exception:
        pass
    return np.fromiter(
        (float(fn(int(s))) for s in steps),
        dtype=np.float64,
        count=len(steps),
    )


def resolve_phys_muon_budget(
    budget_cfg: Any,
    *,
    supported: bool = False,
) -> bool:
    """Resolve PhysMuon's ``budget`` config (``bool`` or ``'auto'``) for a topology."""
    if isinstance(budget_cfg, bool):
        return budget_cfg
    if isinstance(budget_cfg, str):
        if budget_cfg.lower() != "auto":
            raise ValueError(
                f"PhysMuon budget must be a bool or 'auto', got {budget_cfg!r}."
            )
        return bool(supported)
    raise ValueError(f"PhysMuon budget must be a bool or 'auto', got {budget_cfg!r}.")


def resolve_phys_muon_start_step(
    optimizer_params: Mapping[str, Any],
    num_steps: int,
    lr_schedule: Any | None = None,
    *,
    rank: int = 0,
) -> int:
    """Resolve PhysMuon's zero-based switch step from the run length and LR schedule.

    Priority:
    1. Explicit ``start_step`` overrides ``start_ratio`` and ``start_lr``.
    2. Otherwise, the switch step is the earliest step ``s >= round(num_steps * start_ratio)``
       from which the scheduled learning rate remains ``<= start_lr`` for the rest
       of training (when ``start_lr`` and ``lr_schedule`` are both active; spans
       exceeding 8,194 steps use a 4,097-point coarse-to-fine suffix-maximum scan).
       If the learning rate never drops to ``start_lr``, returns ``num_steps``
       (keeping PhysMuon in single-EMA HybridMuon mode) and emits a rank-0 warning.
    """
    step = optimizer_params.get("start_step")
    if step is not None:
        resolved = int(step)
        if resolved < 0:
            raise ValueError(f"start_step must be >= 0, got {resolved}.")
        return resolved

    ratio = float(optimizer_params.get("start_ratio", PHYSMUON_DEFAULT_START_RATIO))
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"start_ratio must be in [0, 1], got {ratio}.")
    start_lr_raw = optimizer_params.get("start_lr", PHYSMUON_DEFAULT_START_LR)
    start_lr: float | None
    if start_lr_raw is None:
        start_lr = None
    else:
        start_lr = float(start_lr_raw)
        if not math.isfinite(start_lr) or start_lr <= 0.0:
            raise ValueError(
                f"start_lr must be finite and > 0 (or null to disable), got {start_lr_raw}."
            )

    min_step = min(max(int(round(num_steps * ratio)), 0), max(int(num_steps), 0))
    if start_lr is None or lr_schedule is None or num_steps <= 0:
        return min_step
    if min_step >= num_steps:
        return int(num_steps)

    span = num_steps - min_step
    if span <= _LR_SCAN_GRID_SIZE * 2:
        steps = np.arange(min_step, num_steps, dtype=np.int64)
        lrs = _eval_lr_steps(lr_schedule, steps)
        suffix_max = np.maximum.accumulate(lrs[::-1])[::-1]
        qualifying = np.flatnonzero(suffix_max <= start_lr)
        if qualifying.size == 0:
            if is_node_main_process(rank):
                log.warning(
                    "PhysMuon start_lr=%.3g is never reached within num_steps=%d "
                    "(final scheduled lr=%.3g); keeping single-EMA HybridMuon updates "
                    "for the whole run (resolved start_step=%d). Set "
                    "optimizer.start_lr=null or an explicit optimizer.start_step to "
                    "force two-mode activation at higher learning rates.",
                    start_lr,
                    num_steps,
                    float(lrs[-1]),
                    num_steps,
                )
            return int(num_steps)
        resolved = int(steps[int(qualifying[0])])
    else:
        grid = np.unique(
            np.append(
                np.linspace(
                    min_step, num_steps - 1, _LR_SCAN_GRID_SIZE, dtype=np.int64
                ),
                num_steps - 1,
            )
        )
        grid_lrs = _eval_lr_steps(lr_schedule, grid)
        grid_suffix_max = np.maximum.accumulate(grid_lrs[::-1])[::-1]
        qualifying_grid = np.flatnonzero(grid_suffix_max <= start_lr)
        if qualifying_grid.size == 0:
            if is_node_main_process(rank):
                log.warning(
                    "PhysMuon start_lr=%.3g is never reached within num_steps=%d "
                    "(final scheduled lr=%.3g); keeping single-EMA HybridMuon updates "
                    "for the whole run (resolved start_step=%d). Set "
                    "optimizer.start_lr=null or an explicit optimizer.start_step to "
                    "force two-mode activation at higher learning rates.",
                    start_lr,
                    num_steps,
                    float(grid_lrs[-1]),
                    num_steps,
                )
            return int(num_steps)
        idx = int(qualifying_grid[0])
        lo = int(grid[idx - 1]) + 1 if idx > 0 else min_step
        hi = int(grid[min(idx + 1, len(grid) - 1)])
        fine_steps = np.arange(lo, hi + 1, dtype=np.int64)
        fine_lrs = _eval_lr_steps(lr_schedule, fine_steps)
        tail_max = float(grid_suffix_max[idx + 1]) if idx + 1 < len(grid) else -math.inf
        fine_suffix_max = np.maximum(
            np.maximum.accumulate(fine_lrs[::-1])[::-1],
            tail_max,
        )
        fine_qualifying = np.flatnonzero(fine_suffix_max <= start_lr)
        resolved = (
            int(fine_steps[int(fine_qualifying[0])])
            if fine_qualifying.size > 0
            else int(hi)
        )

    if is_node_main_process(rank):
        resolved_lr = float(
            _eval_lr_steps(lr_schedule, np.asarray([resolved], dtype=np.int64))[0]
        )
        log.info(
            "Resolved PhysMuon start_step=%d / %d (%.1f%%, scheduled lr=%.3g; "
            "start_ratio=%.3g, start_lr=%.3g).",
            resolved,
            num_steps,
            100.0 * resolved / num_steps,
            resolved_lr,
            ratio,
            start_lr,
        )
    return resolved


@dataclass(frozen=True)
class StepSchedule:
    """Resolved run length and task sampling weights.

    Attributes
    ----------
    num_steps : int
        Total number of optimizer steps of the run.
    model_prob : np.ndarray | None
        Probability of selecting each task at a training step, with shape
        ``(ntasks,)`` and ordered like the ``model_keys`` passed to
        :func:`resolve_step_schedule`.  ``None`` for single-task runs.
    """

    num_steps: int
    model_prob: np.ndarray | None = None


def resolve_step_schedule(
    training_params: Mapping[str, Any],
    *,
    multi_task: bool,
    model_keys: Sequence[str],
    training_data: Mapping[str, Any],
    epoch_length: Callable[[str], int],
    broadcast: Callable[[list[int]], Sequence[int]] | None = None,
    rank: int = 0,
) -> StepSchedule:
    """Resolve the run length and the task sampling weights.

    Parameters
    ----------
    training_params : Mapping[str, Any]
        The normalized ``training`` section.  ``numb_steps``, ``numb_epoch``,
        ``num_epoch_dict`` and ``model_prob`` are read from it.
    multi_task : bool
        Whether the run trains several task branches.  Single-task runs accept
        ``numb_epoch``, multi-task runs accept ``num_epoch_dict``.
    model_keys : Sequence[str]
        Task keys in the order used by the trainer.  Single-task runs pass the
        one key under which their data is registered.
    training_data : Mapping[str, Any]
        Training data of every task, keyed like ``model_keys``. Only consulted
        when multi-task sampling weights default to native data sizes:
        NumPy/HDF5 system counts or retained LMDB frame counts.
    epoch_length : Callable[[str], int]
        Maps a task key to the number of steps *this rank* performs during one
        epoch of that task.  Backends whose data pipeline is sharded across
        ranks report their per-rank batch count directly; backends that
        replicate the dataset on every rank divide the dataset-wide batch count
        by the world size, so that an epoch always denotes one pass over the
        whole dataset.
    broadcast : Callable[[list[int]], Sequence[int]], optional
        Replaces the epoch lengths by rank 0's values.  Epoch lengths follow
        from floating-point sampling weights and may otherwise differ by one
        unit across ranks, which would desynchronize the run length and
        deadlock later collective calls.
    rank : int, optional
        Global rank used for reporting when the launcher supplies no local rank.

    Returns
    -------
    StepSchedule
        The resolved run length and, for multi-task runs, the task sampling
        weights.

    Raises
    ------
    ValueError
        If the run length is unspecified, over-specified, or non-positive.
    """
    keys = list(model_keys)
    policy = training_params.get("model_prob_policy", "native_size")
    if policy not in ("native_size", "epoch_length"):
        raise ValueError(
            "training.model_prob_policy must be native_size or epoch_length"
        )
    if "model_prob_policy" in training_params and (not multi_task or len(keys) < 2):
        raise ValueError("training.model_prob_policy requires at least two tasks")
    num_steps = training_params.get("numb_steps")
    num_epoch = training_params.get("numb_epoch")
    num_epoch_dict = training_params.get("num_epoch_dict") or {}

    if not multi_task:
        if num_steps is not None and num_epoch is not None:
            raise ValueError(
                "training.numb_steps and training.num_epoch are mutually exclusive."
            )
        if num_steps is not None:
            return StepSchedule(num_steps=int(num_steps))
        if num_epoch is None:
            raise ValueError(
                "Either training.numb_steps or training.num_epoch must be set."
            )
        num_epoch = float(num_epoch)
        if not math.isfinite(num_epoch) or num_epoch <= 0.0:
            raise ValueError("training.numb_epoch must be finite and positive.")
        (total_numb_batch,) = _epoch_lengths(keys, epoch_length, broadcast)
        target = num_epoch * total_numb_batch
        if not math.isfinite(target):
            raise ValueError("Training step count must be finite.")
        steps = int(np.ceil(target))
        if is_node_main_process(rank):
            log.info(
                "Computed num_steps=%d from num_epoch=%s and total_numb_batch=%d.",
                steps,
                num_epoch,
                total_numb_batch,
            )
        return StepSchedule(num_steps=steps)

    if num_epoch_dict:
        if num_steps is not None:
            raise ValueError(
                "training.numb_steps and training.num_epoch_dict "
                "are mutually exclusive."
            )
        per_task_total = _epoch_lengths(keys, epoch_length, broadcast)
        model_prob, steps, per_task_steps = resolve_model_prob_from_epochs(
            keys,
            num_epoch_dict,
            np.asarray(per_task_total, dtype=np.float64),
        )
        if is_node_main_process(rank):
            log.info(
                "Computed model_prob=%s and num_steps=%d from num_epoch_dict=%s "
                "with per-task target steps: %s.",
                model_prob,
                steps,
                dict(num_epoch_dict),
                {k: int(np.ceil(v)) for k, v in per_task_steps.items()},
            )
        return StepSchedule(num_steps=steps, model_prob=model_prob)

    if num_steps is None:
        raise ValueError(
            "Either training.numb_steps (multi-task only) or "
            "training.num_epoch_dict must be set."
        )
    if policy == "epoch_length" and not training_params.get("model_prob"):
        lengths = np.asarray(
            _epoch_lengths(keys, epoch_length, broadcast), dtype=np.float64
        )
        model_prob = lengths / lengths.sum()
        if is_node_main_process(rank):
            log.info(
                "Computed model_prob=%s from nominal epoch lengths %s.",
                model_prob,
                lengths,
            )
        return StepSchedule(num_steps=int(num_steps), model_prob=model_prob)
    model_prob = resolve_model_prob(
        keys,
        training_params.get("model_prob"),
        training_data,
        rank=rank,
    )
    return StepSchedule(num_steps=int(num_steps), model_prob=model_prob)


def _epoch_lengths(
    model_keys: Sequence[str],
    epoch_length: Callable[[str], int],
    broadcast: Callable[[list[int]], Sequence[int]] | None,
) -> list[int]:
    """Collect the per-task epoch lengths agreed upon by every rank."""
    lengths = [int(epoch_length(model_key)) for model_key in model_keys]
    if broadcast is not None:
        lengths = [int(value) for value in broadcast(lengths)]
    for model_key, length in zip(model_keys, lengths, strict=True):
        if length <= 0:
            raise ValueError(
                f"Number of training batches per epoch must be positive for "
                f"task '{model_key}', got {length}."
            )
    return lengths
