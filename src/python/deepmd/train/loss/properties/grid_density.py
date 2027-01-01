# SPDX-License-Identifier: LGPL-3.0-or-later
"""Supervision of electron densities at Cartesian query points."""

import array_api_compat

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
    ScheduledLoss,
    check_schedule,
    prefactor,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
    label_frames,
    mask_rows,
    observed_mean,
    supervised_sum,
    work_precision,
)
from deepmd.train.sampling.delivery.fields import (
    DENSITY_LABEL,
)


@Loss.register("grid_density")
class GridDensityLoss(ScheduledLoss):
    """Average squared density residuals over valid points, then over frames.

    The point mask records excluded query centers. An empty neighborhood
    still gives a valid prediction and contributes to the frame mean.
    """

    output_kind = "density"
    required_outputs = frozenset({"density"})

    def __init__(
        self,
        starter_learning_rate: float = 1.0,
        start_pref_d: float = 1.0,
        limit_pref_d: float = 1.0,
    ) -> None:
        check_schedule(starter_learning_rate, [(start_pref_d, limit_pref_d)])
        self.starter_learning_rate = starter_learning_rate
        self.start_pref_d = start_pref_d
        self.limit_pref_d = limit_pref_d

    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
        *,
        supervised_positions: dict[str, Array | bool] | None = None,
        report: BatchMetrics | None = None,
    ) -> tuple[Array, dict[str, Array]]:
        """Return the weighted objective and unweighted density errors."""
        pred = model_dict["density"]
        xp = array_api_compat.array_namespace(pred)
        pred = xp.reshape(pred, (pred.shape[0], -1))
        label = xp.reshape(label_dict["density"], pred.shape)
        frames = label_frames(label_dict)
        mask = model_dict.get("mask")
        residual = work_precision(pred) - work_precision(label)
        if mask is None:
            count = pred.shape[1]
            points = frames
            if getattr(frames, "ndim", 0):
                points = xp.broadcast_to(frames[:, None], pred.shape)
            residual = mask_rows(residual, frames)
        else:
            valid = xp.astype(xp.reshape(mask, pred.shape), xp.bool, copy=False)
            points = mask_rows(valid, frames, fill=False)
            residual = xp.where(points, residual, 0.0)
            count = xp.sum(xp.astype(points, residual.dtype), axis=1)
            frames = count > 0
            count = xp.clip(count, 1.0, None)
        if supervised_positions is not None:
            supervised_positions["density"] = points

        squared = xp.sum(xp.square(residual), axis=1) / count
        absolute = xp.sum(xp.abs(residual), axis=1) / count
        mse = observed_mean(squared, frames)
        mae_d = observed_mean(absolute, frames)
        ratio = learning_rate / self.starter_learning_rate
        weight = prefactor(self.start_pref_d, self.limit_pref_d, ratio)
        loss = supervised_sum([("density", weight * mse)], supervised_positions)
        if report is not None:
            report.add("rmse_d", squared, frames, "rms")
            report.add("mae_d", absolute, frames)
            report.add("rmse", squared * weight, frames, "rms")
        return loss, {"rmse": xp.sqrt(loss), "rmse_d": xp.sqrt(mse), "mae_d": mae_d}

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Each frame contributes a mean over its own valid query points."""
        schedule = (self.starter_learning_rate, self.start_pref_d, self.limit_pref_d)
        return {
            "rmse": Diagnostic("populated", convention=schedule, reduction="rms"),
            "rmse_d": Diagnostic("populated", reduction="rms"),
            "mae_d": Diagnostic("populated"),
        }

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Declare one mandatory density value per query point."""
        return [DENSITY_LABEL]
