# SPDX-License-Identifier: LGPL-3.0-or-later
"""Supervision of electron densities at Cartesian query points."""

import array_api_compat

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
    prefactor,
)
from deepmd.train.loss.reduction import (
    mask_rows,
    observed_mean,
)


@Loss.register("grid_density")
class GridDensityLoss(Loss):
    """Average squared density residuals over valid points, then over frames.

    The point mask records excluded query centers. An empty neighborhood
    still gives a valid prediction and contributes to the frame mean.
    """

    required_outputs = frozenset({"density"})

    def __init__(
        self,
        starter_learning_rate: float = 1.0,
        start_pref_d: float = 1.0,
        limit_pref_d: float = 1.0,
    ) -> None:
        self.starter_learning_rate = starter_learning_rate
        self.start_pref_d = start_pref_d
        self.limit_pref_d = limit_pref_d
        self.has_d = start_pref_d != 0.0 or limit_pref_d != 0.0

    def __call__(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Return the weighted objective and unweighted density errors."""
        pred = model_dict["density"]
        xp = array_api_compat.array_namespace(pred)
        if not self.has_d:
            zero = xp.sum(pred) * 0.0
            return zero, {"rmse": zero}

        pred = xp.reshape(pred, (pred.shape[0], -1))
        label = xp.reshape(label_dict["density"], pred.shape)
        frames = label_frames(label_dict)
        residual = mask_rows(pred - label, frames)
        if xp.finfo(residual.dtype).bits < 32:
            residual = xp.astype(residual, xp.float32)
        mask = model_dict.get("mask")
        if mask is None:
            count = pred.shape[1]
        else:
            valid = xp.astype(xp.reshape(mask, pred.shape), xp.bool, copy=False)
            residual = xp.where(valid, residual, 0.0)
            count = xp.sum(xp.astype(valid, residual.dtype), axis=1)
            frames = (count > 0) & frames
            count = xp.clip(count, 1.0, None)

        mse = observed_mean(xp.sum(xp.square(residual), axis=1) / count, frames)
        mae_d = observed_mean(xp.sum(xp.abs(residual), axis=1) / count, frames)
        ratio = learning_rate / self.starter_learning_rate
        weight = prefactor(self.start_pref_d, self.limit_pref_d, ratio)
        loss = weight * mse
        return loss, {"rmse": xp.sqrt(loss), "rmse_d": xp.sqrt(mse), "mae_d": mae_d}

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Each frame contributes a mean over its own valid query points."""
        names = ("rmse", "rmse_d", "mae_d") if self.has_d else ("rmse",)
        return dict.fromkeys(names, Diagnostic("populated"))

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Declare one mandatory density value per query point."""
        if not self.has_d:
            return []
        return [
            DataRequirementItem(
                "density",
                ndof=1,
                atomic=False,
                must=True,
                high_prec=True,
                special_shape="frame_major",
            )
        ]
