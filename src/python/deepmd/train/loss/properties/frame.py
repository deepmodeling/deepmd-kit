# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.frames import (
    InvalidFrameError,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
    LossInputs,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
    absolute_error,
    frame_atom_counts,
    label_frames,
    mask_rows,
    observed_mean,
    safe_sqrt,
    smooth_l1_error,
    supervised_sum,
    work_precision,
)
from deepmd.train.options.loss import (
    check_smooth_l1_beta,
)
from deepmd.train.sampling.delivery.fields import (
    frame_label,
)

_PROPERTY_ERRORS = ("smooth_mae", "mae", "mse", "rmse", "mape")
_MAPE_OFFSET = 1.0e-3


@Loss.register("property")
class PropertyLoss(Loss):
    r"""Loss on property predictions.

    Residuals use label units unless explicit scales are supplied.
    Extensive properties are first divided by the number of included atoms.
    ``smooth_mae`` uses

    .. math::

       \ell_\beta(e)=\begin{cases}
       e^2/(2\beta),&|e|<\beta,\\
       |e|-\beta/2,&|e|\ge\beta.
       \end{cases}

    The other choices are the usual :math:`\sum|e|`, :math:`\sum e^2`,
    :math:`\sqrt{\langle e^2\rangle}`, and
    :math:`\langle |(y-\hat y)/(y+10^{-3})|\rangle`.

    Parameters
    ----------
    task_dim : int
        The output dimension of property fitting net.
    var_name : str
        The property variable name.
    loss_func : str
        The loss function: "smooth_mae", "mae", "mse", "rmse", "mape".
    metric : list[str]
        The metrics to report.
    beta : float
        Finite, nonnegative transition point for ``smooth_mae``. Zero gives
        the absolute error.
    out_std : list or None
        Optional finite, nonzero component scales for the objective. Diagnostics
        and MAPE always use the unscaled residuals.
    intensive : bool
        Whether the property is intensive.
    """

    output_kind = "property"

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> "PropertyLoss":
        """Read the property shape, field name and reduction from the model."""
        cls._check_output_kind(model)
        params.update(
            task_dim=model.get_task_dim(),
            var_name=model.get_var_name(),
            intensive=model.get_intensive(),
        )
        loss = cls(**params)
        if loss._uses_mape:
            types = model.atomic_model.contributing_types()
            if types is not None:
                loss._included_types = tuple(types)
        return loss

    def __init__(
        self,
        task_dim: int,
        var_name: str,
        loss_func: str = "smooth_mae",
        metric: list[str] | None = None,
        beta: float = 1.00,
        out_std: list | None = None,
        intensive: bool = False,
    ) -> None:
        check_smooth_l1_beta(beta)
        if out_std is not None:
            scales = np.asarray(out_std)
            if (
                scales.shape != (task_dim,)
                or scales.dtype.kind not in "iuf"
                or not (np.isfinite(scales) & (scales != 0)).all()
            ):
                raise ValueError(f"Expected {task_dim} finite, nonzero out_std scales.")
        metric = ["mae"] if metric is None else list(metric)
        for name in (loss_func, *metric):
            if name not in _PROPERTY_ERRORS:
                raise ValueError(f"Unknown property error {name!r}")
        self._uses_mape = loss_func == "mape" or "mape" in metric
        self._included_types: tuple[int, ...] | None = None
        self._label = frame_label(var_name, task_dim)
        self.task_dim = task_dim
        self.var_name = var_name
        self.required_outputs = frozenset((var_name,))
        self.loss_func = loss_func
        self.metric = metric
        self.beta = beta
        self.out_std = None if out_std is None else tuple(out_std)
        self.intensive = intensive

    @staticmethod
    def _observations(labels: dict[str, Any], key: str) -> Array | bool:
        # Required columns may be supplied directly without an availability flag.
        if "find_" + key in labels:
            return label_frames(labels, key)
        return label_frames(labels)

    def validate_batch(self, batch: dict[str, Any]) -> None:
        """Check normalized MAPE denominators while labels are on the host."""
        if not self._uses_mape:
            return
        targets = work_precision(batch[self._label.key]).reshape(-1, self.task_dim)
        valid = self._observations(batch, self._label.key)
        if not self.intensive or "atype" in batch:
            types = batch["atype"]
            included = (
                types >= 0
                if self._included_types is None
                else np.isin(types, self._included_types)
            )
            counts = included.sum(axis=1)
            valid = valid & (counts > 0)
        if not self.intensive:
            # Match the label precision used by the loss. Integer counts would
            # promote float32 targets to float64 before testing the offset.
            targets = targets / np.maximum(counts, 1).astype(targets.dtype)[:, None]
        singular = valid & np.any(targets == -_MAPE_OFFSET, axis=1)
        if singular.any():
            index = np.flatnonzero(singular)[0]
            raise InvalidFrameError(
                int(index),
                f"MAPE for {self.var_name!r} is undefined in batch frame {index} "
                f"at a normalized target of {-_MAPE_OFFSET}. Choose MAE instead.",
            )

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
        r"""Evaluate the configured property error.

        For extensive targets, both prediction and label are divided by the
        number of contributing atoms before the equations in :class:`PropertyLoss` are
        applied.
        """
        del learning_rate, mae
        var_name = self.var_name
        pred = work_precision(model_dict[var_name])
        xp = array_api_compat.array_namespace(pred)
        dev = array_api_compat.device(pred)
        label = work_precision(label_dict[var_name])
        frame_mask = self._observations(label_dict, var_name)
        if isinstance(model_dict, LossInputs):
            frame_mask = model_dict.observed(var_name, label, frame_mask)
        if not self.intensive or not isinstance(model_dict, LossInputs):
            counts = frame_atom_counts(
                model_dict, label.dtype if self._uses_mape else pred.dtype
            )
            if counts is not None:
                frame_mask = (counts > 0) & frame_mask
        if supervised_positions is not None:
            supervised_positions[var_name] = frame_mask
        pred = mask_rows(pred, frame_mask)
        label = mask_rows(xp.reshape(label, pred.shape), frame_mask)
        # Subtract before dividing to preserve exact fits when prediction
        # and label have different precision.
        residual = label - pred
        if not self.intensive:
            scale = (
                natoms
                if counts is None
                else xp.reshape(
                    xp.clip(counts, 1.0, None), (-1,) + (1,) * (pred.ndim - 1)
                )
            )
            residual = residual / scale
            if self._uses_mape:
                label = label / scale
        diff = residual
        if self.out_std is not None:
            diff = diff / xp.asarray(self.out_std, dtype=diff.dtype, device=dev)

        def error(name: str, value: Array, *, objective: bool) -> Array:
            if name == "mape":
                terms = absolute_error(residual / (label + _MAPE_OFFSET))
            elif name == "smooth_mae":
                terms = smooth_l1_error(value, self.beta)
            elif name == "mae":
                terms = absolute_error(value)
            else:
                terms = xp.square(value)
            if objective and name not in ("mape", "rmse"):
                return xp.sum(terms)
            if report is not None and not objective:
                report.add(name, terms, frame_mask, "rms" if name == "rmse" else "mean")
            mean = observed_mean(terms, frame_mask)
            return safe_sqrt(mean) if name == "rmse" else mean

        loss = error(self.loss_func, diff, objective=True)
        # Diagnostics are in the original units and always use means.
        metrics = {name: error(name, residual, objective=False) for name in self.metric}
        if not self.metric and report is not None:
            report.check_observations(var_name, residual)
        return supervised_sum([(var_name, loss)], supervised_positions), metrics

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Return the selected property metrics."""
        unit = "frame" if self.intensive else "populated"
        return {
            name: Diagnostic(
                unit,
                convention=(
                    self.var_name,
                    self.task_dim,
                    self.beta if name == "smooth_mae" else None,
                ),
                reduction="rms" if name == "rmse" else "mean",
            )
            for name in self.metric
        }

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        return [self._label]
