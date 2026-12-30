# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import array_api_compat

from deepmd.config.loss import (
    check_smooth_l1_beta,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.loss.reduction import (
    absolute_error,
    frame_atom_counts,
    mask_rows,
    observed_mean,
    smooth_l1_error,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


@Loss.register("property")
class PropertyLoss(Loss):
    r"""Loss on property predictions.

    Except for MAPE, the residual is evaluated in normalized property space,

    .. math::

       e_k=\frac{y_k-b_k}{s_k}-\frac{\hat y_k-b_k}{s_k}.

    Extensive properties are first divided by the number of real atoms.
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
    out_bias : list or None
        Bias for normalization. ``None`` reads ``model_dict["_out_bias"]``
        when provided, otherwise zero.
    out_std : list or None
        Nonzero scales for normalization. ``None`` uses the standard
        deviations from ``model_dict["_out_std"]`` when available. A
        missing scale or a constant column uses unit scale.
    intensive : bool
        Whether the property is intensive.
    **kwargs
        Other keyword arguments.
    """

    def __init__(
        self,
        task_dim: int,
        var_name: str,
        loss_func: str = "smooth_mae",
        metric: list[str] | None = None,
        beta: float = 1.00,
        out_bias: list | None = None,
        out_std: list | None = None,
        intensive: bool = False,
        **kwargs: Any,
    ) -> None:
        check_smooth_l1_beta(beta)
        if out_std is not None and 0.0 in out_std:
            raise ValueError("Explicit out_std must contain only nonzero scales.")
        if metric is None:
            metric = ["mae"]
        self.task_dim = task_dim
        self.var_name = var_name
        self.loss_func = loss_func
        self.metric = metric
        self.beta = beta
        self.out_bias = out_bias
        self.out_std = out_std
        self.intensive = intensive

    @property
    def required_outputs(self) -> frozenset[str]:
        """The objective reads the frame property under its configured name."""
        return frozenset((self.var_name,))

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        r"""Evaluate the configured normalized property error.

        For extensive targets, both prediction and label are divided by the
        real atom count before the equations in :class:`PropertyLoss` are
        applied.
        """
        del learning_rate, mae
        var_name = self.var_name
        pred = model_dict[var_name]
        xp = array_api_compat.array_namespace(pred)
        dev = array_api_compat.device(pred)
        # Property labels are mandatory. Only static padding frames are absent.
        frame_mask = label_frames(label_dict)
        pred = mask_rows(pred, frame_mask)
        label = mask_rows(xp.reshape(label_dict[var_name], pred.shape), frame_mask)

        if not self.intensive:
            counts = frame_atom_counts(model_dict, pred.dtype)
            if counts is None:
                scale = natoms
            else:
                scale = xp.reshape(
                    xp.where(counts > 0, counts, 1.0),
                    (-1,) + (1,) * (pred.ndim - 1),
                )
            pred = pred / scale
            label = label / scale

        if self.out_std is not None:
            out_std = xp.asarray(self.out_std, dtype=pred.dtype, device=dev)
        elif "_out_std" in model_dict:
            # Identify constant columns in the precision of the stored
            # statistics. The atomic model retains their zero output scale.
            std = model_dict["_out_std"]
            out_std = xp.where(std == 0, 1.0, xp.astype(std, pred.dtype, copy=False))
        else:
            out_std = xp.ones((self.task_dim,), dtype=pred.dtype, device=dev)
        if self.out_bias is not None:
            out_bias = xp.asarray(self.out_bias, dtype=pred.dtype, device=dev)
        elif "_out_bias" in model_dict:
            out_bias = xp.astype(model_dict["_out_bias"], pred.dtype)
        else:
            out_bias = xp.zeros((self.task_dim,), dtype=pred.dtype, device=dev)

        loss = xp.zeros((), dtype=pred.dtype, device=dev)
        more_loss = {}

        norm_pred = (pred - out_bias) / out_std
        norm_label = (label - out_bias) / out_std
        diff = norm_label - norm_pred

        def root_mean_square(value: Array) -> Array:
            mean_square = observed_mean(xp.square(value), frame_mask)
            zero = mean_square == 0
            safe_square = xp.where(zero, xp.ones_like(mean_square), mean_square)
            return xp.where(zero, xp.zeros_like(mean_square), xp.sqrt(safe_square))

        if self.loss_func == "smooth_mae":
            loss = loss + xp.sum(smooth_l1_error(diff, self.beta))
        elif self.loss_func == "mae":
            loss = loss + xp.sum(absolute_error(diff))
        elif self.loss_func == "mse":
            loss = loss + xp.sum(xp.square(diff))
        elif self.loss_func == "rmse":
            loss = loss + root_mean_square(diff)
        elif self.loss_func == "mape":
            loss = loss + observed_mean(
                absolute_error((label - pred) / (label + 1e-3)), frame_mask
            )
        else:
            raise RuntimeError(f"Unknown loss function : {self.loss_func}")

        # metrics (computed on un-normalized values)
        if "smooth_mae" in self.metric:
            more_loss["smooth_mae"] = observed_mean(
                smooth_l1_error(label - pred, self.beta), frame_mask
            )
        if "mae" in self.metric:
            more_loss["mae"] = observed_mean(absolute_error(label - pred), frame_mask)
        if "mse" in self.metric:
            more_loss["mse"] = observed_mean(xp.square(label - pred), frame_mask)
        if "rmse" in self.metric:
            more_loss["rmse"] = root_mean_square(label - pred)
        if "mape" in self.metric:
            more_loss["mape"] = observed_mean(
                absolute_error((label - pred) / (label + 1e-3)), frame_mask
            )

        return loss, more_loss

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Return the selected property metrics."""
        return {
            name: Diagnostic("frame")
            for name in ("smooth_mae", "mae", "mse", "rmse", "mape")
            if name in self.metric
        }

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        label_requirement = []
        label_requirement.append(
            DataRequirementItem(
                self.var_name,
                ndof=self.task_dim,
                atomic=False,
                must=True,
                high_prec=True,
            )
        )
        return label_requirement

    def serialize(self) -> dict:
        """Serialize the loss module."""
        return {
            "@class": "PropertyLoss",
            "@version": 1,
            "task_dim": self.task_dim,
            "var_name": self.var_name,
            "loss_func": self.loss_func,
            "metric": self.metric,
            "beta": self.beta,
            "out_bias": self.out_bias,
            "out_std": self.out_std,
            "intensive": self.intensive,
        }

    @classmethod
    def deserialize(cls, data: dict) -> "PropertyLoss":
        """Deserialize the loss module."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
