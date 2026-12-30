# SPDX-License-Identifier: LGPL-3.0-or-later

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
from deepmd.evaluation.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
)
from deepmd.train.loss.reduction import (
    absolute_error,
    frame_atom_counts,
    mask_rows,
    observed_mean,
    safe_sqrt,
    smooth_l1_error,
)


@Loss.register("property")
class PropertyLoss(Loss):
    r"""Loss on property predictions.

    Except for MAPE, the residual is evaluated in normalized property space,

    .. math::

       e_k=\frac{y_k-\hat y_k}{s_k}.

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
    out_std : list or None
        Nonzero scales for normalization. ``None`` uses the standard
        deviations from ``model_dict["_out_std"]`` when available. A
        missing scale or a constant column uses unit scale.
    intensive : bool
        Whether the property is intensive.
    """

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
        if out_std is not None and 0.0 in out_std:
            raise ValueError("Explicit out_std must contain only nonzero scales.")
        if metric is None:
            metric = ["mae"]
        self.task_dim = task_dim
        self.var_name = var_name
        self.loss_func = loss_func
        self.metric = metric
        self.beta = beta
        self.out_std = out_std
        self.intensive = intensive

    @property
    def required_outputs(self) -> frozenset[str]:
        """The objective reads the frame property under its configured name."""
        return frozenset((self.var_name,))

    def __call__(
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
        frame_mask = label_frames(label_dict)
        counts = None
        if not self.intensive:
            counts = frame_atom_counts(model_dict, pred.dtype)
            if counts is not None:
                frame_mask = (counts > 0) & frame_mask
        pred = mask_rows(pred, frame_mask)
        label = mask_rows(xp.reshape(label_dict[var_name], pred.shape), frame_mask)
        if not self.intensive:
            scale = (
                natoms
                if counts is None
                else xp.reshape(
                    xp.clip(counts, 1.0, None), (-1,) + (1,) * (pred.ndim - 1)
                )
            )
            pred = pred / scale
            label = label / scale

        # A common output bias cancels. Taking the difference first also
        # preserves small residuals when the offset is large.
        residual = label - pred
        diff = residual
        if self.out_std is not None:
            diff = diff / xp.asarray(self.out_std, dtype=pred.dtype, device=dev)
        elif "_out_std" in model_dict:
            # Constant columns retain unit weight.
            std = model_dict["_out_std"]
            diff = diff / xp.where(
                std == 0, 1.0, xp.astype(std, pred.dtype, copy=False)
            )

        def error(name: str, value: Array, *, objective: bool) -> Array:
            if name == "rmse":
                return safe_sqrt(observed_mean(xp.square(value), frame_mask))
            if name == "mape":
                return observed_mean(
                    absolute_error(residual / (label + 1e-3)), frame_mask
                )
            if name == "smooth_mae":
                terms = smooth_l1_error(value, self.beta)
            elif name == "mae":
                terms = absolute_error(value)
            elif name == "mse":
                terms = xp.square(value)
            else:
                raise ValueError(f"Unknown property error {name!r}")
            return xp.sum(terms) if objective else observed_mean(terms, frame_mask)

        loss = error(self.loss_func, diff, objective=True)
        # Diagnostics are in the original units and always use means.
        metrics = {name: error(name, residual, objective=False) for name in self.metric}
        return loss, metrics

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Return the selected property metrics."""
        unit = "frame" if self.intensive else "populated"
        return dict.fromkeys(self.metric, Diagnostic(unit))

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        return [
            DataRequirementItem(self.var_name, self.task_dim, must=True, high_prec=True)
        ]
