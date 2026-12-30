# SPDX-License-Identifier: LGPL-3.0-or-later
import math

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
    label_atoms,
    mask_rows,
    safe_vector_norm,
    smooth_l1_error,
)
from deepmd.dpmodel.neighbor.graph.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.utils.version import (
    check_version_compatibility,
)


@Loss.register("population")
class PopulationLoss(Loss):
    r"""Supervise electron populations and spin per atom and per frame.

    The spin of each atom is the difference between its alpha and beta
    populations. Each term sums its component errors over the batch.
    For RMSE the sum is :math:`\sqrt{m}\|e\|_2` for the :math:`m` observed
    components, so duplicating a batch doubles the objective for every
    loss function. The two atomic terms are divided by the mean number
    of included atoms per frame. Totals have independent prefactors and
    are compared before pooling across frames.

    Parameters
    ----------
    starter_learning_rate : float
        The start and limit prefactors apply at this rate and at zero,
        respectively. Intermediate rates interpolate linearly.
    loss_func : str
        One of ``smooth_mae``, ``mae`` or ``rmse``.
    metric : list[str], optional
        Atomic population diagnostics, selected from ``mae`` and ``rmse``.
    beta : float
        Transition point for smooth L1. Zero gives the absolute error.
    start_pref_spin, limit_pref_spin : float
        Weights of atomic spin errors.
    start_pref_spin_total, limit_pref_spin_total : float
        Weights of frame spin errors.
    start_pref_pop, limit_pref_pop : float
        Weights of atomic population errors across both channels.
    start_pref_pop_alpha_total, limit_pref_pop_alpha_total : float
        Weights of total alpha population errors.
    start_pref_pop_beta_total, limit_pref_pop_beta_total : float
        Weights of total beta population errors.
    """

    def __init__(
        self,
        starter_learning_rate: float = 1.0,
        loss_func: str = "smooth_mae",
        metric: list[str] | None = None,
        beta: float = 1.0,
        start_pref_spin: float = 1.0,
        limit_pref_spin: float = 1.0,
        start_pref_spin_total: float = 1.0,
        limit_pref_spin_total: float = 1.0,
        start_pref_pop: float = 1.0,
        limit_pref_pop: float = 1.0,
        start_pref_pop_alpha_total: float = 1.0,
        limit_pref_pop_alpha_total: float = 1.0,
        start_pref_pop_beta_total: float = 1.0,
        limit_pref_pop_beta_total: float = 1.0,
    ) -> None:
        if not 0 < starter_learning_rate < math.inf:
            raise ValueError("starter_learning_rate must be finite and positive.")
        if loss_func not in ("smooth_mae", "mae", "rmse"):
            raise ValueError(f"Unknown population loss function: {loss_func!r}")
        check_smooth_l1_beta(beta)
        self.starter_learning_rate = starter_learning_rate
        self.loss_func = loss_func
        self.metric = ["mae"] if metric is None else list(metric)
        self.beta = beta
        self.prefactors = {
            "spin": (start_pref_spin, limit_pref_spin),
            "spin_total": (start_pref_spin_total, limit_pref_spin_total),
            "pop": (start_pref_pop, limit_pref_pop),
            "pop_alpha_total": (start_pref_pop_alpha_total, limit_pref_pop_alpha_total),
            "pop_beta_total": (start_pref_pop_beta_total, limit_pref_pop_beta_total),
        }
        for name, weights in self.prefactors.items():
            if not all(0 <= weight < math.inf for weight in weights):
                raise ValueError(f"Expected finite nonnegative weights for {name}.")

    @property
    def required_outputs(self) -> frozenset[str]:
        return frozenset({"population"})

    @property
    def supports_ragged_batches(self) -> bool:
        return True

    def _error_sum(self, residual: Array, count: Array) -> Array:
        xp = array_api_compat.array_namespace(residual)
        if self.loss_func == "smooth_mae":
            return xp.sum(smooth_l1_error(residual, self.beta))
        if self.loss_func == "mae":
            return xp.sum(absolute_error(residual))
        return safe_vector_norm(xp.reshape(residual, (-1,))) * xp.sqrt(count)

    def call(
        self,
        learning_rate: float,
        natoms: int,
        model_dict: dict[str, Array],
        label_dict: dict[str, Array],
        mae: bool = False,
    ) -> tuple[Array, dict[str, Array]]:
        """Compute the weighted objective and unweighted diagnostics."""
        if natoms <= 0:
            raise ValueError("natoms must be positive.")
        pred = model_dict["population"]
        xp = array_api_compat.array_namespace(pred)
        pred = xp.reshape(pred, (-1, 2))
        target = xp.reshape(label_dict["atom_population"], pred.shape)
        n_node = model_dict.get("n_node")
        if n_node is None:
            nframes = pred.shape[0] // natoms
            frame_id = None
        else:
            nframes = n_node.shape[0]
            frame_id = frame_id_from_n_node(n_node, n_total=pred.shape[0])

        frames = label_frames(label_dict)
        nodes = label_atoms(frames, model_dict.get("mask"), natoms, frame_id)
        pred = mask_rows(pred, nodes)
        target = mask_rows(target, nodes)
        diff = pred - target
        spin = pred[:, 0] - pred[:, 1]
        spin_target = target[:, 0] - target[:, 1]

        # Sum each observable before taking its residual. This preserves
        # the distinct rounding of spin and channel totals at exact fits.
        def totals(pop: Array, spin: Array) -> Array:
            values = xp.concat((pop, spin[:, None]), axis=1)
            if frame_id is None:
                return xp.sum(xp.reshape(values, (nframes, natoms, 3)), axis=1)
            return segment_sum(values, frame_id, nframes)

        predicted = totals(pred, spin)
        total_diff = predicted - totals(target, spin_target)

        def count(mask: Array | bool, size: int) -> Array:
            if isinstance(mask, bool):
                return xp.full(
                    (),
                    size if mask else 0,
                    dtype=diff.dtype,
                    device=array_api_compat.device(diff),
                )
            included = xp.astype(mask, diff.dtype, copy=False)
            return xp.sum(included) if included.ndim else included * size

        n_atoms = count(nodes, pred.shape[0])
        n_frames = count(frames, nframes)
        frame_count = xp.clip(n_frames, 1.0, None)
        mean_atoms = xp.clip(n_atoms / frame_count, 1.0, None)
        terms = {
            "spin": self._error_sum(spin - spin_target, n_atoms) / mean_atoms,
            "spin_total": self._error_sum(total_diff[:, 2], n_frames),
            "pop": self._error_sum(diff, 2 * n_atoms) / mean_atoms,
            "pop_alpha_total": self._error_sum(total_diff[:, 0], n_frames),
            "pop_beta_total": self._error_sum(total_diff[:, 1], n_frames),
        }
        ratio = learning_rate / self.starter_learning_rate
        loss = sum(
            (limit + (start - limit) * ratio) * terms[name]
            for name, (start, limit) in self.prefactors.items()
        )
        metrics = {"spin_total": xp.sum(predicted[:, 2]) / frame_count}
        metrics.update({f"{name}_loss": value for name, value in terms.items()})
        components = xp.clip(2 * n_atoms, 1.0, None)
        if "mae" in self.metric:
            metrics["mae"] = xp.sum(absolute_error(diff)) / components
        if "rmse" in self.metric:
            metrics["rmse"] = safe_vector_norm(xp.reshape(diff, (-1,))) / xp.sqrt(
                components
            )
        return loss, metrics

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Population errors count atoms and the mean total spin counts frames."""
        metrics = {"spin_total": Diagnostic("frame")}
        for name in self.prefactors:
            metrics[f"{name}_loss"] = Diagnostic("physical")
        for name in ("mae", "rmse"):
            if name in self.metric:
                metrics[name] = Diagnostic("atom")
        return metrics

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        return [
            DataRequirementItem(
                "atom_population", ndof=2, atomic=True, must=True, high_prec=True
            )
        ]

    def serialize(self) -> dict:
        data = {
            "@class": "PopulationLoss",
            "@version": 1,
            "starter_learning_rate": self.starter_learning_rate,
            "loss_func": self.loss_func,
            "metric": self.metric,
            "beta": self.beta,
        }
        for name, (start, limit) in self.prefactors.items():
            data[f"start_pref_{name}"] = start
            data[f"limit_pref_{name}"] = limit
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "PopulationLoss":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(**data)
