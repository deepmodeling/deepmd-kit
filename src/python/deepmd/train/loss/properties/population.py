# SPDX-License-Identifier: LGPL-3.0-or-later

import array_api_compat

from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
)
from deepmd.tensors.array_api import (
    Array,
)
from deepmd.tensors.segments import (
    segment_sum,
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
    absolute_error,
    frame_atom_counts,
    label_atoms,
    label_frames,
    mask_rows,
    record_atoms,
    safe_vector_norm,
    smooth_l1_error,
    supervised_sum,
)
from deepmd.train.options.loss import (
    check_smooth_l1_beta,
)
from deepmd.train.sampling.delivery.fields import (
    POPULATION_LABEL,
)


@Loss.register("population")
class PopulationLoss(ScheduledLoss):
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

    output_kind = "population"
    required_outputs = frozenset({"population"})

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
        if loss_func not in ("smooth_mae", "mae", "rmse"):
            raise ValueError(f"Unknown population loss function: {loss_func!r}")
        check_smooth_l1_beta(beta)
        self.starter_learning_rate = starter_learning_rate
        self.loss_func = loss_func
        self.metric = ["mae"] if metric is None else list(metric)
        for name in self.metric:
            if name not in ("mae", "rmse"):
                raise ValueError(f"Unknown population metric {name!r}")
        self.beta = beta
        self.prefactors = {
            "spin": (start_pref_spin, limit_pref_spin),
            "spin_total": (start_pref_spin_total, limit_pref_spin_total),
            "pop": (start_pref_pop, limit_pref_pop),
            "pop_alpha_total": (start_pref_pop_alpha_total, limit_pref_pop_alpha_total),
            "pop_beta_total": (start_pref_pop_beta_total, limit_pref_pop_beta_total),
        }
        check_schedule(starter_learning_rate, self.prefactors.values())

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
        """Compute the weighted objective and unweighted diagnostics."""
        if natoms <= 0:
            raise ValueError("natoms must be positive.")
        pred = model_dict["population"]
        target = label_dict["atom_population"]
        xp = array_api_compat.array_namespace(pred)
        # Frame totals can exceed the FP16 range. A shared reduction precision
        # prevents spurious residuals for identical inputs of different dtypes.
        dtype = xp.float64 if xp.float64 in (pred.dtype, target.dtype) else xp.float32
        pred = xp.reshape(xp.astype(pred, dtype, copy=False), (-1, 2))
        target = xp.reshape(xp.astype(target, dtype, copy=False), pred.shape)
        n_node = model_dict.get("n_node")
        if n_node is None:
            nframes = pred.shape[0] // natoms
            frame_id = None
        else:
            nframes = n_node.shape[0]
            frame_id = frame_id_from_n_node(n_node, n_total=pred.shape[0])

        frames = label_frames(label_dict)
        counts = frame_atom_counts(model_dict, dtype, frame_id)
        if counts is not None:
            frames = (counts > 0) & frames
        nodes = label_atoms(frames, model_dict.get("mask"), natoms, frame_id)
        record_atoms(
            supervised_positions, "population", nodes, natoms, packed=n_node is not None
        )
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
        spin_sum = xp.sum(predicted[:, 2])

        def count(mask: Array | bool, size: int) -> Array:
            if isinstance(mask, bool):
                return xp.full_like(spin_sum, size if mask else 0)
            included = xp.astype(mask, dtype, copy=False)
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
            prefactor(start, limit, ratio) * terms[name]
            for name, (start, limit) in self.prefactors.items()
        )
        metrics = {"spin_total": spin_sum / frame_count}
        metrics.update({f"{name}_loss": value for name, value in terms.items()})
        if report is not None:
            report.add("spin_total", predicted[:, 2], frames)
            for name, value in terms.items():
                report.add(f"{name}_loss", value, n_frames > 0)
        components = xp.clip(2 * n_atoms, 1.0, None)
        if not self.metric and report is not None:
            report.check_observations("atom_population", diff, frame_ids=frame_id)
        if "mae" in self.metric:
            absolute = absolute_error(diff)
            metrics["mae"] = xp.sum(absolute) / components
            if report is not None:
                report.add("mae", absolute, nodes, frame_ids=frame_id)
        if "rmse" in self.metric:
            if report is not None:
                report.add("rmse", xp.square(diff), nodes, "rms", frame_ids=frame_id)
            metrics["rmse"] = safe_vector_norm(xp.reshape(diff, (-1,))) / xp.sqrt(
                components
            )
        return supervised_sum([("population", loss)], supervised_positions), metrics

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Population errors count atoms and the mean total spin counts frames."""
        metrics = {"spin_total": Diagnostic("populated")}
        for name in self.prefactors:
            metrics[f"{name}_loss"] = Diagnostic(
                "step",
                convention=(
                    self.loss_func,
                    self.beta if self.loss_func == "smooth_mae" else None,
                ),
            )
        for name in ("mae", "rmse"):
            if name in self.metric:
                metrics[name] = Diagnostic(
                    "atom", reduction="rms" if name == "rmse" else "mean"
                )
        return metrics

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        return [POPULATION_LABEL]
