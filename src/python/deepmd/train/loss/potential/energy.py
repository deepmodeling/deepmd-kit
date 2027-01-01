# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import (
    astuple,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.frames import (
    InvalidFrameError,
)
from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
)
from deepmd.atomistic.virial import (
    symmetric_part,
)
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
from deepmd.train.loss.potential.curvature import (
    HVPFrameTransform,
)
from deepmd.train.loss.supervision.definition import (
    Loss,
    LossInputs,
    ScheduledLoss,
    check_schedule,
    prefactor,
)
from deepmd.train.loss.supervision.reduction import (
    BatchMetrics,
    Diagnostic,
    absolute_error,
    frame_atom_counts,
    has_labels,
    label_atoms,
    label_frames,
    mask_pairs,
    mask_rows,
    observed_mean,
    record_atoms,
    safe_vector_norm,
    supervised_sum,
    work_precision,
)
from deepmd.train.options.loss import (
    DEFAULT_HUBER_DELTA,
    ENERGY_LOSS_FUNCTIONS,
    HVPConfig,
    check_huber_delta,
    check_relative_f,
)
from deepmd.train.sampling.delivery.fields import (
    ATOM_ENER_COEFF,
    ENERGY_LABEL,
    FORCE_LABEL,
    MAGNETIC_FORCE_LABEL,
    VIRIAL_LABEL,
)

if TYPE_CHECKING:
    from deepmd.metrics.reduction import (
        Reduction,
    )


def weighted_energy(
    model: dict[str, Array],
    coefficients: Array,
    natoms: int,
    *,
    frames: Array | bool = True,
    frame_id: Array | None = None,
    supervised_positions: dict[str, Array | bool] | None = None,
) -> Array:
    """Sum signed atomic contributions over the included sites of each frame.

    A dense frame has ``natoms`` slots. For flat batches ``frame_id`` assigns
    each slot to its frame. Selecting both factors before multiplication
    excludes nonfinite placeholders from the sum and its derivatives.
    """
    atomic = model["atom_energy"]
    xp = array_api_compat.array_namespace(atomic)
    nodes = label_atoms(frames, model.get("mask"), natoms, frame_id)
    record_atoms(
        supervised_positions, "atom_energy", nodes, natoms, packed=frame_id is not None
    )
    # The weighted sum has the same energy precision as the model total.
    sites = xp.astype(xp.reshape(atomic, (-1,)), xp.float64, copy=False)
    coefficients = xp.reshape(coefficients, sites.shape)
    weighted = mask_rows(coefficients, nodes) * mask_rows(sites, nodes)
    if frame_id is not None:
        return segment_sum(weighted, frame_id, model["n_node"].shape[0])
    return xp.sum(xp.reshape(weighted, atomic.shape), axis=1)


def _huber_error(residual: Array, delta: float) -> Array:
    """Evaluate the pointwise Huber penalty before pooling labels."""
    xp = array_api_compat.array_namespace(residual)
    abs_error = absolute_error(residual)
    quadratic_loss = 0.5 * residual**2
    linear_loss = delta * (abs_error - 0.5 * delta)
    return xp.where(abs_error <= delta, quadratic_loss, linear_loss)


@Loss.register("ener")
class EnergyLoss(ScheduledLoss):
    r"""Supervise energies, forces, virials and Cartesian curvature.

    The total objective is a weighted sum of the enabled error terms,

    .. math::

       L=p_E L_E+p_F L_F+p_\Xi L_\Xi+p_{E_i}L_{E_i}
       +p_{PF}L_{PF}+p_{GF}L_{GF}+p_H L_H.

    Each prefactor is interpolated using the current learning rate
    :math:`\eta` as

    .. math::

       p(\eta)=p_{\mathrm{limit}}+
       (p_{\mathrm{start}}-p_{\mathrm{limit}})
       \frac{\eta}{\eta_0}.

    The start weight applies at ``starter_learning_rate`` and the limit
    weight at zero learning rate.

    The individual terms use mean squared, mean absolute or Huber errors.
    In relative-force mode, each Cartesian force residual is divided by
    :math:`\lVert\mathbf F_i^{\mathrm{label}}\rVert+\nu`, where :math:`\nu`
    is ``relative_f``.

    Parameters
    ----------
    starter_learning_rate : float
        Reference rate :math:`\eta_0`, set by ``learning_rate.start_lr`` in
        the training configuration.
    start_pref_e, limit_pref_e : float
        Weights of the frame energy error.
    start_pref_f, limit_pref_f : float
        Weights of the Cartesian force error.
    start_pref_v, limit_pref_v : float
        Weights of the virial error.
    start_pref_ae, limit_pref_ae : float
        Weights of the atomic energy error.
    start_pref_pf, limit_pref_pf : float
        Weights of the Cartesian force error weighted by ``atom_pref``.
    relative_f : float, optional
        Additive offset to the label norm when scaling Cartesian force
        residuals. Generalized forces use unscaled residuals.
    enable_atom_ener_coeff : bool
        Compute the frame energy as :math:`\sum_i c_i E_i` using coefficients
        from ``atom_ener_coeff``.
    start_pref_gf, limit_pref_gf : float
        Weights of the generalized force error.
    numb_generalized_coord : int
        Number of generalized coordinates.
    start_pref_h, limit_pref_h : float
        Weights of the full or projected Cartesian Hessian error.
    hvp : dict, optional
        Settings for supervision with projected Cartesian Hessians.
    use_default_pf : bool
        Assign unit weight to atoms without an ``atom_pref`` label.
    huber_delta : float | list[float]
        Transition point shared by all terms or specified separately in
        energy, force and virial order.
    loss_func : str
        Use squared errors (``mse``), absolute errors (``mae``) or the Huber
        penalty (``huber``).
    f_use_norm : bool
        Apply the Huber or absolute penalty to the length of each force
        residual vector.
    intensive_ener_virial : bool
        Divide energy and virial squared errors by the square of the atom
        count. The default divides by the atom count. The MAE and Huber
        objectives operate on per-atom residuals in both cases.
    symm_virial : bool
        Compare only the symmetric part of predicted and labeled virials.
    """

    output_kind = "ener"
    force_metric = "f"
    loss_functions = ENERGY_LOSS_FUNCTIONS["ener"]

    def __init__(
        self,
        starter_learning_rate: float,
        start_pref_e: float = 0.02,
        limit_pref_e: float = 1.00,
        start_pref_f: float = 1000,
        limit_pref_f: float = 1.00,
        start_pref_v: float = 0.0,
        limit_pref_v: float = 0.0,
        start_pref_ae: float = 0.0,
        limit_pref_ae: float = 0.0,
        start_pref_pf: float = 0.0,
        limit_pref_pf: float = 0.0,
        relative_f: float | None = None,
        enable_atom_ener_coeff: bool = False,
        start_pref_gf: float = 0.0,
        limit_pref_gf: float = 0.0,
        numb_generalized_coord: int = 0,
        start_pref_h: float = 0.0,
        limit_pref_h: float = 0.0,
        huber_delta: float | list[float] = DEFAULT_HUBER_DELTA,
        loss_func: str = "mse",
        f_use_norm: bool = False,
        use_default_pf: bool = False,
        intensive_ener_virial: bool = False,
        symm_virial: bool = False,
        hvp: dict[str, Any] | None = None,
        *,
        _magnetic_weights: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if loss_func not in self.loss_functions:
            raise ValueError(
                f"Invalid loss_func '{loss_func}'. Must be one of {self.loss_functions}."
            )

        self.loss_func = loss_func
        self.starter_learning_rate = starter_learning_rate
        self._e = (start_pref_e, limit_pref_e)
        self._f = (start_pref_f, limit_pref_f)
        self._v = (start_pref_v, limit_pref_v)
        self._ae = (start_pref_ae, limit_pref_ae)
        self._pf = (start_pref_pf, limit_pref_pf)
        self._gf = (start_pref_gf, limit_pref_gf)
        self._h = (start_pref_h, limit_pref_h)
        self._fm = _magnetic_weights
        weights = (
            self._e,
            self._f,
            self._v,
            self._ae,
            self._pf,
            self._gf,
            self._h,
            self._fm,
        )
        check_schedule(starter_learning_rate, weights)
        check_relative_f(relative_f)
        self.has_e = any(self._e)
        self.has_f = any(self._f)
        self.has_fm = any(self._fm)
        self.has_v = any(self._v)
        self.has_ae = any(self._ae)
        self.has_pf = any(self._pf)
        self.has_gf = any(self._gf)
        self.has_h = any(self._h)
        self.requires_force = self.has_f or self.has_pf or self.has_gf
        self.relative_f = relative_f
        self.numb_generalized_coord = numb_generalized_coord
        self.enable_atom_ener_coeff = enable_atom_ener_coeff
        self.hvp = HVPConfig(**hvp) if self.has_h and hvp is not None else None
        if self.has_gf and self.numb_generalized_coord < 1:
            raise RuntimeError(
                "Set numb_generalized_coord to a positive integer for generalized forces."
            )
        self.f_use_norm = f_use_norm
        self.use_default_pf = use_default_pf
        self._included_types: tuple[int, ...] | None = None
        self._pf_labels = ("force",) if use_default_pf else ("force", "atom_pref")
        self.intensive_ener_virial = intensive_ener_virial
        self.symm_virial = symm_virial
        if f_use_norm and loss_func == "mse":
            raise RuntimeError("f_use_norm requires loss_func='mae' or 'huber'.")
        check_huber_delta(huber_delta)
        deltas = None
        if loss_func == "huber":
            if self.has_pf or self.has_gf or self.relative_f is not None:
                raise RuntimeError(
                    "Huber loss excludes weighted, generalized and relative forces."
                )
            if self.has_h and self.hvp is None:
                raise RuntimeError("Huber loss is not implemented for full Hessians.")
            deltas = (
                tuple(huber_delta)
                if isinstance(huber_delta, list)
                else (huber_delta,) * 3
            )
            (
                self._huber_delta_energy,
                self._huber_delta_force,
                self._huber_delta_virial,
            ) = deltas

        curvature = self.loss_func if self.has_h else None
        self._objective = (
            starter_learning_rate,
            weights,
            intensive_ener_virial,
            f_use_norm,
            deltas,
            astuple(self.hvp) if self.hvp is not None else curvature,
        )

        # Bind all fields needed over the complete weight schedule.
        outputs = {"force_mag", "mask_mag"} if self.has_fm else set()
        if self.has_e:
            outputs.add("atom_energy" if self.enable_atom_ener_coeff else "energy")
        if self.has_ae:
            outputs.add("atom_energy")
        if self.requires_force:
            outputs.add("force")
        if self.has_v:
            outputs.add("virial")
        if self.has_h:
            outputs.add("hvp" if self.hvp is not None else "hessian")
            self.hessian_method = "exact" if self.hvp is None else self.hvp.method
        self.required_outputs = frozenset(outputs)
        self._reference_key = min(outputs)

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> Self:
        """Match atomic coefficients to sites included in the model loss."""
        loss = super().from_config(model, start_lr, **params)
        if loss.has_pf or (loss.has_e and loss.enable_atom_ener_coeff):
            types = model.atomic_model.contributing_types()
            loss._included_types = None if types is None else tuple(types)
        return loss

    def validate_batch(self, batch: dict[str, Any]) -> None:
        """Check signed energy coefficients and nonnegative force weights."""
        if self.has_pf:
            self._check_coefficients(batch, "atom_pref", self._pf_labels, signed=False)
        if self.has_e and self.enable_atom_ener_coeff:
            self._check_coefficients(batch, "atom_ener_coeff", ("energy",), signed=True)

    def _check_coefficients(
        self,
        batch: dict[str, Any],
        key: str,
        labels: tuple[str, ...],
        *,
        signed: bool,
    ) -> None:
        """Restrict invalid coefficients to observed sites before reporting a frame."""
        weights = batch[key]
        invalid = ~np.isfinite(weights)
        if not signed:
            invalid |= weights < 0
        if not invalid.any():
            return
        types = batch["atype"].reshape(-1)
        invalid = invalid.reshape(types.size, -1)
        active = types >= 0
        if self._included_types is not None:
            active &= np.isin(types, self._included_types)
        frames = label_frames(batch, *labels)
        sizes = batch["n_node"] if "n_node" in batch else batch["atype"].shape[-1]
        labeled = np.repeat(frames, sizes) if np.ndim(frames) else frames
        bad = np.flatnonzero(invalid.any(axis=1) & active & labeled)
        if bad.size:
            index = bad[0]
            frame = (
                np.searchsorted(np.cumsum(sizes), index, side="right")
                if np.ndim(sizes)
                else index // sizes
            )
            requirement = "finite" if signed else "finite and nonnegative"
            raise InvalidFrameError(
                int(frame),
                f"{key} must be {requirement} on supervised atoms. "
                f"Batch frame {frame}, atom row {index} has {weights.reshape(invalid.shape)[index]}.",
            )

    @property
    def supports_ragged_batches(self) -> bool:
        """Whether the configured terms accept a flat per-node batch axis."""
        return not (self.has_gf or (self.has_h and self.hvp is None))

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
        r"""Calculate the weighted energy-model objective.

        This evaluates the objective and learning-rate-dependent prefactors
        defined in :class:`EnergyLoss`. MSE and Huber objectives report RMSE.
        In MAE mode, generalized forces and full and projected Hessians retain
        RMSE diagnostics. Passing ``mae=True`` requests componentwise absolute
        errors for energy, Cartesian and magnetic forces, virial and the full
        Hessian independently of the optimized penalty. The aggregate
        ``rmse`` entry is :math:`\sqrt{L}` for the fully weighted objective,
        including all enabled prefactors and any configured Huber terms.
        """
        n_node = model_dict.get("n_node")
        if n_node is not None and not self.supports_ragged_batches:
            if self.has_gf:
                raise NotImplementedError(
                    "The generalized force loss requires the same number of atoms "
                    "per frame on a rectangular atom axis."
                )
            raise NotImplementedError(
                "The Hessian loss requires a rectangular atom axis."
            )

        reference = model_dict[self._reference_key]
        xp = array_api_compat.array_namespace(reference)
        mask = model_dict.get("mask")
        # Homogeneous atomic labels already follow the flat node axis.
        frame_id = None
        if n_node is not None and (
            self.has_e
            or self.has_v
            or self.has_h
            or any(
                getattr(value, "ndim", 0)
                for key, value in label_dict.items()
                if key == "frame_mask" or key.startswith("find_")
            )
        ):
            frame_id = frame_id_from_n_node(
                n_node, n_total=mask.shape[0] if mask is not None else natoms
            )

        # Extensive terms count included atoms before applying independent
        # label selections. Missing force labels cannot change an energy count.
        if self.has_e or self.has_v or self.has_h:
            # The reciprocal count follows the frame energy precision even
            # when only the atomic contributions are requested from the model.
            dtype = (
                xp.float64
                if self.has_e
                else xp.result_type(reference.dtype, xp.float32)
            )
            counts = frame_atom_counts(model_dict, dtype, frame_id)
            if counts is None:
                inverse = 1.0 / natoms
                nonempty = None
            else:
                nonempty = counts > 0
                inverse = 1.0 / xp.clip(counts, 1.0, None)

        ratio = learning_rate / self.starter_learning_rate
        terms = []
        metrics = {}

        def frame_selection(key: str) -> Array | bool:
            frames = label_frames(label_dict, key)
            if frames is False or nonempty is None:
                return frames
            return nonempty if frames is True else nonempty & frames

        if self.has_e:
            frames = frame_selection("energy")
            if self.enable_atom_ener_coeff:
                energy = weighted_energy(
                    model_dict,
                    label_dict["atom_ener_coeff"],
                    natoms,
                    frames=frames,
                    frame_id=frame_id,
                    supervised_positions=supervised_positions,
                )
            else:
                energy = model_dict["energy"]
                if supervised_positions is not None and frames is not False:
                    supervised_positions["energy"] = frames
            energy_loss = self._extensive_loss(
                energy,
                label_dict["energy"],
                frames,
                "e",
                inverse,
                nonempty,
                metrics,
                report,
                mae,
            )
            terms.append(
                (
                    "atom_energy" if self.enable_atom_ener_coeff else "energy",
                    prefactor(*self._e, ratio) * energy_loss,
                )
            )
        if self.requires_force:
            force_loss = self._force_loss(
                ratio,
                natoms,
                model_dict,
                label_dict,
                frame_id,
                metrics,
                report,
                mae,
                supervised_positions,
            )
            terms.append(("force", force_loss))
        if self.has_fm:
            # Magnetic supervision is independent of atomic-energy exclusions.
            frames = label_frames(label_dict, "force_mag")
            nodes = label_atoms(frames, model_dict["mask_mag"], natoms, frame_id)
            record_atoms(
                supervised_positions,
                "force_mag",
                nodes,
                natoms,
                packed=n_node is not None,
            )
            target = work_precision(label_dict["force_mag"])
            prediction = work_precision(model_dict["force_mag"])
            diff = xp.reshape(target, (-1, 3)) - xp.reshape(prediction, (-1, 3))
            magnetic_loss = self._atomic_loss(
                mask_rows(diff, nodes), nodes, frames, "fm", metrics, report, mae
            )
            terms.append(("force_mag", prefactor(*self._fm, ratio) * magnetic_loss))
        if self.has_v:
            frames = frame_selection("virial")
            if supervised_positions is not None and frames is not False:
                supervised_positions["virial"] = frames
            virial_loss = self._extensive_loss(
                model_dict["virial"],
                label_dict["virial"],
                frames,
                "v",
                inverse,
                nonempty,
                metrics,
                report,
                mae,
            )
            terms.append(("virial", prefactor(*self._v, ratio) * virial_loss))
        if self.has_ae:
            frames = label_frames(label_dict, "atom_ener")
            nodes = label_atoms(frames, mask, natoms, frame_id)
            record_atoms(
                supervised_positions,
                "atom_energy",
                nodes,
                natoms,
                packed=n_node is not None,
            )
            target = work_precision(label_dict["atom_ener"])
            prediction = work_precision(model_dict["atom_energy"])
            diff = xp.reshape(target, (-1, 1)) - xp.reshape(prediction, (-1, 1))
            atomic_loss = self._atomic_loss(
                mask_rows(diff, nodes), nodes, frames, "ae", metrics, report
            )
            terms.append(("atom_energy", prefactor(*self._ae, ratio) * atomic_loss))
        if self.has_h:
            curvature_loss = self._hessian_loss(
                model_dict,
                label_dict,
                natoms,
                inverse,
                nonempty,
                frame_id,
                metrics,
                report,
                mae,
                supervised_positions,
            )
            terms.append(
                (
                    "hvp" if self.hvp is not None else "hessian",
                    prefactor(*self._h, ratio) * curvature_loss,
                )
            )

        loss = supervised_sum(terms, supervised_positions)
        if report is not None:
            report.objective(loss)
        metrics["rmse"] = xp.sqrt(loss)
        return loss, metrics

    def _extensive_loss(
        self,
        prediction: Array,
        target: Array,
        valid: Array | bool,
        name: str,
        inverse: Array | float,
        nonempty: Array | None,
        metrics: dict[str, Array],
        report: BatchMetrics | None,
        mae: bool,
    ) -> Array:
        """Average energy or virial errors over their own labeled frames."""
        xp = array_api_compat.array_namespace(prediction)
        found = has_labels(valid)
        prediction = work_precision(prediction)
        target = work_precision(target)
        ncomp = 1 if name == "e" else 9
        diff = xp.reshape(target, (-1, ncomp)) - xp.reshape(prediction, (-1, ncomp))
        if name == "v" and self.symm_virial:
            # Project in the common precision so an exact fit has zero residual.
            diff = symmetric_part(diff.reshape(-1, 3, 3)).reshape(-1, 9)
        diff = mask_rows(diff, valid)
        norm = inverse if nonempty is None else inverse[:, None]
        if mae or self.loss_func == "mae":
            absolute = absolute_error(diff)
            per_atom = absolute * norm
            l1 = observed_mean(per_atom, valid)
            if report is not None:
                report.add(f"mae_{name}", per_atom, valid, domain="frame")
            metrics[f"mae_{name}"] = self.display_if_exist(l1, found)
            if mae and name == "e":
                metrics["mae_e_all"] = self.display_if_exist(
                    observed_mean(absolute, valid), found
                )
            if self.loss_func == "mae":
                return l1

        # RMSE always uses per-atom errors. The MSE objective uses either
        # the same 1/N² scaling or the extensive 1/N convention.
        squared = xp.square(diff)
        per_atom = squared * norm**2
        intensive = observed_mean(per_atom, valid)
        if report is not None:
            report.add(f"rmse_{name}", per_atom, valid, "rms", domain="frame")
        metrics[f"rmse_{name}"] = self.display_if_exist(xp.sqrt(intensive), found)
        if self.loss_func == "huber":
            delta = (
                self._huber_delta_energy if name == "e" else self._huber_delta_virial
            )
            return observed_mean(_huber_error(diff * norm, delta), valid)
        if self.intensive_ener_virial:
            return intensive
        return observed_mean(squared * norm, valid)

    def _force_loss(
        self,
        ratio: float,
        natoms: int,
        model: dict[str, Array],
        labels: dict[str, Array],
        frame_id: Array | None,
        metrics: dict[str, Array],
        report: BatchMetrics | None,
        mae: bool,
        supervised_positions: dict[str, Array | bool] | None,
    ) -> Array:
        """Select the Cartesian, weighted and projected force labels independently."""
        xp = array_api_compat.array_namespace(model["force"])
        mask = model.get("mask")
        target = xp.reshape(work_precision(labels["force"]), (-1, 3))
        residual = target - xp.reshape(work_precision(model["force"]), (-1, 3))
        loss = 0
        if self.has_f or self.has_pf:
            if isinstance(model, LossInputs):
                mask = mask & model.outputs.valid("force")
            # The weighted term can only narrow the Cartesian selection.
            # Without a Cartesian term only the joint labels enter the norm.
            keys = ("force",) if self.has_f else self._pf_labels
            frames = label_frames(labels, *keys)
            nodes = label_atoms(frames, mask, natoms, frame_id)
            record_atoms(
                supervised_positions,
                "force",
                nodes,
                natoms,
                packed=model.get("n_node") is not None,
            )
            diff = mask_rows(residual, nodes)
            if self.relative_f is not None:
                divisor = safe_vector_norm(mask_rows(target, nodes)) + self.relative_f
                diff = diff / mask_rows(divisor, nodes, fill=1.0)[:, None]
            if self.has_f:
                loss += prefactor(*self._f, ratio) * self._atomic_loss(
                    diff, nodes, frames, self.force_metric, metrics, report, mae
                )
            if self.has_pf:
                if self.has_f and not self.use_default_pf:
                    frames = label_frames(labels, *self._pf_labels)
                    nodes = label_atoms(frames, mask, natoms, frame_id)
                    diff = mask_rows(diff, nodes)
                weights = mask_rows(xp.reshape(labels["atom_pref"], (-1, 3)), nodes)
                loss += prefactor(*self._pf, ratio) * self._atomic_loss(
                    diff, nodes, frames, "pf", metrics, report, weights=weights
                )
        if self.has_gf:
            frames = label_frames(labels, "force", "drdq")
            squared, complete, nodes = self._project_forces(
                model, labels, residual, frames, natoms
            )
            if frames is not False:
                record_atoms(supervised_positions, "force", nodes, natoms, packed=False)
            mse = observed_mean(squared, complete)
            if report is not None:
                report.add("rmse_gf", squared, complete, "rms", domain="frame")
            loss += prefactor(*self._gf, ratio) * mse
            metrics["rmse_gf"] = self.display_if_exist(
                xp.sqrt(mse), has_labels(complete)
            )
        return loss

    def _project_forces(
        self,
        model: dict[str, Array],
        labels: dict[str, Array],
        residual: Array,
        frames: Array | bool,
        natoms: int,
    ) -> tuple[Array, Array, Array]:
        """Return squared projections, complete columns and participating sites."""
        xp = array_api_compat.array_namespace(residual)
        jacobian = xp.reshape(
            work_precision(labels["drdq"]), (-1, natoms, 3, self.numb_generalized_coord)
        )
        # A missing real force invalidates only columns that depend on it.
        # Padding carries neither force nor a Jacobian row.
        required = xp.any(jacobian != 0, axis=2)
        if isinstance(model, LossInputs):
            required = required & (model.atom_types >= 0)[..., None]
            observed = model.observed("force", labels["force"], frames)
            complete = ~xp.any(required & ~observed[..., None], axis=1)
        else:
            if (mask := model.get("mask")) is not None:
                required = required & mask[..., None]
            complete = xp.ones_like(required[:, 0], dtype=xp.bool)
        complete = complete & (
            frames[:, None] if getattr(frames, "ndim", 0) else frames
        )
        selected = required & complete[:, None, :]
        nodes = xp.any(selected, axis=2)
        # Project raw Cartesian residuals before relative or weighted scaling.
        jacobian = xp.where(selected[:, :, None, :], jacobian, 0.0)
        diff = xp.reshape(mask_rows(residual, nodes), (-1, natoms, 3, 1))
        return xp.square(xp.sum(jacobian * diff, axis=(1, 2))), complete, nodes

    def _atomic_loss(
        self,
        diff: Array,
        nodes: Array | bool,
        frames: Array | bool,
        name: str,
        metrics: dict[str, Array],
        report: BatchMetrics | None,
        mae: bool = False,
        weights: Array | None = None,
    ) -> Array:
        """Reduce masked residuals over the observed atomic components."""
        xp = array_api_compat.array_namespace(diff)
        found = has_labels(frames)
        use_norm = self.f_use_norm and name == self.force_metric

        def mean(error: Array, metric: str | None = None) -> Array:
            if weights is not None:
                error = error * weights
            if report is not None and metric is not None:
                report.add(
                    f"{metric}_{name}",
                    error,
                    nodes,
                    "rms" if metric == "rmse" else "mean",
                    domain="atom",
                )
            return observed_mean(error, nodes)

        if self.loss_func == "mae":
            # Norm loss counts one vector per atom. An explicit MAE request
            # reports component errors independently of the optimized norm.
            reported = mean(absolute_error(diff), "mae")
            metrics[f"mae_{name}"] = self.display_if_exist(reported, found)
            return mean(safe_vector_norm(diff)[:, None]) if use_norm else reported
        if mae:
            metrics[f"mae_{name}"] = self.display_if_exist(
                mean(absolute_error(diff)), found
            )

        mse = mean(xp.square(diff), "rmse")
        metrics[f"rmse_{name}"] = self.display_if_exist(xp.sqrt(mse), found)
        if self.loss_func == "huber":
            delta = (
                self._huber_delta_energy if name == "ae" else self._huber_delta_force
            )
            error = safe_vector_norm(diff)[:, None] if use_norm else diff
            return mean(_huber_error(error, delta))
        return mse

    def _hessian_loss(
        self,
        model: dict[str, Array],
        labels: dict[str, Array],
        natoms: int,
        inverse: Array | float,
        nonempty: Array | None,
        frame_id: Array | None,
        metrics: dict[str, Array],
        report: BatchMetrics | None,
        mae: bool,
        supervised_positions: dict[str, Array | bool] | None,
    ) -> Array:
        """Normalize each observed Hessian by its own Cartesian dimension."""
        mask = model.get("mask")
        if self.hvp is not None:
            predicted = work_precision(model["hvp"])
            target = work_precision(labels["hvp"])
            xp = array_api_compat.array_namespace(predicted)
            k = self.hvp.num_probes
            if (
                predicted.shape != target.shape
                or target.ndim != (3 if frame_id is not None else 4)
                or target.shape[-2:] != (3, k)
            ):
                raise ValueError(
                    f"Expected matching HVP shapes ending in (3, {k}), "
                    f"got {predicted.shape} and {target.shape}"
                )
            # The source transform requires a Hessian for every real frame.
            # Independent signs estimate the squared Frobenius norm before
            # division by the number of entries in each Cartesian matrix.
            frames = label_frames(labels)
            valid = frames if nonempty is None else nonempty & frames
            nodes = label_atoms(valid, mask, natoms, frame_id)
            record_atoms(
                supervised_positions, "hvp", nodes, natoms, packed=frame_id is not None
            )
            diff = mask_rows(xp.reshape(predicted - target, (-1, 3 * k)), nodes)
            per_node = xp.sum(xp.square(diff), axis=1)
            if frame_id is not None:
                per_frame = segment_sum(per_node, frame_id, model["n_node"].shape[0])
            else:
                per_frame = xp.sum(xp.reshape(per_node, (-1, natoms)), axis=1)
            normalized = per_frame * (inverse / 3) ** 2 / k
            mse = observed_mean(normalized, valid)
            if report is not None:
                report.add("rmse_hvp", normalized, valid, "rms", domain="frame")
            metrics["rmse_hvp"] = self.display_if_exist(
                xp.sqrt(mse), has_labels(frames)
            )
            return mse

        hessian = work_precision(model["hessian"])
        xp = array_api_compat.array_namespace(hessian)
        frames = label_frames(labels, "hessian")
        found = has_labels(frames)
        valid = frames if nonempty is None else nonempty & frames
        if supervised_positions is not None:
            supervised_positions["hessian"] = valid
        shape = (-1, 3 * natoms, 3 * natoms)
        diff = xp.reshape(work_precision(labels["hessian"]), shape) - xp.reshape(
            hessian, shape
        )
        if mask is None:
            diff = mask_rows(diff, valid)
        else:
            # Each matrix entry depends on two independently masked sites.
            active = xp.astype(mask, xp.bool, copy=False) & valid[:, None]
            diff = mask_pairs(diff, active, ncomp=3)

        def normalize(error: Array) -> Array:
            return xp.sum(error, axis=(-1, -2)) * (inverse / 3) ** 2

        squared = normalize(xp.square(diff))
        mse = observed_mean(squared, valid)
        if report is not None:
            report.add("rmse_h", squared, valid, "rms", domain="frame")
        metrics["rmse_h"] = self.display_if_exist(xp.sqrt(mse), found)
        if mae or self.loss_func == "mae":
            l1 = observed_mean(normalize(absolute_error(diff)), valid)
            if mae:
                metrics["mae_h"] = self.display_if_exist(l1, found)
            if self.loss_func == "mae":
                return l1
        return mse

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Declare sampling units after per-frame normalization of extensive terms."""
        prefix = "mae" if self.loss_func == "mae" else "rmse"
        reduction: Reduction = "mean" if self.loss_func == "mae" else "rms"
        metrics = {
            "rmse": Diagnostic("objective", convention=self._objective, reduction="rms")
        }
        if self.has_e:
            metrics[f"{prefix}_e"] = Diagnostic(
                "populated",
                ("energy",),
                self.enable_atom_ener_coeff,
                reduction=reduction,
                unit=f"{ENERGY.unit}/atom",
            )
        if self.has_f:
            metrics[f"{prefix}_{self.force_metric}"] = Diagnostic(
                "atom",
                ("force",),
                (self.relative_f, self.f_use_norm),
                reduction=reduction,
                unit=FORCE.unit if self.relative_f is None else "dimensionless",
            )
        if self.has_fm:
            metrics[f"{prefix}_fm"] = Diagnostic(
                "magnetic",
                ("force_mag",),
                reduction=reduction,
                unit=MAGNETIC_FORCE.unit,
            )
        if self.has_v:
            metrics[f"{prefix}_v"] = Diagnostic(
                "populated",
                ("virial",),
                self.symm_virial,
                reduction=reduction,
                unit=f"{VIRIAL.unit}/atom",
            )
        if self.has_ae:
            metrics[f"{prefix}_ae"] = Diagnostic(
                "atom", ("atom_ener",), reduction=reduction, unit=ENERGY.unit
            )
        if self.has_pf:
            metrics[f"{prefix}_pf"] = Diagnostic(
                "atom",
                self._pf_labels,
                self.relative_f,
                reduction=reduction,
                unit=FORCE.unit if self.relative_f is None else "dimensionless",
            )
        if self.has_gf:
            metrics["rmse_gf"] = Diagnostic(
                "frame",
                ("force", "drdq"),
                self.numb_generalized_coord,
                reduction="rms",
            )
        if self.hvp is not None:
            # Projection requires a Hessian on every real frame.
            metrics["rmse_hvp"] = Diagnostic("populated", reduction="rms", unit="eV/Å²")
        elif self.has_h:
            metrics["rmse_h"] = Diagnostic(
                "populated", ("hessian",), reduction="rms", unit="eV/Å²"
            )
        return metrics

    def frame_transform(
        self, type_map: list[str], stream: str = "default", *, validation: bool = False
    ) -> HVPFrameTransform | None:
        """Project each Hessian in its source frame's atom order."""
        if self.hvp is None:
            return None
        return HVPFrameTransform(self.hvp.num_probes, stream, validation=validation)

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        requirements = []
        if self.has_e:
            requirements.append(ENERGY_LABEL)
        if self.requires_force:
            requirements.append(FORCE_LABEL)
        if self.has_fm:
            requirements.append(MAGNETIC_FORCE_LABEL)
        if self.has_v:
            requirements.append(VIRIAL_LABEL)
        if self.has_ae:
            requirements.append(DataRequirementItem("atom_ener", 1, atomic=True))
        if self.has_pf:
            requirements.append(
                DataRequirementItem(
                    "atom_pref",
                    1,
                    atomic=True,
                    repeat=3,
                    default=1.0,
                    source_policy="default" if self.use_default_pf else "tracked",
                )
            )
        if self.has_gf:
            requirements.append(
                DataRequirementItem(
                    "drdq", 3 * self.numb_generalized_coord, atomic=True
                )
            )
        if self.has_e and self.enable_atom_ener_coeff:
            requirements.append(ATOM_ENER_COEFF)
        if self.hvp is not None:
            requirements.extend(
                DataRequirementItem(
                    key, 3 * self.hvp.num_probes, atomic=True, must=True
                )
                for key in ("hvp_probe", "hvp")
            )
        elif self.has_h:
            requirements.append(
                DataRequirementItem("hessian", 1, must=True, special_shape="hessian")
            )
        return requirements
