# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import array_api_compat

from deepmd.config.loss import (
    HVPConfig,
)
from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.graph.graph import (
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    segment_sum,
)
from deepmd.evaluation.metrics import (
    symmetrize_virial,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    has_labels,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
    prefactor,
)
from deepmd.train.loss.hvp import (
    HVPFrameTransform,
)
from deepmd.train.loss.reduction import (
    absolute_error,
    frame_atom_counts,
    label_atoms,
    mask_pairs,
    mask_rows,
    observed_mean,
    safe_vector_norm,
)


def weighted_energy(
    model: dict[str, Array],
    coefficients: Array,
    natoms: int,
    *,
    frames: Array | bool = True,
    frame_id: Array | None = None,
) -> Array:
    """Sum signed atomic contributions over the included sites of each frame.

    A dense frame has ``natoms`` slots. For flat batches ``frame_id`` assigns
    each slot to its frame. Selecting both factors before multiplication
    excludes nonfinite placeholders from the sum and its derivatives.
    """
    atomic = model["atom_energy"]
    xp = array_api_compat.array_namespace(atomic)
    nodes = label_atoms(frames, model.get("mask"), natoms, frame_id)
    sites = xp.reshape(atomic, (-1,))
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
class EnergyLoss(Loss):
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

    The individual terms are mean squared, mean absolute, or Huber errors as
    configured.  In relative-force mode, each force residual is divided by
    :math:`\lVert\mathbf F_i^{\mathrm{label}}\rVert+\nu`, where :math:`\nu` is
    ``relative_f``.

    Parameters
    ----------
    starter_learning_rate : float
        The learning rate at the start of the training.
    start_pref_e : float
        The prefactor of energy loss at the start of the training.
    limit_pref_e : float
        The prefactor of energy loss at the end of the training.
    start_pref_f : float
        The prefactor of force loss at the start of the training.
    limit_pref_f : float
        The prefactor of force loss at the end of the training.
    start_pref_v : float
        The prefactor of virial loss at the start of the training.
    limit_pref_v : float
        The prefactor of virial loss at the end of the training.
    start_pref_ae : float
        The prefactor of atomic energy loss at the start of the training.
    limit_pref_ae : float
        The prefactor of atomic energy loss at the end of the training.
    start_pref_pf : float
        The prefactor of atomic prefactor force loss at the start of the training.
    limit_pref_pf : float
        The prefactor of atomic prefactor force loss at the end of the training.
    relative_f : float
        If provided, relative force error will be used in the loss. The difference
        of force will be normalized by the magnitude of the force in the label with
        a shift given by relative_f
    enable_atom_ener_coeff : bool
        if true, the energy will be computed as \sum_i c_i E_i
    start_pref_gf : float
        The prefactor of generalized force loss at the start of the training.
    limit_pref_gf : float
        The prefactor of generalized force loss at the end of the training.
    numb_generalized_coord : int
        The dimension of generalized coordinates.
    start_pref_h : float
        The prefactor of Hessian loss at the start of the training.
    limit_pref_h : float
        The prefactor of Hessian loss at the end of the training.
    hvp : dict, optional
        Settings for supervision with projected Cartesian Hessians.
    use_default_pf : bool
        If true, use default atom_pref of 1.0 for all atoms when atom_pref data is not provided.
        This allows using the prefactor force loss (pf) without requiring atom_pref.npy files.
    use_huber : bool
        Apply the Huber penalty to the energy, force and virial residuals.
    huber_delta : float | list[float]
        Transition point shared by all terms or specified separately in
        energy, force and virial order.
    loss_func : str
        Use squared errors (``mse``) or absolute errors (``mae``).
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

    force_metric = "f"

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
        use_huber: bool = False,
        huber_delta: float | list[float] = 0.01,
        loss_func: str = "mse",
        f_use_norm: bool = False,
        use_default_pf: bool = False,
        intensive_ener_virial: bool = False,
        symm_virial: bool = False,
        hvp: dict[str, Any] | None = None,
    ) -> None:
        valid_loss_funcs = ["mse", "mae"]
        if loss_func not in valid_loss_funcs:
            raise ValueError(
                f"Invalid loss_func '{loss_func}'. Must be one of {valid_loss_funcs}."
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
        self.has_e = any(self._e)
        self.has_f = any(self._f)
        self.has_v = any(self._v)
        self.has_ae = any(self._ae)
        self.has_pf = any(self._pf)
        self.has_gf = any(self._gf)
        self.has_h = any(self._h)
        self.relative_f = relative_f
        self.numb_generalized_coord = numb_generalized_coord
        self.enable_atom_ener_coeff = enable_atom_ener_coeff and self.has_e
        self.hvp = HVPConfig(**hvp) if self.has_h and hvp is not None else None
        if self.has_gf and self.numb_generalized_coord < 1:
            raise RuntimeError(
                "When generalized force loss is used, the dimension of generalized coordinates should be larger than 0"
            )
        self.use_huber = use_huber
        self.f_use_norm = f_use_norm
        self.use_default_pf = use_default_pf
        self._pf_labels = ("force",) if use_default_pf else ("force", "atom_pref")
        self.intensive_ener_virial = intensive_ener_virial
        self.symm_virial = symm_virial
        if self.f_use_norm and not (self.use_huber or self.loss_func == "mae"):
            raise RuntimeError(
                "f_use_norm can only be True when use_huber or loss_func='mae'."
            )
        deltas = huber_delta if isinstance(huber_delta, list) else [huber_delta] * 3
        if len(deltas) != 3:
            raise ValueError(
                "huber_delta must be a scalar or three values for energy, force and virial."
            )
        self._huber_delta_energy, self._huber_delta_force, self._huber_delta_virial = (
            deltas
        )
        if self.use_huber and (
            self.has_pf or self.has_gf or self.relative_f is not None
        ):
            raise RuntimeError(
                "Huber loss is not implemented for force with atom_pref, generalized force and relative force."
            )
        if self.use_huber and self.has_h and self.hvp is None:
            raise RuntimeError("Huber loss is not implemented for hessian.")
        outputs = self.required_outputs
        if not outputs:
            raise ValueError("An energy loss requires at least one active term.")
        self._reference_key = "energy" if "energy" in outputs else min(outputs)

    @property
    def requires_force(self) -> bool:
        """Whether any term in the objective reads Cartesian forces."""
        return self.has_f or self.has_pf or self.has_gf

    @property
    def required_outputs(self) -> frozenset[str]:
        """Model fields consumed over the complete weight schedule."""
        outputs = set()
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
        return frozenset(outputs)

    @property
    def hessian_method(self) -> str | None:
        """Return the derivative method required by the objective."""
        if not self.has_h:
            return None
        return "exact" if self.hvp is None else self.hvp.method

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
    ) -> tuple[Array, dict[str, Array]]:
        r"""Calculate the weighted energy-model objective.

        This evaluates the objective and learning-rate-dependent prefactors
        defined in :class:`EnergyLoss`.  The diagnostics contain per-term RMSE
        values in MSE/Huber mode and per-term MAE values when ``loss_func`` is
        ``"mae"`` or ``mae=True``.  RMSE diagnostics remain ordinary residual
        RMSEs when the optimized objective uses Huber loss.  The aggregate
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
        frame_id = None
        if n_node is not None:
            frame_id = frame_id_from_n_node(
                n_node, n_total=mask.shape[0] if mask is not None else natoms
            )

        # Extensive terms count included atoms before applying independent
        # label selections. Missing force labels cannot change an energy count.
        if self.has_e or self.has_v or self.has_h:
            counts = frame_atom_counts(model_dict, reference.dtype, frame_id)
            if counts is None:
                inverse = 1.0 / natoms
                nonempty = None
            else:
                nonempty = counts > 0
                inverse = 1.0 / xp.clip(counts, 1.0, None)

        ratio = learning_rate / self.starter_learning_rate
        loss = 0
        more_loss = {}
        if self.has_e:
            frames = label_frames(label_dict, "energy")
            if self.enable_atom_ener_coeff:
                energy = weighted_energy(
                    model_dict,
                    label_dict["atom_ener_coeff"],
                    natoms,
                    frames=frames,
                    frame_id=frame_id,
                )
            else:
                energy = model_dict["energy"]
            loss += prefactor(*self._e, ratio) * self._extensive_loss(
                energy,
                label_dict["energy"],
                frames,
                "e",
                inverse,
                nonempty,
                more_loss,
                mae,
            )
        if self.requires_force:
            loss += self._force_loss(
                ratio, natoms, model_dict, label_dict, frame_id, more_loss, mae
            )
        extra = self._additional_loss(
            ratio, natoms, model_dict, label_dict, frame_id, more_loss, mae
        )
        if extra is not None:
            loss += extra
        if self.has_v:
            loss += prefactor(*self._v, ratio) * self._extensive_loss(
                model_dict["virial"],
                label_dict["virial"],
                label_frames(label_dict, "virial"),
                "v",
                inverse,
                nonempty,
                more_loss,
                mae,
            )
        if self.has_ae:
            frames = label_frames(label_dict, "atom_ener")
            nodes = label_atoms(frames, mask, natoms, frame_id)
            diff = xp.reshape(label_dict["atom_ener"], (-1, 1)) - xp.reshape(
                model_dict["atom_energy"], (-1, 1)
            )
            loss += prefactor(*self._ae, ratio) * self._atomic_loss(
                mask_rows(diff, nodes), nodes, frames, "ae", more_loss
            )
        if self.has_h:
            loss += prefactor(*self._h, ratio) * self._hessian_loss(
                model_dict,
                label_dict,
                natoms,
                inverse,
                nonempty,
                frame_id,
                more_loss,
                mae,
            )

        more_loss["rmse"] = xp.sqrt(loss)
        return loss, more_loss

    def _extensive_loss(
        self,
        prediction: Array,
        target: Array,
        frames: Array | bool,
        name: str,
        inverse: Array | float,
        nonempty: Array | None,
        metrics: dict[str, Array],
        mae: bool,
    ) -> Array:
        """Average energy or virial errors over their own labeled frames."""
        xp = array_api_compat.array_namespace(prediction)
        found = has_labels(frames)
        valid = frames
        if nonempty is not None:
            valid = nonempty if frames is True else nonempty & frames
        if name == "e":
            ncomp, delta = 1, self._huber_delta_energy
        else:
            ncomp, delta = 9, self._huber_delta_virial
        if name == "v" and self.symm_virial:
            prediction = symmetrize_virial(prediction)
            target = symmetrize_virial(target)
        diff = xp.reshape(target, (-1, ncomp)) - xp.reshape(prediction, (-1, ncomp))
        diff = mask_rows(diff, valid)
        if mae or self.loss_func == "mae":
            absolute = xp.mean(absolute_error(diff), axis=1)
            l1 = observed_mean(absolute * inverse, valid)
            metrics[f"mae_{name}"] = self.display_if_exist(l1, found)
            if mae and name == "e":
                metrics["mae_e_all"] = self.display_if_exist(
                    observed_mean(absolute, valid), found
                )
            if self.loss_func == "mae":
                return l1

        # RMSE always uses per-atom errors. The MSE objective uses either
        # the same 1/N² scaling or the extensive 1/N convention.
        mse = xp.mean(xp.square(diff), axis=1)
        intensive = observed_mean(mse * inverse**2, valid)
        metrics[f"rmse_{name}"] = self.display_if_exist(xp.sqrt(intensive), found)
        if self.use_huber:
            norm = inverse if nonempty is None else inverse[:, None]
            return observed_mean(_huber_error(diff * norm, delta), valid)
        if self.intensive_ener_virial:
            return intensive
        return observed_mean(mse * inverse, valid)

    def _force_loss(
        self,
        ratio: float,
        natoms: int,
        model: dict[str, Array],
        labels: dict[str, Array],
        frame_id: Array | None,
        metrics: dict[str, Array],
        mae: bool,
    ) -> Array:
        """Select the Cartesian, weighted and projected force labels independently."""
        xp = array_api_compat.array_namespace(model["force"])
        mask = model.get("mask")
        target = xp.reshape(labels["force"], (-1, 3))
        residual = target - xp.reshape(model["force"], (-1, 3))
        loss = 0
        if self.has_f or self.has_pf:
            # The weighted term can only narrow the Cartesian selection.
            # Without a Cartesian term only the joint labels enter the norm.
            keys = ("force",) if self.has_f else self._pf_labels
            frames = label_frames(labels, *keys)
            nodes = label_atoms(frames, mask, natoms, frame_id)
            diff = mask_rows(residual, nodes)
            if self.relative_f is not None:
                divisor = safe_vector_norm(mask_rows(target, nodes)) + self.relative_f
                diff = diff / mask_rows(divisor, nodes, fill=1.0)[:, None]
            if self.has_f:
                loss += prefactor(*self._f, ratio) * self._atomic_loss(
                    diff, nodes, frames, self.force_metric, metrics, mae
                )
            if self.has_pf:
                if self.has_f and not self.use_default_pf:
                    frames = label_frames(labels, *self._pf_labels)
                    nodes = label_atoms(frames, mask, natoms, frame_id)
                    diff = mask_rows(diff, nodes)
                weights = mask_rows(xp.reshape(labels["atom_pref"], (-1, 3)), nodes)
                loss += prefactor(*self._pf, ratio) * self._atomic_loss(
                    diff, nodes, frames, "pf", metrics, weights=weights
                )
        if self.has_gf:
            frames = label_frames(labels, "force", "drdq")
            nodes = label_atoms(frames, mask, natoms)
            # Project the unnormalized Cartesian residual. Each generalized
            # coordinate contributes one frame label.
            jacobian = xp.reshape(labels["drdq"], (-1, 3, self.numb_generalized_coord))
            projected = (
                mask_rows(jacobian, nodes) * mask_rows(residual, nodes)[..., None]
            )
            projected = xp.sum(
                xp.reshape(projected, (-1, natoms * 3, self.numb_generalized_coord)),
                axis=1,
            )
            mse = observed_mean(xp.square(projected), frames)
            loss += prefactor(*self._gf, ratio) * mse
            metrics["rmse_gf"] = self.display_if_exist(xp.sqrt(mse), has_labels(frames))
        return loss

    def _atomic_loss(
        self,
        diff: Array,
        nodes: Array | bool,
        frames: Array | bool,
        name: str,
        metrics: dict[str, Array],
        mae: bool = False,
        weights: Array | None = None,
    ) -> Array:
        """Reduce masked residuals over the observed atomic components."""
        xp = array_api_compat.array_namespace(diff)
        found = has_labels(frames)
        use_norm = self.f_use_norm and name == self.force_metric

        def mean(error: Array) -> Array:
            if weights is not None:
                error = error * weights
            return observed_mean(error, nodes)

        if self.loss_func == "mae":
            # Norm loss counts one vector per atom. An explicit MAE request
            # reports component errors independently of the optimized norm.
            error = (
                safe_vector_norm(diff)[:, None] if use_norm else absolute_error(diff)
            )
            objective = mean(error)
            reported = mean(absolute_error(diff)) if mae and use_norm else objective
            metrics[f"mae_{name}"] = self.display_if_exist(reported, found)
            return objective
        if mae:
            metrics[f"mae_{name}"] = self.display_if_exist(
                mean(absolute_error(diff)), found
            )

        mse = mean(xp.square(diff))
        metrics[f"rmse_{name}"] = self.display_if_exist(xp.sqrt(mse), found)
        if self.use_huber:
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
        mae: bool,
    ) -> Array:
        """Normalize each observed Hessian by its own Cartesian dimension."""
        mask = model.get("mask")
        if self.hvp is not None:
            predicted, target = model["hvp"], labels["hvp"]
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
            diff = mask_rows(xp.reshape(predicted - target, (-1, 3 * k)), nodes)
            per_node = xp.sum(xp.square(diff), axis=1)
            if frame_id is not None:
                per_frame = segment_sum(per_node, frame_id, model["n_node"].shape[0])
            else:
                per_frame = xp.sum(xp.reshape(per_node, (-1, natoms)), axis=1)
            mse = observed_mean(per_frame * (inverse / 3) ** 2 / k, valid)
            metrics["rmse_hvp"] = xp.sqrt(mse)
            return mse

        hessian = model["hessian"]
        xp = array_api_compat.array_namespace(hessian)
        frames = label_frames(labels, "hessian")
        found = has_labels(frames)
        valid = frames if nonempty is None else nonempty & frames
        shape = (-1, 3 * natoms, 3 * natoms)
        diff = xp.reshape(labels["hessian"], shape) - xp.reshape(hessian, shape)
        if mask is None:
            diff = mask_rows(diff, valid)
        else:
            # Each matrix entry depends on two independently masked sites.
            active = xp.astype(mask, xp.bool, copy=False) & valid[:, None]
            diff = mask_pairs(diff, active, ncomp=3)

        def mean(error: Array) -> Array:
            per_frame = xp.sum(error, axis=(-1, -2)) * (inverse / 3) ** 2
            return observed_mean(per_frame, valid)

        mse = mean(xp.square(diff))
        metrics["rmse_h"] = self.display_if_exist(xp.sqrt(mse), found)
        if mae or self.loss_func == "mae":
            l1 = mean(absolute_error(diff))
            if mae:
                metrics["mae_h"] = self.display_if_exist(l1, found)
            if self.loss_func == "mae":
                return l1
        return mse

    def _additional_loss(
        self,
        ratio: float,
        natoms: int,
        model: dict[str, Array],
        labels: dict[str, Array],
        frame_id: Array | None,
        metrics: dict[str, Array],
        mae: bool,
    ) -> Array | None:
        """Return additional terms supplied by specialized energy objectives."""
        return None

    def _force_metrics(self, prefix: str) -> dict[str, Diagnostic]:
        if self.has_f:
            return {f"{prefix}_{self.force_metric}": Diagnostic("atom", ("force",))}
        return {}

    @property
    def training_metrics(self) -> dict[str, Diagnostic]:
        """Declare sampling units after per-frame normalization of extensive terms."""
        prefix = "rmse" if self.loss_func == "mse" else "mae"
        metrics = {"rmse": Diagnostic("objective")}
        if self.has_e:
            metrics[f"{prefix}_e"] = Diagnostic("populated", ("energy",))
        metrics.update(self._force_metrics(prefix))
        if self.has_v:
            metrics[f"{prefix}_v"] = Diagnostic("populated", ("virial",))
        if self.has_ae:
            metrics[f"{prefix}_ae"] = Diagnostic("atom", ("atom_ener",))
        if self.has_pf:
            metrics[f"{prefix}_pf"] = Diagnostic("atom", self._pf_labels)
        if self.has_gf:
            metrics["rmse_gf"] = Diagnostic("frame", ("force", "drdq"))
        if self.hvp is not None:
            # Projection requires a Hessian on every real frame.
            metrics["rmse_hvp"] = Diagnostic("populated")
        elif self.has_h:
            metrics["rmse_h"] = Diagnostic("populated", ("hessian",))
        return metrics

    def frame_transform(
        self, type_map: list[str], stream: str = "default"
    ) -> HVPFrameTransform | None:
        """Project each Hessian in its source frame's atom order."""
        if self.hvp is None:
            return None
        return HVPFrameTransform(self.hvp.num_probes, stream)

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        requirements = []
        if self.has_e:
            requirements.append(DataRequirementItem("energy", 1, high_prec=True))
        if self.requires_force:
            requirements.append(DataRequirementItem("force", 3, atomic=True))
        if self.has_v:
            requirements.append(DataRequirementItem("virial", 9))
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
        if self.enable_atom_ener_coeff:
            requirements.append(
                DataRequirementItem(
                    "atom_ener_coeff",
                    1,
                    atomic=True,
                    default=1.0,
                    source_policy="default",
                )
            )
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
