# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    Any,
    Self,
)

import array_api_compat

from deepmd.data.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.evaluation.inputs import (
    MAGNETIC_FORCE_LABEL,
)
from deepmd.evaluation.metrics import (
    SPIN_FULL_VALIDATION_PROFILE,
)
from deepmd.evaluation.reduction import (
    Diagnostic,
    label_frames,
)
from deepmd.train.loss.base import (
    Loss,
    prefactor,
)
from deepmd.train.loss.ener import (
    EnergyLoss,
)
from deepmd.train.loss.reduction import (
    label_atoms,
    mask_rows,
)


@Loss.register("ener_spin")
class EnergySpinLoss(EnergyLoss):
    r"""Loss on energy, real force, magnetic force and virial for spin models.

    For mean-squared error, the objective is a weighted sum

    .. math::

        L = p_E\left\langle\frac{(\Delta E)^2}{N^q}\right\rangle
        +p_{F_r}\left\langle(\Delta F^r_{i\alpha})^2
        \right\rangle_{i,\alpha}
        +p_{F_m}\left\langle(\Delta F^m_{i\alpha})^2
        \right\rangle_{i\in\mathcal M,\alpha}
        +p_\Xi\left\langle\frac{(\Delta\Xi_{\alpha\beta})^2}{N^q}
        \right\rangle_{\alpha,\beta}
        +p_{E_i}\langle(\Delta E_i)^2\rangle
        +p_{PF}\left\langle a_i(\Delta F^r_{i\alpha})^2
        \right\rangle_{i,\alpha},

    where :math:`q=2` for intensive energy/virial normalization and :math:`q=1`
    for extensive normalization, and :math:`\mathcal M` is the set selected by
    ``mask_mag``. The optional atomic weights :math:`a_i` (``atom_pref``)
    and relative scaling (``relative_f``) apply only to real-space forces.
    The force and virial errors are componentwise means. In MAE mode the squared
    component differences are replaced by absolute differences and extensive
    terms use :math:`1/N`.  Every prefactor is interpolated using the current
    learning rate,

    .. math::
        p_X(\eta)=p_X^{\mathrm{limit}}+
        \left(p_X^{\mathrm{start}}-p_X^{\mathrm{limit}}\right)
        \frac{\eta}{\eta_0}.

    The start weight applies at ``starter_learning_rate`` and the limit
    weight at zero learning rate. Set at least one nonzero weight when
    constructing ``EnergySpinLoss`` directly. The training configuration
    enables energy, Cartesian forces and magnetic forces by default.

    Parameters
    ----------
    starter_learning_rate : float
        Reference rate :math:`\eta_0`, set by ``learning_rate.start_lr`` in
        the training configuration.
    start_pref_e, limit_pref_e : float
        Weights of the frame energy error.
    start_pref_fr, limit_pref_fr : float
        Weights of the real-space force error.
    start_pref_fm, limit_pref_fm : float
        Weights of the magnetic force error.
    start_pref_v, limit_pref_v : float
        Weights of the virial error.
    start_pref_ae, limit_pref_ae : float
        Weights of the atomic energy error.
    start_pref_pf, limit_pref_pf : float
        Weights of the atom-weighted real-space force error.
    relative_f : float, optional
        Additive offset to the label norm when scaling real-space force residuals.
    enable_atom_ener_coeff : bool
        Compute the frame energy as :math:`\sum_i c_i E_i` using coefficients
        from ``atom_ener_coeff``.
    loss_func : str
        Use squared errors (``mse``) or absolute errors (``mae``).
    intensive_ener_virial : bool
        Divide the squared energy and virial errors by the square of the
        atom count. The default divides by the atom count.
    symm_virial : bool
        Compare only the symmetric part of predicted and labeled virials.
    """

    force_metric = "fr"
    validation_profile = SPIN_FULL_VALIDATION_PROFILE

    @classmethod
    def from_config(cls, model: Any, start_lr: float, **params: Any) -> Self:
        """Check magnetic supervision against the model bound to this task."""
        loss = super().from_config(model, start_lr, **params)
        if loss.has_fm and not model.has_spin():
            raise ValueError("Magnetic force supervision requires a spin model.")
        return loss

    def __init__(
        self,
        starter_learning_rate: float = 1.0,
        start_pref_e: float = 0.0,
        limit_pref_e: float = 0.0,
        start_pref_fr: float = 0.0,
        limit_pref_fr: float = 0.0,
        start_pref_fm: float = 0.0,
        limit_pref_fm: float = 0.0,
        start_pref_v: float = 0.0,
        limit_pref_v: float = 0.0,
        start_pref_ae: float = 0.0,
        limit_pref_ae: float = 0.0,
        start_pref_pf: float = 0.0,
        limit_pref_pf: float = 0.0,
        relative_f: float | None = None,
        enable_atom_ener_coeff: bool = False,
        loss_func: str = "mse",
        intensive_ener_virial: bool = False,
        symm_virial: bool = False,
    ) -> None:
        magnetic_weights = (start_pref_fm, limit_pref_fm)
        super().__init__(
            starter_learning_rate=starter_learning_rate,
            start_pref_e=start_pref_e,
            limit_pref_e=limit_pref_e,
            start_pref_f=start_pref_fr,
            limit_pref_f=limit_pref_fr,
            start_pref_v=start_pref_v,
            limit_pref_v=limit_pref_v,
            start_pref_ae=start_pref_ae,
            limit_pref_ae=limit_pref_ae,
            start_pref_pf=start_pref_pf,
            limit_pref_pf=limit_pref_pf,
            relative_f=relative_f,
            enable_atom_ener_coeff=enable_atom_ener_coeff,
            loss_func=loss_func,
            intensive_ener_virial=intensive_ener_virial,
            symm_virial=symm_virial,
            _magnetic_weights=magnetic_weights,
        )
        self._fm = magnetic_weights
        self.has_fm = any(magnetic_weights)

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
        """Supervise magnetic sites independently of atomic-energy exclusions."""
        if not self.has_fm:
            return None
        xp = array_api_compat.array_namespace(model["force_mag"])
        frames = label_frames(labels, "force_mag")
        nodes = label_atoms(frames, model["mask_mag"], natoms, frame_id)
        diff = xp.reshape(labels["force_mag"], (-1, 3)) - xp.reshape(
            model["force_mag"], (-1, 3)
        )
        return prefactor(*self._fm, ratio) * self._atomic_loss(
            mask_rows(diff, nodes), nodes, frames, "fm", metrics, mae
        )

    def _force_metrics(self, prefix: str) -> dict[str, Diagnostic]:
        """Magnetic and real forces have independent labels and site selections."""
        metrics = super()._force_metrics(prefix)
        if self.has_fm:
            metrics[f"{prefix}_fm"] = Diagnostic("magnetic", ("force_mag",))
        return metrics

    @property
    def label_requirement(self) -> list[DataRequirementItem]:
        """Return data label requirements needed for this loss calculation."""
        requirements = super().label_requirement
        if self.has_fm:
            requirements.append(MAGNETIC_FORCE_LABEL)
        return requirements
