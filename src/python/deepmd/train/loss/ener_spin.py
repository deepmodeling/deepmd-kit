# SPDX-License-Identifier: LGPL-3.0-or-later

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
        +p_{E_i}\langle(\Delta E_i)^2\rangle,

    where :math:`q=2` for intensive energy/virial normalization and :math:`q=1`
    for extensive normalization, and :math:`\mathcal M` is the set selected by
    ``mask_mag``.  Thus force and virial errors are componentwise means rather
    than means of squared vector or tensor norms.  In MAE mode the squared
    component differences are replaced by absolute differences and extensive
    terms use :math:`1/N`.  Every prefactor is interpolated using the current
    learning rate,

    .. math::
        p_X(\eta)=p_X^{\mathrm{limit}}+
        \left(p_X^{\mathrm{start}}-p_X^{\mathrm{limit}}\right)
        \frac{\eta}{\eta_0}.

    Parameters
    ----------
    starter_learning_rate : float
        The learning rate at the start of the training.
    start_pref_e : float
        The prefactor of energy loss at the start of the training.
    limit_pref_e : float
        The prefactor of energy loss at the end of the training.
    start_pref_fr : float
        The prefactor of real force loss at the start of the training.
    limit_pref_fr : float
        The prefactor of real force loss at the end of the training.
    start_pref_fm : float
        The prefactor of magnetic force loss at the start of the training.
    limit_pref_fm : float
        The prefactor of magnetic force loss at the end of the training.
    start_pref_v : float
        The prefactor of virial loss at the start of the training.
    limit_pref_v : float
        The prefactor of virial loss at the end of the training.
    start_pref_ae : float
        The prefactor of atomic energy loss at the start of the training.
    limit_pref_ae : float
        The prefactor of atomic energy loss at the end of the training.
    start_pref_pf, limit_pref_pf : float
        Initial and limiting weights of the atom-weighted real force term.
    relative_f : float, optional
        Additive offset to the label norm when scaling real force residuals.
    enable_atom_ener_coeff : bool
        if true, the energy will be computed as \sum_i c_i E_i
    loss_func : str
        Loss function type: 'mse' or 'mae'.
    intensive_ener_virial : bool
        Divide the squared energy and virial errors by the square of the
        atom count. The default divides by the atom count.
    symm_virial : bool
        Compare only the symmetric part of predicted and labeled virials.
    """

    force_metric = "fr"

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
        self._fm = (start_pref_fm, limit_pref_fm)
        self.has_fm = any(self._fm)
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
        )

    @property
    def required_outputs(self) -> frozenset[str]:
        """Magnetic supervision adds the local field and its active-site mask."""
        outputs = super().required_outputs
        return outputs.union(("force_mag", "mask_mag")) if self.has_fm else outputs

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
            requirements.append(DataRequirementItem("force_mag", 3, atomic=True))
        return requirements
