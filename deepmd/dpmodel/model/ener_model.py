# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    ClassVar,
)

from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
)

from .dp_model import (
    DPModel,
)


class EnergyOutput:
    """Energy derivatives requested from an instance of a model."""

    output_kind: ClassVar[str] = "ener"
    hess_fitting_def: FittingOutputDef | None = None

    @property
    def _hessian_enabled(self) -> bool:
        return self.hess_fitting_def is not None

    def enable_hessian(self) -> None:
        """Request the Cartesian Hessian without changing shared fitting state."""
        if self.hess_fitting_def is None:
            self.hess_fitting_def = self.atomic_output_def().copy()
            self.hess_fitting_def["energy"].r_hessian = True

    def atomic_output_def(self) -> FittingOutputDef:
        if self.hess_fitting_def is not None:
            return self.hess_fitting_def
        return super().atomic_output_def()


@BaseModel.register("ener")
class EnergyModel(EnergyOutput, DPModel):
    r"""Energy model that predicts total energy and derived quantities.

    The model takes atomic energies from the atomic model and computes
    global properties by reduction and differentiation:

    **Reduction** (total energy):

    .. math::
        E = \sum_{i=1}^{N} E^i,

    where :math:`E^i` is the atomic energy from the atomic model.

    **Differentiation** (forces and virials):

    .. math::
        \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i},

    .. math::
        \boldsymbol{\Xi} = -\sum_{i=1}^{N} \frac{\partial E}{\partial \mathbf{r}_i} \otimes \mathbf{r}_i
        = \sum_{i=1}^{N} \mathbf{r}_i \otimes \mathbf{F}_i,

    where :math:`\mathbf{F}_i` is the force on atom :math:`i` and
    :math:`\boldsymbol{\Xi}` is the virial tensor.
    """

    fitting_type = InvarFitting
