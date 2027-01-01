# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    ClassVar,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_rows,
    xp_type_indices,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    ModelOutputDef,
)

from .dp_model import (
    DPModel,
)


class EnergyOutput:
    """Energy derivatives requested from an instance of a model."""

    output_kind: ClassVar[str] = "ener"
    full_graph_head: ClassVar[bool] = True
    fitting_type = InvarFitting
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


class MagneticEnergyOutput:
    """Report magnetic activity on physical atoms for either spin geometry."""

    @staticmethod
    def has_spin() -> bool:
        """Return whether the energy depends on per-atom magnetic moments."""
        return True

    def model_output_def(self) -> ModelOutputDef:
        """Request magnetic derivatives without modifying the backbone definition."""
        definition = self.atomic_output_def().copy()
        definition["energy"].magnetic = True
        return ModelOutputDef(definition)

    def magnetic_mask(self, atype: Array) -> Array:
        """Look up magnetic species on flat or batched sites, excluding padding.

        Activity is independent of the sign or magnitude of virtual displacements.
        The result has shape ``atype.shape + (1,)``.
        """
        xp = array_api_compat.array_namespace(atype)
        atype = xp_type_indices(atype)
        real = atype >= 0
        indices = xp.reshape(xp.where(real, atype, 0), (-1,))
        mask = xp.asarray(self.spin_mask, device=array_api_compat.device(atype))
        active = xp.reshape(xp_take_rows(mask, indices), atype.shape)
        return (real & (active != 0))[..., None]


@BaseModel.register("ener")
class EnergyModel(EnergyOutput, DPModel):
    r"""Predict atomic energies and their sum :math:`E = \sum_i E_i`.

    The reference model returns atomic and total energies. A differentiable
    backend also evaluates forces and virials. For a uniform deformation
    :math:`\mathbf r \mapsto (I + \epsilon)\mathbf r` applied to positions
    and cell vectors, the conventions are

    .. math::

        \mathbf F_i = -\frac{\partial E}{\partial \mathbf r_i},
        \qquad
        \Xi_{ab} = -\left.\frac{\partial E}{\partial \epsilon_{ab}}\right|_{\epsilon=0}.

    When the energy depends on the deformation only through Cartesian
    coordinates, :math:`\boldsymbol{\Xi} = \sum_i \mathbf F_i \otimes \mathbf r_i`.
    """
