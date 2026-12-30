# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.dipole_fitting import (
    DipoleFitting,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("dipole")
class DipoleModel(DPModel):
    r"""Atomic dipole model reconstructed from descriptor rotation matrices.

    The fitting network predicts local coefficients and contracts them with
    the equivariant descriptor output:

    .. math::

       \mathbf M_i=F_\theta(\mathcal D_i),\qquad
       \boldsymbol\mu_i=\mathbf M_i\mathbf R_i,

    where :math:`\mathbf R_i\in\mathbb R^{m_1\times3}` is the descriptor
    rotation matrix.  This contraction produces the lab-frame vector.

    Frame dipoles are additive: :math:`\boldsymbol\mu=\sum_i\boldsymbol\mu_i`.
    """

    output_kind = "dipole"
    fitting_type = DipoleFitting
