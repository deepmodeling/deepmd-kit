# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )


@BaseModel.register("zbl")
class DPZBLModel(DPModel):
    r"""Combine DP and ZBL atomic energies by a short-range switch.

    For the soft minimum neighbor distance :math:`\sigma_i`, define
    :math:`u_i=(\sigma_i-r_{\min})/(r_{\max}-r_{\min})` and

    .. math::

       s_i=\begin{cases}
       1,&\sigma_i<r_{\min},\\
       1-10u_i^3+15u_i^4-6u_i^5,
       &r_{\min}\leq\sigma_i<r_{\max},\\
       0,&\sigma_i\geq r_{\max}.
       \end{cases}

    The total energy and forces are

    .. math::

       E=\sum_i\left[(1-s_i)E_i^{\mathrm{DP}}+s_iE_i^{\mathrm{ZBL}}\right],
       \qquad
       \mathbf F_i=-\nabla_{\mathbf r_i}E.

    Thus the force also contains derivatives of the coordinate-dependent
    switching weights in the interpolation region.
    """

    output_kind = "ener"
    atomic_model_cls = DPZBLLinearEnergyAtomicModel

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """The switch and pair table share the learned model's neighborhood."""
        learned = super().update_sel(config["dpmodel"], selector)
        return {**config, "dpmodel": learned}
