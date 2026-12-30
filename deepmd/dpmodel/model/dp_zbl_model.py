# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.data.system import (
    DeepmdDataSystem,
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
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float | None]:
        """Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            data used to do neighbor statistics
        type_map : list[str], optional
            The name of each type of atoms
        local_jdata : dict
            The local data refer to the current class

        Returns
        -------
        dict
            The updated local data
        float
            The minimum distance between two atoms
        """
        learned = local_jdata["dpmodel"]
        descriptor, minimum = cls._descriptor_base.update_sel(
            train_data, type_map, learned["descriptor"]
        )
        return {
            **local_jdata,
            "dpmodel": {**learned, "descriptor": descriptor},
        }, minimum
