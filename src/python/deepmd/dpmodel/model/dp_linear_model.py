# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .ener_model import (
    EnergyModel,
)


@BaseModel.register("linear_ener")
@BaseModel.register("linear")
class LinearEnergyModel(EnergyModel):
    r"""Energy model over a linear combination of atomic models.

    The atomic energy is the weighted sum of the children's atomic
    energies; on the NeighborGraph route every child consumes the same
    graph, so the summed energy differentiates through one shared edge
    backward. Used e.g. for analytical bridging compositions
    (learned model + :class:`~deepmd.dpmodel.atomic_model.inner_potential.InnerPotentialAtomicModel`).
    """

    atomic_model_cls = LinearEnergyAtomicModel
