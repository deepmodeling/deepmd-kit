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
    """Combine atomic energies from components sharing one neighbor graph.

    Each atomic energy is a weighted sum of component energies. Each component
    selects its neighborhood from the shared graph. In a differentiable backend
    all terms contribute to the gradient of the same edge vectors. An analytical
    bridge, for example, adds an inner potential to a learned energy.
    """

    atomic_model_cls = LinearEnergyAtomicModel
