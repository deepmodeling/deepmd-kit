# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.model.spin_model import SpinModel as SpinModelDP
from deepmd.pt_expt.common import (
    register_dpmodel_mapping,
)

from .model import (
    BaseModel,
)
from .spin_model import (
    SpinModel,
)


@BaseModel.register("spin_ener")
class SpinEnergyModel(SpinModel):
    """Energy and magnetic forces from virtual spin sites."""

    model_type = "ener"


register_dpmodel_mapping(
    SpinModelDP, lambda model: SpinEnergyModel.deserialize(model.serialize())
)
