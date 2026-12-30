# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.model.density_model import (
    DensityModelBase,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("density")
class DensityModel(DensityModelBase, DPModel):
    """Predict the electron density at grid query centers."""

    forward = DensityModelBase.call
