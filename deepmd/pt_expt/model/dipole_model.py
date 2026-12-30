# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.dipole_fitting import (
    DipoleFitting,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("dipole")
class DipoleModel(DPModel):
    output_kind = "dipole"
    fitting_type = DipoleFitting
