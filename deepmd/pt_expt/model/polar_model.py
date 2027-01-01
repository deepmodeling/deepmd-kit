# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.polarizability_fitting import (
    PolarFitting,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("polar")
class PolarModel(DPModel):
    output_kind = "polar"
    fitting_type = PolarFitting
