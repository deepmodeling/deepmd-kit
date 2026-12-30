# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.fitting.dos_fitting import (
    DOSFittingNet,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("dos")
class DOSModel(DPModel):
    output_kind = "dos"
    fitting_type = DOSFittingNet
