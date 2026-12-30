# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)

from .dp_model import (
    DPModel,
)
from .model import (
    BaseModel,
)


@BaseModel.register("zbl")
class DPZBLModel(DPModel):
    """Combine DP and ZBL atomic energies by a short-range switch."""

    output_kind = "ener"
    atomic_model_cls = auto_wrapped_class(DPZBLLinearEnergyAtomicModel)
