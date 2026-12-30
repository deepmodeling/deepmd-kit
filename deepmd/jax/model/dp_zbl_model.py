# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel as DPZBLModelDP
from deepmd.jax.atomic_model.linear_atomic_model import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.jax.common import (
    flax_module,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.model.dp_model import (
    DPModel,
)


@BaseModel.register("zbl")
@flax_module
class DPZBLModel(DPModel, DPZBLModelDP):
    atomic_model_cls = DPZBLLinearEnergyAtomicModel
