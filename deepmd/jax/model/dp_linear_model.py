# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable linear compositions of JAX atomic energy models."""

from deepmd.dpmodel.model.dp_linear_model import (
    LinearEnergyModel as LinearEnergyModelDP,
)
from deepmd.jax.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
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


@BaseModel.register("linear_ener")
@BaseModel.register("linear")
@flax_module
class LinearEnergyModel(DPModel, LinearEnergyModelDP):
    atomic_model_cls = LinearEnergyAtomicModel
