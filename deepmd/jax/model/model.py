# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.model.model_factory import (
    BackendModelFactory,
)
from deepmd.jax.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.jax.atomic_model.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.jax.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.jax.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.jax.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.jax.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.model.dp_zbl_model import (
    DPZBLModel,
)


class _JAXModelFactory(BackendModelFactory):
    def get_model(self, data: dict) -> BaseModel:
        """Apply JAX low-rank adapters after constructing the complete model."""
        if data.get("lora") is None:
            return super().get_model(data)

        from deepmd.jax.descriptor.lora import (
            apply_lora_to_sezm,
        )

        data = data.copy()
        lora = data.pop("lora")
        model = super().get_model(data)
        apply_lora_to_sezm(model, rank=int(lora["rank"]), alpha=lora.get("alpha"))
        return model


get_model = _JAXModelFactory(
    descriptor_base=BaseDescriptor,
    fitting_base=BaseFitting,
    model_base=BaseModel,
    backend_name="JAX",
    atomic_model=DPAtomicModel,
    pairtab_model=PairTabAtomicModel,
    zbl_model=DPZBLModel,
    inner_potential_model=InnerPotentialAtomicModel,
    linear_atomic_model=LinearEnergyAtomicModel,
).get_model
