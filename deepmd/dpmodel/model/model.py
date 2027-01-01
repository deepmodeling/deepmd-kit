# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.atomic_model.dp_atomic_model import (
    DPAtomicModel,
)
from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotentialAtomicModel,
)
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.long_range import (
    BaseLongRange,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.dp_zbl_model import (
    DPZBLModel,
)
from deepmd.dpmodel.model.model_factory import (
    DPA4_DESCRIPTOR_TYPES,
    BackendModelFactory,
)
from deepmd.dpmodel.model.spin_model import (
    SpinModel,
)


class _DPModelFactory(BackendModelFactory):
    def _spin_model(self, data: dict) -> SpinModel:
        if data["descriptor"]["type"] in DPA4_DESCRIPTOR_TYPES:
            raise NotImplementedError(
                "DPA4/SeZM requires native spin and does not support deepspin."
            )
        return super()._spin_model(data)


get_model = _DPModelFactory(
    descriptor_base=BaseDescriptor,
    fitting_base=BaseFitting,
    model_base=BaseModel,
    backend_name="DP",
    atomic_model=DPAtomicModel,
    pairtab_model=PairTabAtomicModel,
    linear_atomic_model=LinearEnergyAtomicModel,
    zbl_model=DPZBLModel,
    inner_potential_model=InnerPotentialAtomicModel,
    long_range_base=BaseLongRange,
    spin_model=SpinModel,
).get_model
