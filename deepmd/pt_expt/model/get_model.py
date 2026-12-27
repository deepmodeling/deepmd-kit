# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch registries and runtime policy for model construction."""

import logging
from functools import (
    cache,
)

from deepmd.dpmodel.atomic_model.inner_potential import (
    InnerPotentialAtomicModel as InnerPotentialAtomicModelDP,
)
from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel as PairTabAtomicModelDP,
)
from deepmd.dpmodel.model.model_factory import (
    BackendModelFactory,
    resolve_property_model,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)
from deepmd.pt_expt.descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.fitting import (
    BaseFitting,
)
from deepmd.pt_expt.long_range import (
    BaseLongRange,
)
from deepmd.pt_expt.model.dp_linear_model import (
    LinearEnergyModel,
)
from deepmd.pt_expt.model.dp_model import (
    DPModel,
)
from deepmd.pt_expt.model.dp_zbl_model import (
    DPZBLModel,
)
from deepmd.pt_expt.model.model import (
    BaseModel,
)
from deepmd.pt_expt.model.spin_ener_model import (
    SpinEnergyModel,
)

log = logging.getLogger(__name__)


@cache
def _warn_compile_option() -> None:
    log.warning(
        "`model.use_compile` has no effect on the pt_expt backend. "
        "Set `training.enable_compile` instead."
    )


class _TorchModelFactory(BackendModelFactory):
    def _property_config(self, data: dict) -> dict:
        return resolve_property_model(data) or data

    def _dpa4_config(
        self, data: dict, *, composition_pairs: list[list[int]] | None = None
    ) -> dict:
        if data.get("use_compile"):
            _warn_compile_option()
        return super()._dpa4_config(data, composition_pairs=composition_pairs)


get_model = _TorchModelFactory(
    descriptor_base=BaseDescriptor,
    fitting_base=BaseFitting,
    model_base=BaseModel,
    backend_name="pt_expt",
    atomic_model=DPModel.atomic_model_cls,
    pairtab_model=auto_wrapped_class(PairTabAtomicModelDP),
    zbl_model=DPZBLModel,
    inner_potential_model=auto_wrapped_class(InnerPotentialAtomicModelDP),
    linear_atomic_model=LinearEnergyModel.atomic_model_cls,
    long_range_base=BaseLongRange,
    spin_model=SpinEnergyModel,
).get_model
