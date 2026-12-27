# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.pt_expt.common import (
    auto_wrapped_class,
)

from .ener_model import (
    EnergyModelCommon,
)
from .model import (
    BaseModel,
)


@BaseModel.register("linear_ener")
@BaseModel.register("linear")
class LinearEnergyModel(EnergyModelCommon):
    """Compose energy terms on one model interface and one neighbor graph."""

    atomic_model_cls = auto_wrapped_class(LinearEnergyAtomicModel)

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]]
    ) -> None:
        """Recompute the input statistics of every learned sub-model's fitting net."""
        self.atomic_model.compute_fitting_input_stats(sampled_func)
