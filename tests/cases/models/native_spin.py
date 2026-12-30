# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import numpy as np
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    NativeSpinEnergyModel,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)

from .dpa4 import (
    jitter_zero_arrays,
    native_spin_config,
)

NATIVE_SPIN_CONFIG = {"type": "dpa4", **native_spin_config()}
COMBINED_CHG_SPIN_CONFIG = copy.deepcopy(NATIVE_SPIN_CONFIG)
COMBINED_CHG_SPIN_CONFIG["descriptor"]["add_chg_spin_ebd"] = True


def _build_native_spin_model_cpu(seed: int = 21) -> NativeSpinEnergyModel:
    """Build a CPU model with nonzero residual and spin projections.

    Nonzero projections ensure that exported magnetic forces depend on spin.
    """
    cpu = torch.device("cpu")
    model = get_model(NATIVE_SPIN_CONFIG)
    ds = model.atomic_model.descriptor
    data = ds.serialize()
    data = jitter_zero_arrays(data, np.random.default_rng(seed))
    model.atomic_model.descriptor = DescrptDPA4.deserialize(data).to(cpu)
    return model.to(cpu).eval()
