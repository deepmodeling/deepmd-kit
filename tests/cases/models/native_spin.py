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

from .dpa4 import (
    jitter_zero_arrays,
    native_spin_config,
)

NATIVE_SPIN_CONFIG = {"type": "dpa4", **native_spin_config()}
COMBINED_CHG_SPIN_CONFIG = copy.deepcopy(NATIVE_SPIN_CONFIG)
COMBINED_CHG_SPIN_CONFIG["descriptor"]["add_chg_spin_ebd"] = True


def build_response_model(
    config: dict = NATIVE_SPIN_CONFIG,
    seed: int = 21,
    device: str | torch.device = "cpu",
) -> NativeSpinEnergyModel:
    """Activate the descriptor projections used by the magnetic forces."""
    model = get_model(copy.deepcopy(config))
    descriptor = model.atomic_model.descriptor
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    model.atomic_model.descriptor = type(descriptor).deserialize(data)
    return model.to(device).eval()
