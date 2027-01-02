# SPDX-License-Identifier: LGPL-3.0-or-later

import copy
from copy import (
    deepcopy,
)

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    NativeSpinEnergyModel,
)
from tests.cases.model_inputs.dpa4 import (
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
    model = build(copy.deepcopy(config))
    descriptor = model.atomic_model.descriptor
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    model.atomic_model.descriptor = type(descriptor).deserialize(data)
    return model.to(device).eval()


def native_spin_model(type_map: list[str], *, rcut: float, sel: int) -> dict:
    """Return a two-species DPA4 model with a magnetic first species."""
    return {
        "type": "dpa4",
        "type_map": type_map,
        "descriptor": {
            "type": "dpa4",
            "rcut": rcut,
            "sel": sel,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [8],
            "precision": "float64",
            "seed": 1,
        },
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


# Small native-spin descriptors and their default fitting heads for Fe-C transfer tests.
_NATIVE_SPIN_DESCRIPTORS = {
    "dpa4": (
        {
            "type": "dpa4",
            "rcut": 4.0,
            "sel": 8,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 17,
        },
        "dpa4_ener",
    ),
    "dpa4c": (
        {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 8,
            "precision": "float64",
            "seed": 17,
        },
        "ener",
    ),
}


def _native_spin_config(descriptor_key: str, use_spin: list[bool]) -> dict:
    """Build a native-spin model config over the type map ``["Fe", "C"]``."""
    descriptor, fitting_type = _NATIVE_SPIN_DESCRIPTORS[descriptor_key]
    config = {
        "type_map": ["Fe", "C"],
        "descriptor": deepcopy(descriptor),
        "fitting_net": {
            "type": fitting_type,
            "neuron": [8],
            "precision": "float64",
            "seed": 19,
        },
        "spin": {"use_spin": use_spin, "scheme": "native"},
    }
    if descriptor_key == "dpa4":
        config["type"] = "dpa4"
    return config
