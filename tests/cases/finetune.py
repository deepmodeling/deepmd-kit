# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)

from .training import _make_config as training_config


def _make_config(system: str, model_params: dict, numb_steps: int = 1) -> dict:
    """Use one system for both finetuning and validation."""
    config = training_config(system, system, numb_steps=numb_steps)
    config["model"] = deepcopy(model_params)
    training = config["training"]
    training["training_data"]["batch_size"] = 2
    training["validation_data"]["batch_size"] = 2
    training["disp_freq"] = 1
    return config


# Native-spin descriptors, paired with the fitting types they require. Each
# descriptor entry is deliberately tiny: these tests inspect the parameter tree
# of a freshly built model, not its predictions.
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
