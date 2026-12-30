# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

from .dpa4 import (
    dpa4_model_config,
)
from .dpa4c import _config as dpa4c_config

KERNELS = {
    "les": {"type": "les", "alpha": 0.8},
    "sog": {"type": "sog", "amplitude": [0.7, -0.2, 0.1], "width": [0.8, 1.7, 3.2]},
}


CHANNELS = {"les": 1, "sog": 3}


NEUTRAL = {"source": "neutral"}


def long_range_config(kernel: str, constraint: dict | None = NEUTRAL) -> dict:
    """Build an independent latent-charge definition for the selected kernel."""
    return {
        "type": "latent_charge",
        "channels": CHANNELS[kernel],
        "charge_net": {"neuron": [8, 8], "precision": "float64", "seed": 23},
        "kernel": copy.deepcopy(KERNELS[kernel]),
        "charge_constraint": copy.deepcopy(constraint),
    }


def _config(
    kernel: str = "les",
    constraint: dict | None = NEUTRAL,
    descriptor: str = "dpa4c",
) -> dict:
    """Build a small float64 model with a long-range module."""
    config = {"dpa4": dpa4_model_config, "dpa4c": dpa4c_config}[descriptor]()
    if descriptor == "dpa4c":
        config["descriptor"].update(channels=8, lmax=2)
    config["type_map"] = ["A", "B"]
    config["long_range"] = long_range_config(kernel, constraint)
    return config
