# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import numpy as np

from deepmd.config.factory import (
    get_model,
)

from .dpa4 import (
    jitter_zero_arrays,
)


def _config() -> dict:
    return {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 16,
            "lmax": 4,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [16, 16],
            "precision": "float64",
            "seed": 19,
        },
    }


def _compressed_config(channels: int = 8, lmax: int | None = None) -> dict:
    config = _config()
    descriptor = config["descriptor"]
    descriptor["channels"] = channels
    descriptor["lmax"] = (3 if channels == 128 else 2) if lmax is None else lmax
    descriptor["n_radial"] = 8
    descriptor["precision"] = "float32"
    fitting = config["fitting_net"]
    fitting["neuron"] = [32, 32]
    fitting["activation_function"] = "silu"
    fitting["precision"] = "float32"
    # The fused fitting operator has no per-layer timestep, and the shipped
    # DPA4C grades do not use one either, so the compact canonical path is
    # only reachable without it.
    fitting["resnet_dt"] = False
    return config


def native_spin_config() -> dict:
    """Return the NiO model shared by the graph and Kokkos clients."""
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


def native_spin_weights(config: dict) -> dict:
    """Activate the residual and spin projections before freezing or compression."""
    model = get_model(copy.deepcopy(config))
    return jitter_zero_arrays(model.serialize(), np.random.default_rng(20260817))
