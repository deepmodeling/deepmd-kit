# SPDX-License-Identifier: LGPL-3.0-or-later
"""Minimal energy model for training and round-trip tests."""

from typing import (
    Any,
)


def energy_model_params() -> dict[str, Any]:
    """Return a two-species SE-A model with frame and atomic parameters."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [4, 4],
            "rcut": 3.0,
            "rcut_smth": 2.5,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8],
            "numb_fparam": 1,
            "numb_aparam": 1,
            "precision": "float64",
            "seed": 1,
        },
    }
