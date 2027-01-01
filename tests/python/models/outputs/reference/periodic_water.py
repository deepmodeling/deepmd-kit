# SPDX-License-Identifier: LGPL-3.0-or-later
"""Seeded models for the six-atom periodic water geometry."""

from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)


def attention_energy_config(seed: int) -> dict:
    """Use a common attention backbone for blended and tabulated potentials."""
    return {
        "descriptor": {
            "type": "se_atten",
            "sel": 40,
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn": 8,
            "attn_layer": 2,
            "attn_dotr": True,
            "activation_function": "tanh",
            "normalize": False,
            "temperature": 1.0,
            "set_davg_zero": True,
            "type_one_side": True,
            "seed": seed,
        },
        "fitting_net": {
            "neuron": [5, 5],
            "resnet_dt": True,
            "precision": "float64",
            "seed": seed,
        },
    }


def blended_energy_config() -> dict:
    return {
        "type_map": ["O", "H", "B"],
        "use_srtab": SYNTHETIC_THREE_TYPE_TABLE,
        "smin_alpha": 0.1,
        "sw_rmin": 0.2,
        "sw_rmax": 4.0,
        **attention_energy_config(seed=1),
    }


def standard_model_config(fitting: dict, descriptor: dict | None = None) -> dict:
    """Build a deterministic two-element model for each fitting head."""
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [20, 20],
            "rcut": 6.0,
            "rcut_smth": 1.8,
            "neuron": [2, 4, 8],
            "axis_neuron": 8,
            "resnet_dt": False,
            "precision": "float64",
            "type_one_side": True,
            "seed": 1,
            **(descriptor or {}),
        },
        "fitting_net": {
            "neuron": [4, 4, 4],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1,
            **fitting,
        },
    }


def dpa3_descriptor_config() -> dict:
    """Build the two-cutoff DPA3 descriptor used for conditioning and statistics."""
    return {
        "type": "dpa3",
        "repflow": {
            "n_dim": 20,
            "e_dim": 10,
            "a_dim": 8,
            "nlayers": 3,
            "e_rcut": 6.0,
            "e_rcut_smth": 5.0,
            "e_sel": 10,
            "a_rcut": 4.0,
            "a_rcut_smth": 3.5,
            "a_sel": 8,
            "axis_neuron": 4,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
        },
        "precision": "float64",
        "seed": 1,
    }
