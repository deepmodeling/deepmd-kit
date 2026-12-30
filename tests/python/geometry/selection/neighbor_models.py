# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy models for bounded neighbor selection and external candidate rows."""

import copy

_RADIAL = {
    "type": "se_e2_r",
    "sel": [20, 20, 8],
    "rcut_smth": 0.5,
    "rcut": 4.0,
    "neuron": [6, 12],
    "resnet_dt": False,
    "seed": 1,
}
_ANGULAR = {**_RADIAL, "type": "se_e2_a", "axis_neuron": 4}
_ATTENTION = {
    "sel": 40,
    "rcut_smth": 0.5,
    "rcut": 4.0,
    "neuron": [6, 12, 24],
    "axis_neuron": 4,
    "attn": 16,
    "attn_layer": 2,
    "attn_dotr": True,
    "attn_mask": False,
    "activation_function": "tanh",
    "seed": 1,
}
_DPA1 = {
    **_ATTENTION,
    "type": "se_atten",
    "scaling_factor": 1.0,
    "normalize": False,
    "temperature": 1.0,
    "set_davg_zero": True,
    "type_one_side": True,
}
DESCRIPTORS = {
    "se_e2_a": _ANGULAR,
    "se_r": _RADIAL,
    "se_e3": {**_RADIAL, "type": "se_e3", "sel": [12, 12, 4]},
    "dpa1": {**_DPA1, "smooth_type_embedding": False},
    "dpa1_smooth": {**_DPA1, "smooth_type_embedding": True},
    "se_atten_v2": {**_ATTENTION, "type": "se_atten_v2", "set_davg_zero": False},
    "dpa2": {
        "type": "dpa2",
        "repinit": {
            "rcut": 6.0,
            "rcut_smth": 2.0,
            "nsel": 30,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "activation_function": "tanh",
        },
        "repformer": {
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "nsel": 20,
            "nlayers": 2,
            "g1_dim": 8,
            "g2_dim": 5,
            "attn2_hidden": 3,
            "attn2_nhead": 1,
            "attn1_hidden": 5,
            "attn1_nhead": 1,
            "axis_neuron": 4,
            "update_h2": False,
            "update_g1_has_conv": True,
            "update_g1_has_grrg": True,
            "update_g1_has_drrd": True,
            "update_g1_has_attn": True,
            "update_g2_has_g1g1": True,
            "update_g2_has_attn": True,
            "attn2_has_gate": True,
        },
        "seed": 1,
        "add_tebd_to_repinit_out": False,
    },
    "dpa3": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 12,
            "e_dim": 8,
            "a_dim": 6,
            "nlayers": 2,
            "e_rcut": 6.0,
            "e_rcut_smth": 3.0,
            "e_sel": 20,
            "a_rcut": 4.0,
            "a_rcut_smth": 2.0,
            "a_sel": 10,
            "axis_neuron": 4,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
        },
        "activation_function": "tanh",
        "use_tebd_bias": False,
        "concat_output_tebd": False,
        "seed": 1,
    },
    "hybrid": {"type": "hybrid", "list": [copy.deepcopy(_ANGULAR), _RADIAL]},
}


def model_config(name: str) -> dict:
    """Give each model independent descriptor settings and the same energy head."""
    return {
        "type_map": ["O", "H", "B"],
        "descriptor": copy.deepcopy(DESCRIPTORS[name]),
        "fitting_net": {"neuron": [8, 8], "resnet_dt": True, "seed": 1},
    }
