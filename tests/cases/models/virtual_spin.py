# SPDX-License-Identifier: LGPL-3.0-or-later


SPIN_DATA = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [20, 20, 20],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [3, 6],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False, False],
        "virtual_scale": [0.3140],
    },
}


SPIN_DPA3_DATA = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 8,
            "e_dim": 6,
            "a_dim": 4,
            "nlayers": 2,
            "e_rcut": 4.0,
            "e_rcut_smth": 0.5,
            "e_sel": 8,
            "a_rcut": 3.5,
            "a_rcut_smth": 0.5,
            "a_sel": 4,
            "axis_neuron": 4,
            "update_angle": False,
        },
        "use_loc_mapping": False,
        "seed": 7,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
    "spin": {"use_spin": [True, False], "virtual_scale": [0.314]},
}
