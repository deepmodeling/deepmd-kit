# SPDX-License-Identifier: LGPL-3.0-or-later
import os
from copy import (
    deepcopy,
)

import numpy as np

from .data_files import (
    WATER_DATA,
)

# ---------------------------------------------------------------------------
# Descriptor configs (small models for fast testing)
# ---------------------------------------------------------------------------
_descriptor_se_e2_a = {
    "type": "se_e2_a",
    "sel": [6, 12],
    "rcut_smth": 0.50,
    "rcut": 3.00,
    "neuron": [8, 16],
    "resnet_dt": False,
    "axis_neuron": 4,
    "type_one_side": True,
    "seed": 1,
}


_descriptor_dpa3 = {
    "type": "dpa3",
    "repflow": {
        "n_dim": 8,
        "e_dim": 5,
        "a_dim": 4,
        "nlayers": 2,
        "e_rcut": 3.0,
        "e_rcut_smth": 0.5,
        "e_sel": 12,
        "a_rcut": 3.0,
        "a_rcut_smth": 0.5,
        "a_sel": 8,
        "axis_neuron": 4,
        "a_compress_rate": 1,
        "a_compress_e_rate": 2,
        "a_compress_use_split": True,
        "update_angle": True,
        "update_style": "res_residual",
        "update_residual": 0.1,
        "update_residual_init": "const",
        "smooth_edge_update": True,
    },
    "activation_function": "silut:10.0",
    "use_tebd_bias": False,
    "precision": "float32",
    "concat_output_tebd": False,
}


_fitting_net = {
    "neuron": [16, 16],
    "resnet_dt": True,
    "seed": 1,
}


def _make_multitask_config(
    descriptor: dict,
    data_dir: str = WATER_DATA,
    numb_steps: int = 1,
    share_fitting: bool = False,
) -> dict:
    """Build a multi-task config with the given descriptor."""
    type_map = ["O", "H"]
    fitting = deepcopy(_fitting_net)

    shared_dict: dict = {
        "my_type_map": type_map,
        "my_descriptor": deepcopy(descriptor),
    }

    if share_fitting:
        shared_fitting = deepcopy(fitting)
        shared_fitting["dim_case_embd"] = 2
        shared_dict["my_fitting"] = shared_fitting
        fitting_ref_1: dict | str = "my_fitting"
        fitting_ref_2: dict | str = "my_fitting"
    else:
        fitting_ref_1 = deepcopy(fitting)
        fitting_ref_2 = deepcopy(fitting)

    config = {
        "model": {
            "shared_dict": shared_dict,
            "model_dict": {
                "model_1": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": fitting_ref_1,
                    "data_stat_nbatch": 1,
                },
                "model_2": {
                    "type_map": "my_type_map",
                    "descriptor": "my_descriptor",
                    "fitting_net": fitting_ref_2,
                    "data_stat_nbatch": 1,
                },
            },
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss_dict": {
            "model_1": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
            "model_2": {
                "type": "ener",
                "start_pref_e": 0.02,
                "limit_pref_e": 1,
                "start_pref_f": 1000,
                "limit_pref_f": 1,
                "start_pref_v": 0,
                "limit_pref_v": 0,
            },
        },
        "training": {
            "model_prob": {
                "model_1": 0.5,
                "model_2": 0.5,
            },
            "data_dict": {
                "model_1": {
                    "stat_file": "./stat_files/model_1",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
                "model_2": {
                    "stat_file": "./stat_files/model_2",
                    "training_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                    },
                    "validation_data": {
                        "systems": [data_dir],
                        "batch_size": 1,
                        "numb_btch": 1,
                    },
                },
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 1,
            "save_freq": numb_steps,
        },
    }
    return config


def _generate_random_data_dir(
    path: str,
    atom_types: list[int],
    nframes: int,
    seed: int,
    nfparam: int = 0,
    naparam: int = 0,
) -> None:
    """Create a minimal deepmd data directory with random data."""
    rng = np.random.RandomState(seed)
    natoms = len(atom_types)
    os.makedirs(os.path.join(path, "set.000"), exist_ok=True)

    # type.raw
    with open(os.path.join(path, "type.raw"), "w") as f:
        for t in atom_types:
            f.write(f"{t}\n")

    # Keep neighbors inside the 3 Å cutoff even for the four-atom systems.
    box_length = 6.5
    box = np.tile((np.eye(3) * box_length).flatten(), (nframes, 1))
    np.save(os.path.join(path, "set.000", "box.npy"), box)

    # coord
    coord = rng.random((nframes, natoms * 3)) * box_length
    np.save(os.path.join(path, "set.000", "coord.npy"), coord)

    # energy
    energy = rng.random((nframes,))
    np.save(os.path.join(path, "set.000", "energy.npy"), energy)

    # force
    force = rng.random((nframes, natoms * 3))
    np.save(os.path.join(path, "set.000", "force.npy"), force)

    # fparam (frame parameters)
    if nfparam > 0:
        fparam = rng.random((nframes, nfparam))
        np.save(os.path.join(path, "set.000", "fparam.npy"), fparam)

    # aparam (atomic parameters)
    if naparam > 0:
        aparam = rng.random((nframes, natoms * naparam))
        np.save(os.path.join(path, "set.000", "aparam.npy"), aparam)
