# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training configurations for shared or synthetic periodic water systems."""

import os

from .data_files import (
    WATER_TRAIN,
    WATER_VALIDATION,
)


def _make_config(
    train_system: str = WATER_TRAIN,
    validation_system: str = WATER_VALIDATION,
    *,
    numb_steps: int = 5,
) -> dict:
    """Construct a small SE-A model and its training and validation batches."""
    return {
        "model": {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [6, 12],
                "rcut_smth": 0.50,
                "rcut": 3.00,
                "neuron": [8, 16],
                "resnet_dt": False,
                "axis_neuron": 4,
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [16, 16],
                "resnet_dt": True,
                "seed": 1,
            },
            "data_stat_nbatch": 1,
        },
        "learning_rate": {
            "type": "exp",
            "decay_steps": 500,
            "start_lr": 0.001,
            "stop_lr": 3.51e-8,
        },
        "loss": {
            "type": "ener",
            "start_pref_e": 0.02,
            "limit_pref_e": 1,
            "start_pref_f": 1000,
            "limit_pref_f": 1,
            "start_pref_v": 0,
            "limit_pref_v": 0,
        },
        "training": {
            "training_data": {
                "systems": [train_system],
                "batch_size": 1,
            },
            "validation_data": {
                "systems": [validation_system],
                "batch_size": 1,
                "numb_btch": 1,
            },
            "numb_steps": numb_steps,
            "seed": 10,
            "disp_file": "lcurve.out",
            "disp_freq": 5,
            "save_freq": numb_steps,
        },
    }


def _create_small_system(
    path: str, natoms_o: int = 2, natoms_h: int = 4, nframes: int = 10
) -> None:
    """Create a minimal deepmd data system with few atoms."""
    import numpy as np

    natoms = natoms_o + natoms_h
    set_dir = os.path.join(path, "set.000")
    os.makedirs(set_dir, exist_ok=True)

    with open(os.path.join(path, "type.raw"), "w") as f:
        for _ in range(natoms_o):
            f.write("0\n")
        for _ in range(natoms_h):
            f.write("1\n")
    with open(os.path.join(path, "type_map.raw"), "w") as f:
        f.write("O\nH\n")

    rng = np.random.default_rng(42)
    box_len = 5.0
    box = np.zeros((nframes, 9), dtype=np.float32)
    box[:, 0] = box_len
    box[:, 4] = box_len
    box[:, 8] = box_len
    coord = rng.uniform(0, box_len, size=(nframes, natoms * 3)).astype(np.float32)
    energy = rng.normal(-100, 10, size=(nframes,)).astype(np.float32)
    force = rng.normal(0, 1, size=(nframes, natoms * 3)).astype(np.float32)
    virial = rng.normal(0, 1, size=(nframes, 9)).astype(np.float32)
    np.save(os.path.join(set_dir, "coord.npy"), coord)
    np.save(os.path.join(set_dir, "force.npy"), force)
    np.save(os.path.join(set_dir, "energy.npy"), energy)
    np.save(os.path.join(set_dir, "box.npy"), box)
    np.save(os.path.join(set_dir, "virial.npy"), virial)
