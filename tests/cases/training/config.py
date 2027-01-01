# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small training inputs for model, transfer and data tests."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np

from deepmd.config.compat import (
    migrate_training_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.presets import (
    resolve_model_input,
)

from ..data.columns import (
    write_system,
)
from ..models.dpa4c import (
    water_model,
)
from ..paths import (
    NIO_SINGLE,
    WATER_TRAIN,
    WATER_VALIDATION,
)


def minimal_input(model: dict) -> dict:
    """Wrap a model definition in a one-step training input for normalization."""
    return {
        "model": deepcopy(model),
        "training": {"training_data": {"systems": ["dummy"]}, "numb_steps": 1},
        "loss": {"type": "ener"},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
    }


def normalize_model(model: dict) -> dict:
    """Resolve model defaults using the training input schema."""
    config = minimal_input(model)
    config["model"], _ = resolve_model_input(config["model"])
    config = migrate_training_input(config, warning=False)
    return normalize(config)["model"]


def se_a_water_model() -> dict:
    """Return the two-species SE-A definition used for water training."""
    return {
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
    }


def _make_config(
    train_system: str = WATER_TRAIN,
    validation_system: str = WATER_VALIDATION,
    *,
    numb_steps: int = 5,
    model: dict | None = None,
) -> dict:
    """Train the supplied model or DPA4C Nano with one frame per batch."""
    return {
        "model": water_model() if model is None else deepcopy(model),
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
    natoms = natoms_o + natoms_h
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
    arrays = {
        "coord": coord,
        "force": force,
        "energy": energy,
        "box": box,
        "virial": virial,
    }
    types = np.repeat([0, 1], [natoms_o, natoms_h])
    write_system(Path(path), types, [arrays], type_map=["O", "H"])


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


def spin_loss() -> dict:
    """Supervise energy and both mechanical and magnetic forces."""
    return {
        "type": "ener_spin",
        "start_pref_e": 0.02,
        "limit_pref_e": 1,
        "start_pref_fr": 1000,
        "limit_pref_fr": 1,
        "start_pref_fm": 1000,
        "limit_pref_fm": 1,
    }


def native_spin_training_config(numb_steps: int = 2) -> dict:
    """Train a NiO model with both mechanical and magnetic force labels."""
    model = native_spin_model(["Ni", "O"], rcut=4.0, sel=40)
    config = _make_config(NIO_SINGLE, NIO_SINGLE, numb_steps=numb_steps, model=model)
    config["loss"] = spin_loss()
    config["training"]["disp_freq"] = 1
    return config
