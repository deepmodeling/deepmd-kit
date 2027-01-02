# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training inputs with explicit systems, tasks and supervision."""

from copy import (
    deepcopy,
)

from deepmd.dpmodel.definition.presets import (
    resolve_model_input,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.compositions.native_spin import (
    native_spin_model,
)
from tests.cases.data.paths import (
    NIO_SINGLE,
    WATER_TRAIN,
    WATER_VALIDATION,
)
from tests.cases.model_inputs.dpa4c import (
    water_model,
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
    return normalize(config)["model"]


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


_DESCRIPTOR_DPA1_NO_ATTN = {
    "type": "dpa1",
    "sel": 12,
    "rcut_smth": 0.50,
    "rcut": 3.00,
    "neuron": [8, 16],
    "axis_neuron": 4,
    "attn_layer": 0,
    "precision": "float64",
    "seed": 1,
}

_MODEL_DPA4 = {
    "type": "dpa4",
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4",
        "sel": 20,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [0],
        "seed": 1,
    },
    "data_stat_nbatch": 1,
}

_BRIDGED_MODEL = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "dpa4c",
        "rcut": 4.0,
        "channels": 8,
        "lmax": 2,
        "n_radial": 8,
        "seed": 1,
    },
    "fitting_net": {"neuron": [16, 16], "seed": 1},
    "bridging_method": "zbl",
    "data_stat_nbatch": 1,
}


def single_species_input(data: dict | list[dict]) -> dict:
    return {
        "model": {
            "type_map": ["H"],
            "descriptor": {"type": "se_e2_a", "sel": [1]},
            "fitting_net": {},
        },
        "training": {"numb_steps": 1, "training_data": data},
    }


def _decay_config(model: dict, *, force: bool = False) -> dict:
    config = _make_config("data", "data", numb_steps=1, model=model)
    config["training"].pop("validation_data")
    config["training"].update(disp_training=False, enable_compile=False)
    config["optimizer"] = {"type": "AdamW", "weight_decay": 0.5}
    config["loss"].update(
        start_pref_e=int(not force),
        limit_pref_e=int(not force),
        start_pref_f=int(force),
        limit_pref_f=int(force),
    )
    return config
