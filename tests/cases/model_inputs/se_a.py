# SPDX-License-Identifier: LGPL-3.0-or-later
"""SE-A inputs and an independent construction of a two-type model."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)

model_se_e2_a = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
}


def se_e2_a_child() -> dict:
    return {
        "type": "se_e2_a",
        "rcut": 6.0,
        "rcut_smth": 0.5,
        "sel": [20, 20],
        "neuron": [2, 4],
        "axis_neuron": 2,
        "type_one_side": True,
        "precision": "float64",
        "seed": 1,
    }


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


def model_params(rcut: float = 4.0, seed: int = GLOBAL_SEED) -> dict:
    """Return a small SE-A network definition with a distinct seed per task."""
    return {
        "type_map": ["foo", "bar"],
        "descriptor": {
            "type": "se_e2_a",
            "rcut": rcut,
            "rcut_smth": 0.5,
            "sel": [8, 6],
            "neuron": [4, 8],
            "axis_neuron": 4,
            "type_one_side": True,
            "seed": seed,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8, 8],
            "resnet_dt": True,
            "seed": seed,
        },
    }


def _build_model_and_params(
    rcut: float = 4.0, seed: int = GLOBAL_SEED
) -> tuple[EnergyModel, dict]:
    """Build an eager reference independently of the checkpoint loader's factory."""
    params = model_params(rcut, seed)
    descriptor = params["descriptor"].copy()
    fitting = params["fitting_net"].copy()
    del descriptor["type"], fitting["type"]
    ds = DescrptSeA(**descriptor)
    ft = EnergyFittingNet(
        len(params["type_map"]),
        ds.get_dim_out(),
        mixed_types=ds.mixed_types(),
        **fitting,
    )
    model = EnergyModel(ds, ft, type_map=params["type_map"])
    return model.to(torch.float64).to(default_device()).eval(), params
