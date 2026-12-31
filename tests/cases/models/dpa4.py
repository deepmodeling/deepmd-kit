# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared DPA4 fixtures for the Python tests and native inference generators."""

import copy
from typing import (
    Any,
)

import numpy as np


def expert_geometry() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return two periodic frames with different H, C and O populations."""
    coord = np.random.default_rng(0).uniform(0.0, 7.0, (2, 6, 3))
    atype = np.array([[0, 1, 2, 0, 1, 0], [1, 1, 0, 0, 2, 2]])
    box = np.tile((np.eye(3) * 7.0).reshape(1, 9), (2, 1))
    return coord, atype, box


def four_atom_spin_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return coordinates, types, spins and complete non-self neighbour rows.

    Coordinates and spins have shape (1, 4, 3), types have shape (1, 4),
    and neighbour indices have shape (1, 4, 3). Floating arrays use float64;
    integer arrays use int64. Type 0 carries active magnetic moments.
    """
    coord = np.array(
        [[[0.0, 0.0, 0.0], [1.2, 0.3, 0.2], [-0.2, 1.5, 0.4], [0.1, -0.4, 1.3]]],
        dtype=np.float64,
    )
    atype = np.array([[0, 0, 1, 0]], dtype=np.int64)
    spin = np.array(
        [[[0.5, 0.3, -0.2], [-0.4, 0.7, 0.2], [0.1, 0.2, 0.3], [0.3, -0.7, 0.9]]],
        dtype=np.float64,
    )
    nlist = np.array([[[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], dtype=np.int64)
    return coord, atype, spin, nlist


def tetrahedral_spin_configurations() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Return a tetrahedral star and two zero-total-moment configurations.

    The coordinates have shape (1, 5, 3), in angstrom. The centre has type 1
    and its four neighbours have type 0, with types of shape (1, 5). A cutoff
    of 4 angstrom includes the centre-neighbour bonds of length 3 angstrom
    and excludes the neighbour-neighbour bonds. The two spin arrays have
    shape (1, 5, 3), with a non-magnetic centre and unit neighbour moments.
    Their neighbour quadrupole sums have squared norms 4 and 16.
    """
    vertices = np.array(
        [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
        dtype=np.float64,
    )
    coord = np.concatenate([np.zeros((1, 3)), np.sqrt(3.0) * vertices])[None]
    atype = np.array([[1, 0, 0, 0, 0]], dtype=np.int64)
    spin_a = np.array(
        [[[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]],
        dtype=np.float64,
    )
    spin_b = spin_a.copy()
    spin_b[0, 3:] = [[1, 0, 0], [-1, 0, 0]]
    return coord, atype, spin_a, spin_b


def dpa4_model_config() -> dict:
    """Return the small float64 DPA4 energy model configuration shared by tests.

    Returns
    -------
    dict
        A fresh model section with the DPA4 descriptor and the ``dpa4_ener``
        fitting, small enough to keep export compiles bounded.
    """
    return {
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
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [16],
            "precision": "float64",
            "seed": 1,
        },
    }


def nio_model_config() -> dict:
    """Return the two-block DPA4 definition for NiO bridging and spin tests."""
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4",
            "rcut": 4.0,
            "sel": 8,
            "channels": 16,
            "n_radial": 8,
            "lmax": 2,
            "mmax": 1,
            "n_blocks": 2,
            "precision": "float64",
            "seed": 7,
            "random_gamma": False,
        },
        "fitting_net": {
            "type": "dpa4_ener",
            "neuron": [8, 8],
            "precision": "float64",
            "seed": 7,
        },
    }


def native_spin_config() -> dict:
    """Only nickel carries a moment, so oxygen rows exercise the type mask."""
    return {
        **nio_model_config(),
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


# DPA4 and DPA4C use flat and nested parameter records, respectively.
_RESPONSE_PARAMETERS = {
    "w",
    "matrix",
    "weight",
    "bias",
    "spin_gate",
    "adam_field_gain",
    "adamw_element_prior",
}


def jitter_zero_arrays(node: Any, rng: np.random.Generator) -> Any:
    """Activate zero-initialized DPA4 projections, normalization shifts and gates.

    A fresh residual network can predict solely from atom types. Sampling
    named parameters leaves calibration statistics and output biases intact.
    """
    if isinstance(node, list):
        return [jitter_zero_arrays(value, rng) for value in node]
    if not isinstance(node, dict):
        return node
    result = {key: jitter_zero_arrays(value, rng) for key, value in node.items()}
    variables = result.get("@variables", {})
    for name, value in variables.items():
        if (
            name.rpartition(".")[2] in _RESPONSE_PARAMETERS
            and isinstance(value, np.ndarray)
            and value.size
            and not value.any()
        ):
            variables[name] = rng.normal(0.0, 0.05, size=value.shape).astype(
                value.dtype
            )
    return result


def single_block_config(**model_overrides: Any) -> dict:
    """Build a single DPA4 block with component types inferred from the model."""
    model = {
        "type": "dpa4",
        "type_map": ["O", "H"],
        "descriptor": {
            "sel": 20,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": 1,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "precision": "float64",
            "seed": 1,
        },
    }
    model.update(model_overrides)
    return model


def expert_model_config(
    descriptor_moe: dict | None = None,
    fitting_moe: dict | None = None,
    *,
    vacuum_ref: bool = False,
) -> dict:
    """Return a fresh H/C/O model with optional expert maps and atomic references."""
    from deepmd.config.presets import (
        expand_model_preset,
    )

    model = expand_model_preset(
        {"preset": "dpa4.5-nano-v20261111", "type_map": ["H", "C", "O"]}
    )
    model["descriptor"].update(
        sel=40,
        seed=1,
        precision="float64",
        add_chg_spin_ebd=True,
        default_chg_spin=[0.0, 1.0],
    )
    model["fitting_net"].update(seed=1, precision="float64", vacuum_ref=vacuum_ref)
    if vacuum_ref:
        model["preset_out_bias"] = {"energy": {"H": -13.6, "C": -150.0, "O": -430.1}}
    if descriptor_moe is not None:
        model["descriptor"]["moe"] = copy.deepcopy(descriptor_moe)
    if fitting_moe is not None:
        model["fitting_net"]["moe"] = copy.deepcopy(fitting_moe)
    return model
