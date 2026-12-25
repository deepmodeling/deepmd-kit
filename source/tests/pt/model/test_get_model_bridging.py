# SPDX-License-Identifier: LGPL-3.0-or-later
"""Guard tests for bridging options on non-SeZM ``pt`` builders."""

import copy

import pytest

from deepmd.pt.model.model import (
    SeZMModel,
    get_model,
    get_standard_model,
)


def _se_e2_a_descriptor() -> dict:
    return {
        "type": "se_e2_a",
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "sel": [20, 20],
        "neuron": [4, 8],
        "seed": 1,
    }


def test_standard_builder_rejects_the_flag() -> None:
    """The pt standard builder fails fast rather than silently dropping bridging."""
    cfg = {
        "type": "standard",
        "type_map": ["Ni", "O"],
        "descriptor": _se_e2_a_descriptor(),
        "fitting_net": {"neuron": [4, 4], "seed": 1},
        "bridging_method": "ZBL",
    }
    with pytest.raises(ValueError, match="bridging_method"):
        get_standard_model(cfg)


def test_canonical_rejects_non_dpa4_learned_sibling() -> None:
    """Bridging composition in pt rejects non-DPA4/SeZM learned siblings."""
    cfg = {
        "type": "linear_ener",
        "weights": "sum",
        "type_map": ["Ni", "O"],
        "models": [
            {
                "type": "standard",
                "descriptor": _se_e2_a_descriptor(),
                "fitting_net": {"neuron": [4, 4], "seed": 1},
            },
            {
                "type": "inner_potential",
                "mode": "ZBL",
                "truncation": 1.05,
                "clamp": 0.7,
            },
        ],
    }
    with pytest.raises(NotImplementedError, match="DPA4/SeZM"):
        get_model(cfg)


def test_plain_linear_ener_is_unaffected() -> None:
    """A ``linear_ener`` composition without an analytical child keeps its path."""
    sub = {
        "descriptor": {
            "type": "se_atten",
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "sel": 20,
            "neuron": [4, 8],
            "attn_layer": 0,
            "seed": 1,
        },
        "fitting_net": {"neuron": [5, 5], "seed": 1},
    }
    cfg = {
        "type": "linear_ener",
        "weights": "mean",
        "type_map": ["Ni", "O"],
        "models": [copy.deepcopy(sub), copy.deepcopy(sub)],
    }
    model = get_model(cfg)
    assert not isinstance(model, SeZMModel)
