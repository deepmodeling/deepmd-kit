# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate task, element and router settings for mixture-of-experts models."""

import copy

import pytest
from dargs.dargs import (
    ArgumentKeyError,
    ArgumentTypeError,
)

from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
)
from deepmd.dpmodel.nn.experts.configuration import (
    normalize_moe,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.training.config import (
    minimal_input,
)

pytestmark = pytest.mark.cpu_ci

TYPE_MAP = ["H", "C", "O"]


@pytest.mark.parametrize(
    ("moe", "charge_spin"),
    [
        ({"rank": 4}, True),
        ({"n_experts": -1}, True),
        ({"n_experts": -0.5}, True),
        ({"router": {"layers": 1.5}}, True),
        ({"element": [1]}, True),
        ({"mat_prob": 1.0}, True),
        ({"mat_prob": -0.1}, True),
        ({"element": ["H", "H"]}, True),
        ({"router": {"dim": 0}}, True),
        ({"router": {"layers": 0}}, True),
        ({"router": {"dropout": 0.25}}, True),
        ({"element": "false"}, True),
        # A router without the charge/spin of the frames reads the element.
        ({"n_experts": 2, "element": False}, False),
    ],
)
def test_invalid_moe_configuration_raises(moe: dict, charge_spin: bool) -> None:
    with pytest.raises(ValueError):
        normalize_moe(moe, charge_spin=charge_spin)


@pytest.mark.parametrize(
    ("section", "options", "error", "message"),
    [
        (
            "descriptor",
            {"moe": {"element": ["H", "Xx"]}},
            ValueError,
            "elements absent from type_map",
        ),
        (
            "descriptor",
            {"moe": {"n_experts": {"ffn": 8}}},
            ArgumentTypeError,
            "n_experts",
        ),
        (
            "descriptor",
            {"moe": {"router": {"dropout": 0.25}}},
            ArgumentKeyError,
            "dropout",
        ),
        (
            "fitting_net",
            {"moe": {"element": False}},
            ValueError,
            "requires element weights",
        ),
        (
            "fitting_net",
            {"moe": {}, "dim_case_embd": 2},
            ValueError,
            "dim_case_embd",
        ),
        # Without the charge/spin of the frames the router reads the element.
        (
            "descriptor",
            {"moe": {"element": False}, "add_chg_spin_ebd": False},
            ValueError,
            "requires element weights",
        ),
    ],
)
def test_input_with_unusable_moe_is_refused(
    section: str, options: dict, error: type[Exception], message: str
) -> None:
    model = expand_model_preset(
        {"preset": "dpa4.5-nano-v20261111", "type_map": TYPE_MAP}
    )
    model[section].update(copy.deepcopy(options))
    with pytest.raises(error, match=message):
        normalize(minimal_input(model))


def test_moe_defaults() -> None:
    assert normalize_moe(None) is None
    assert normalize_moe({}) == {
        "n_experts": 8,
        "element": True,
        "mat_prob": 0.37,
        "router": {"dim": 64, "layers": 1},
    }
    # An empty list of elements gives no element weights of its own.
    assert normalize_moe({"element": []})["element"] is False
