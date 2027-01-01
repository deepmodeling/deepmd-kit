# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model construction from training inputs and registered components."""

import copy
from unittest.mock import (
    patch,
)

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from ...cases.seed import (
    GLOBAL_SEED,
)


def test_registry_fallback() -> None:
    """A registered model owns the interpretation of its configuration."""
    with patch.dict(BaseModel._plugins):

        @BaseModel.register("custom")
        class CustomModel:
            @classmethod
            def get_model(cls, data: dict) -> tuple[str, dict]:
                return "registered", data

        data = {"type": "custom", "option": 3}
        assert get_model(data) == ("registered", data)


@pytest.fixture
def tensor_config() -> dict:
    # Only the angular descriptor contributes rows to the rotation matrix.
    common = {
        "rcut": 1.0,
        "rcut_smth": 0.5,
        "sel": [4, 8],
        "neuron": [4, 8],
        "seed": GLOBAL_SEED,
    }
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "hybrid",
            "list": [
                {**common, "type": "se_a", "axis_neuron": 2},
                {**common, "type": "se_r"},
            ],
        },
        "fitting_net": {"type": "dipole", "neuron": [4], "seed": GLOBAL_SEED},
        "atom_exclude_types": [1],
        "pair_exclude_types": [[0, 1]],
    }


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_tensor_construction(tensor_config: dict, kind: str) -> None:
    """Tensor heads consume the descriptor's rotation rows and retain exclusions."""
    tensor_config["fitting_net"]["type"] = kind
    expected = copy.deepcopy(tensor_config)
    model = get_model(tensor_config)
    assert tensor_config == expected
    descriptor = model.get_descriptor()
    fitting = model.get_fitting_net()
    assert descriptor.get_ntypes() == fitting.ntypes == 2
    assert descriptor.get_type_map() == fitting.get_type_map() == ["O", "H"]
    assert fitting.dim_descrpt == descriptor.get_dim_out()
    assert fitting.embedding_width == 8
    assert model.atomic_model.atom_exclude_types == [1]
    assert model.atomic_model.pair_exclude_types == [[0, 1]]
    coord = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.2, 0.3, 0.0]]])
    output = model(coord, np.array([[0, 0, 1]]))
    np.testing.assert_array_equal(output["mask"], [[1, 1, 0]])
    assert np.any(output[kind][0, :2] != 0)
    np.testing.assert_array_equal(output[kind][0, 2], 0)
    np.testing.assert_allclose(output[f"global_{kind}"], output[kind].sum(axis=1))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"type_embedding": {}}, "type_embedding is not at the model"),
        (
            {"use_srtab": "table"},
            "use_srtab requires fitting_net.type='ener', got 'dipole'",
        ),
    ],
)
def test_invalid_dipole_options(
    tensor_config: dict, options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_model({**tensor_config, **options})


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_uncalibrated_outputs_reject_assigned_bias(
    tensor_config: dict, kind: str
) -> None:
    fitting = tensor_config["fitting_net"]
    fitting["type"] = kind
    if kind == "polar":
        fitting["shift_diag"] = False
        preset = {"polarizability": {"O": np.eye(3).tolist()}}
    else:
        preset = {"dipole": {"O": [1.0, 2.0, 3.0]}}
    with pytest.raises(ValueError, match="do not apply an output bias"):
        get_model({**tensor_config, "preset_out_bias": preset})
    model = get_model(tensor_config)
    before = model.get_out_bias().copy()
    with pytest.raises(ValueError, match="do not apply an output bias"):
        model.change_out_bias([], preset_out_bias=preset)
    np.testing.assert_array_equal(model.get_out_bias(), before)
    record = model.serialize()
    del record["@variables"]
    restored = BaseModel.deserialize(record)
    np.testing.assert_array_equal(restored.get_out_bias(), before)
