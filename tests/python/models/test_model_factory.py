# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model construction from training inputs and registered components."""

import copy
from pathlib import (
    Path,
)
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
    with patch.dict(BaseModel.get_plugins()):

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
        ({"use_srtab": "table"}, "Unknown fitting type dipole"),
        (
            {"preset_out_bias": {"dipole": {"H": [0.0, 1.0, 2.0]}}},
            "Dipole models do not apply an output bias",
        ),
    ],
)
def test_invalid_dipole_options(
    tensor_config: dict, options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_model({**tensor_config, **options})


def test_zbl_forwards_nondefault_softmin_and_descriptor_cutoff(tmp_path: Path) -> None:
    """The table follows the learned cutoff and the composition owns the bias."""
    table = tmp_path / "table.txt"
    table.write_text("0 3 2 1\n1 1 1 1\n2 0 0 0\n")
    model = get_model(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa1",
                "rcut": 2.0,
                "rcut_smth": 0.5,
                "sel": 12,
                "attn_layer": 0,
                "neuron": [4, 8],
                "axis_neuron": 2,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": {"type": "ener", "neuron": [4], "seed": GLOBAL_SEED},
            "use_srtab": str(table),
            "smin_alpha": 0.37,
            "sw_rmin": 0.2,
            "sw_rmax": 1.0,
            "preset_out_bias": {"energy": [None, 1.0]},
        }
    )
    atomic = model.atomic_model
    learned, pairtab = atomic.models
    assert atomic.smin_alpha == 0.37
    assert pairtab.get_rcut() == 2.0
    assert pairtab.get_sel() == [12]
    assert atomic.preset_out_bias == {"energy": [None, [1.0]]}
    assert learned.preset_out_bias is None
