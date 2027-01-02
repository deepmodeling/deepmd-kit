# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model construction from training inputs and registered components."""

import copy
import subprocess
import sys
import textwrap
from unittest.mock import (
    patch,
)

import pytest
import torch

from deepmd.dpmodel import (
    build,
    lookup,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
    EnergyModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def test_cold_model_selection() -> None:
    """Resolve a model before any concrete model has been imported."""
    script = textwrap.dedent("""\
        from deepmd.dpmodel.composition.evaluation.model import BaseModel
        from deepmd.train.prepare.neighbors import UpdateSel

        model = {"type": "SeZM", "descriptor": {"sel": "auto"}}
        resolved = BaseModel.resolve_selection(model, UpdateSel())
        assert resolved["descriptor"] == {"type": "dpa4", "sel": "auto"}
        assert BaseModel.get_class_by_type("linear") is BaseModel.get_class_by_type("linear_ener")
        """)
    subprocess.run([sys.executable, "-c", script], check=True)


def test_registry_fallback() -> None:
    """A registered model owns the interpretation of its configuration."""
    with patch.dict(BaseModel._plugins):

        @BaseModel.register("custom")
        class CustomModel(EnergyModel):
            @classmethod
            def from_config(cls, data: dict) -> "CustomModel":
                return cls(atomic_model_=build(data["base"]).atomic_model)

        from tests.cases.model_inputs.se_a import (
            se_a_water_model,
        )

        data = {"type": "custom", "base": se_a_water_model()}
        model = build(data)
        assert isinstance(model, CustomModel)
        assert model.definition == data
        assert any(p.requires_grad for p in model.parameters())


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
    model = build(tensor_config)
    assert tensor_config == expected
    descriptor = model.get_descriptor()
    fitting = model.get_fitting_net()
    assert type(descriptor) is lookup("descriptor", "hybrid").constructor
    assert type(fitting) is lookup("fitting", kind).constructor
    assert descriptor.get_ntypes() == fitting.ntypes == 2
    assert descriptor.get_type_map() == fitting.get_type_map() == ["O", "H"]
    assert fitting.dim_descrpt == descriptor.get_dim_out()
    assert fitting.embedding_width == 8
    assert model.atomic_model.atom_exclude_types == [1]
    assert model.atomic_model.pair_exclude_types == [[0, 1]]
    coord = model.get_out_bias().new_tensor(
        [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.2, 0.3, 0.0]]]
    )
    types = torch.tensor([[0, 0, 1]], device=coord.device)
    output = forward_graph(model, coord, types)
    torch.testing.assert_close(output["mask"], (types == 0).to(output["mask"]))
    assert output[kind][0, :2].count_nonzero()
    assert not output[kind][0, 2].count_nonzero()
    torch.testing.assert_close(output[f"global_{kind}"], output[kind].sum(dim=1))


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
        build({**tensor_config, **options})


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_uncalibrated_outputs_reject_assigned_bias(
    tensor_config: dict, kind: str
) -> None:
    fitting = tensor_config["fitting_net"]
    fitting["type"] = kind
    if kind == "polar":
        fitting["shift_diag"] = False
        preset = {"polarizability": {"O": torch.eye(3).tolist()}}
    else:
        preset = {"dipole": {"O": [1.0, 2.0, 3.0]}}
    with pytest.raises(ValueError, match="do not apply an output bias"):
        build({**tensor_config, "preset_out_bias": preset})
    model = build(tensor_config)
    before = model.get_out_bias().clone()
    with pytest.raises(ValueError, match="do not apply an output bias"):
        model.change_out_bias([], preset_out_bias=preset)
    torch.testing.assert_close(model.get_out_bias(), before, rtol=0, atol=0)
    record = model.serialize()
    del record["@variables"]
    restored = BaseModel.deserialize(record)
    torch.testing.assert_close(restored.get_out_bias(), before, rtol=0, atol=0)
