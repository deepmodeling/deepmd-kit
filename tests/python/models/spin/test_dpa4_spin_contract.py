# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 spin construction contracts for the exportable backend."""

import copy

import numpy as np
import pytest
import torch

from deepmd.dpmodel.spin import (
    Spin,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    LinearEnergyModel,
    NativeSpinEnergyModel,
    SpinModel,
)

from ....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
    native_spin_config,
)
from ....cases.models.dpa4c import _config as dpa4c_config


def _config() -> dict:
    config = native_spin_config()
    del config["spin"]
    return config


@pytest.mark.parametrize(
    ("descriptor_type", "model_type", "scheme"),
    [
        ("dpa4", None, None),
        ("SeZM", "standard", "invalid"),
    ],
)
def test_standard_spin_requires_compatible_backbone(
    descriptor_type: str, model_type: str | None, scheme: str | None
) -> None:
    config = _config()
    config["descriptor"]["type"] = descriptor_type
    if model_type is not None:
        config["type"] = model_type
    config["spin"] = {"use_spin": [True, False], "virtual_scale": 0.3}
    if scheme is not None:
        config["spin"]["scheme"] = scheme
    with pytest.raises(ValueError, match=r"require.*native"):
        get_model(config)


def test_standard_native_spin_construction() -> None:
    config = native_spin_config()
    config["spin"]["use_spin"] = ["Ni"]
    original = copy.deepcopy(config)
    model = get_model(config)
    assert isinstance(model, NativeSpinEnergyModel)
    assert model.get_type_map() == ["Ni", "O"]
    assert model.get_sel() == [config["descriptor"]["sel"]]
    assert model.get_nnei() == config["descriptor"]["sel"]
    assert model.spin.use_spin.tolist() == [True, False]
    assert list(model.atomic_model.descriptor.use_spin) == [True, False]
    assert config == original


@pytest.mark.parametrize("child_types", [["O", "Ni"], ["O", "Ni", "C"]])
def test_native_spin_child_uses_element_identity(child_types: list[str]) -> None:
    """The public activity mask and energy gradients select the same species."""
    child = {**_config(), "type_map": child_types}
    child["fitting_net"]["vacuum_ref"] = True
    config = {
        "type": "linear_ener",
        "type_map": ["Ni", "O"],
        "models": [child],
        "weights": "sum",
        "spin": {"use_spin": ["Ni"], "scheme": "native"},
        "preset_out_bias": {
            "energy": [
                {"value": -1.25, "spin": 3.0, "charge": 0, "multiplicity": 3},
                {"value": -2.3, "spin": 0.0, "charge": 0, "multiplicity": 1},
            ]
        },
    }
    record = jitter_zero_arrays(get_model(config).serialize(), np.random.default_rng(5))
    model = NativeSpinEnergyModel.deserialize(record).cpu().eval()
    # A DPA4 term without its own preset retains the unfixed reference.
    assert not model.get_fitting_net().vacuum_ref
    coord, types, spin, _ = map(torch.from_numpy, four_atom_spin_inputs())
    prediction = model(coord, types, spin)
    active = types == 0
    torch.testing.assert_close(prediction["mask_mag"].squeeze(-1), active)
    assert prediction["force_mag"][active].norm() > 1e-6
    assert torch.count_nonzero(prediction["force_mag"][~active]) == 0
    spin[~active] *= 2
    torch.testing.assert_close(
        model(coord, types, spin)["energy"], prediction["energy"]
    )

    # A standard fitting inherits the external table, including its conditions.
    standard = {**dpa4c_config(), "type_map": child_types}
    standard["fitting_net"]["vacuum_ref"] = True
    inherited = get_model({**config, "models": [standard]}).atomic_model.models[0]
    reference = inherited.preset_out_bias
    padding = [None] * (len(child_types) - 2)
    assert reference["energy"] == [[-2.3], [-1.25], *padding]
    assert reference["@spin"] == [0.0, 3.0, *padding]
    assert reference["@charge_spin"] == [[0, 1], [0, 3], *padding]
    assert inherited.vacuum_spin[child_types.index("Ni"), 2] == 3.0


@pytest.mark.parametrize("layout", ["single", "nested", "hybrid"])
def test_virtual_spin_rejects_native_backbones(layout: str) -> None:
    config = _config()
    if layout == "hybrid":
        config["descriptor"] = {"type": "hybrid", "list": [config["descriptor"]]}
    backbone = get_model(config)
    if layout == "nested":
        for _ in range(2):
            backbone = LinearEnergyModel(
                models=[backbone.atomic_model], type_map=backbone.get_type_map()
            )
    spin = Spin(use_spin=[True, False], virtual_scale=0.3)
    with pytest.raises(ValueError, match="require a native spin model"):
        SpinModel(backbone_model=backbone, spin=spin)
    with pytest.raises(ValueError, match="require a native spin model"):
        SpinModel.deserialize(
            {
                "type": "spin_ener",
                "backbone_model": backbone.serialize(),
                "spin": spin.serialize(),
            }
        )
