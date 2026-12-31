# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 spin construction contracts for the exportable backend."""

import copy

import numpy as np
import pytest
import torch

from deepmd.config.factory import get_model as get_reference_model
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
from deepmd.execution.runtime import (
    env,
)

from ....cases.models.dpa4 import (
    four_atom_spin_inputs,
    jitter_zero_arrays,
    native_spin_config,
    nio_model_config,
    single_block_config,
)
from ....cases.models.dpa4c import _config as dpa4c_config


@pytest.mark.parametrize(
    ("descriptor_type", "model_type", "scheme"),
    [
        ("dpa4", None, None),
        ("SeZM", "standard", "invalid"),
        (None, "dpa4", None),
        (None, "SeZM", "invalid"),
    ],
)
def test_spin_requires_native_scheme(
    descriptor_type: str | None, model_type: str | None, scheme: str | None
) -> None:
    if descriptor_type is None:
        config = single_block_config(type=model_type)
        config["spin"] = {"use_spin": [True, False]}
    else:
        config = nio_model_config()
        config["descriptor"]["type"] = descriptor_type
        if model_type is not None:
            config["type"] = model_type
        config["spin"] = {"use_spin": [True, False], "virtual_scale": 0.3}
    if scheme is not None:
        config["spin"]["scheme"] = scheme
    message = "Unknown spin scheme" if scheme else "require.*native"
    with pytest.raises(ValueError, match=message):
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
    child = {**nio_model_config(), "type_map": child_types}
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
    config = nio_model_config()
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


@pytest.mark.parametrize(
    ("backend", "descriptor", "scheme", "expected"),
    [
        ("dpmodel", "dpa4", "native:orbit", "orbit"),
        ("dpmodel", "dpa4c", "native:exchange", "exchange"),
        ("torch", "dpa4", "native:nonsoc", "exchange"),
        ("torch", "dpa4c", "native:soc", "orbit"),
    ],
)
def test_native_scheme_builds_and_serializes_mode(
    backend: str, descriptor: str, scheme: str, expected: str
) -> None:
    """Spin mode and magnetic species survive a reordered subset and reload."""
    factory = get_model if backend == "torch" else get_reference_model
    config = {
        "type": "standard",
        "type_map": ["Fe", "C", "O"],
        "descriptor": {
            "type": descriptor,
            "rcut": 3.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 2,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {
            "type": "dpa4_ener" if descriptor == "dpa4" else "ener",
            "neuron": [4],
        },
        "spin": {"scheme": scheme, "use_spin": [True, False, False]},
    }
    if descriptor == "dpa4":
        config["descriptor"].update(sel=8, n_blocks=1, mmax=1, random_gamma=False)
    config["fitting_net"]["seed"] = 3
    model = factory(config)
    record = jitter_zero_arrays(model.serialize(), np.random.default_rng(11))
    model = type(model).deserialize(record)
    coord, atype, spin, _ = four_atom_spin_inputs()
    if backend == "torch":
        model.to(env.DEVICE).eval()
        coord, atype, spin = (
            torch.as_tensor(value, device=env.DEVICE) for value in (coord, atype, spin)
        )
    before = model(coord, atype, spin)
    unpolarized = model(coord, atype, 0 * spin)
    assert abs((before["energy"] - unpolarized["energy"]).item()) > 1e-10
    if backend == "dpmodel":
        forces = model(coord, atype, spin, request=frozenset({"force", "force_mag"}))
        assert forces["force"] is forces["force_mag"] is None
        assert "mask_mag" not in forces
    assert model.atomic_model.descriptor.spin_mode == expected
    model.change_type_map(["C", "Fe"])
    restored = type(model).deserialize(model.serialize())
    if backend == "torch":
        restored.to(env.DEVICE).eval()
    assert restored.atomic_model.descriptor.spin_mode == expected
    with pytest.raises(ValueError, match="Cs"):
        model.change_type_map(["Fe", "C", "Cs"])
    for current in (model, restored):
        assert current.get_type_map() == ["C", "Fe"]
        assert current.ntypes_real == 2
        output = current(coord, 1 - atype, spin)
        assert output["mask_mag"].tolist() == (atype == 0)[..., None].tolist()
        torch.testing.assert_close(output["energy"], before["energy"])
        if backend == "torch":
            torch.testing.assert_close(output["force_mag"], before["force_mag"])
