# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy readout with task, element and router contributions."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting.ener_fitting import (
    EnergyFittingNet,
)
from deepmd.dpmodel.nn.expert_route import (
    ALL_ELEMENTS,
    ExpertScenario,
)

from ...support.expert_weights import (
    set_component_state,
)

TYPE_MAP = ["H", "C", "O"]


@pytest.mark.parametrize("resnet_dt", [False, True])
def test_energy_fitting_network_has_moe(resnet_dt: bool) -> None:
    options = {
        "ntypes": len(TYPE_MAP),
        "dim_descrpt": 8,
        "neuron": [16, 16],
        "resnet_dt": resnet_dt,
        "mixed_types": True,
        "precision": "float64",
        "type_map": TYPE_MAP,
        "seed": 1,
    }
    rng = np.random.default_rng(2)
    descriptor = rng.normal(size=(2, 7, 8))
    atype = rng.integers(0, len(TYPE_MAP), size=(2, 7))

    def output(fitting: EnergyFittingNet, types: np.ndarray = atype) -> np.ndarray:
        return fitting.call(descriptor, types)["energy"]

    plain = EnergyFittingNet(**options)
    fitting = EnergyFittingNet(**options, moe={"n_experts": 2})
    empty = fitting.call_graph(
        descriptor[0, :0], atype[0, :0], return_middle_output=True
    )
    assert empty["energy"].shape == (0, 1)
    assert empty["middle_output"].shape == (0, options["neuron"][-1])
    # The batched products of the chunks round as the plain product does not.
    np.testing.assert_allclose(output(fitting), output(plain), atol=1e-13)
    set_component_state(fitting, lambda value: rng.normal(0.0, 0.05, value.shape))
    reference = output(fitting)
    assert np.abs(reference - output(plain)).max() > 1e-6
    np.testing.assert_array_equal(
        output(EnergyFittingNet.deserialize(fitting.serialize())), reference
    )

    # Every element kept: the same output without router and task increments.
    merged = fitting.merge_experts(ExpertScenario(elements=ALL_ELEMENTS))
    assert merged.has_experts() and not merged.has_expert_router()
    np.testing.assert_allclose(output(merged), reference, atol=1e-12)
    # One element kept: its atoms keep their output and the others change.
    hydrogen = fitting.merge_experts(ExpertScenario(elements=("H",)))
    only_hydrogen = np.zeros_like(atype)
    np.testing.assert_allclose(
        output(hydrogen, only_hydrogen), output(fitting, only_hydrogen), atol=1e-12
    )
    assert np.abs(output(hydrogen) - reference).max() > 1e-6
    # No element kept: the record of the fitting built without MoE,
    # which computes what the kept-hydrogen fitting computes for other atoms.
    dropped = fitting.merge_experts(ExpertScenario())
    assert not dropped.has_experts()
    record, expected = dropped.serialize(), plain.serialize()
    assert record["nets"]["network_type"] == expected["nets"]["network_type"]
    assert set(record["@variables"]) == set(expected["@variables"])
    np.testing.assert_allclose(
        output(dropped, np.full_like(atype, 1)),
        output(hydrogen, np.full_like(atype, 1)),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("options", "moe", "message"),
    [
        ({"mixed_types": False}, {}, "mixed_types"),
        ({"dim_case_embd": 2}, {}, "dim_case_embd"),
        ({}, {"element": False}, "requires element weights"),
    ],
)
def test_invalid_fitting_options(options: dict, moe: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EnergyFittingNet(
            ntypes=len(TYPE_MAP),
            dim_descrpt=8,
            type_map=TYPE_MAP,
            moe=moe,
            **{"mixed_types": True, **options},
        )
