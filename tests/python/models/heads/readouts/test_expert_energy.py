# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy readout with task, element and router contributions."""

import pytest
import torch

from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.nn.experts.routing import (
    ALL_ELEMENTS,
    ExpertScenario,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.python.models.assembly.experts.expert_weights import (
    set_component_state,
)

TYPE_MAP = ["H", "C", "O"]


@pytest.mark.parametrize("resnet_dt", [False, True])
def test_merge_experts_preserves_selected_elements(resnet_dt: bool) -> None:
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
    rng = torch.Generator(device=default_device()).manual_seed(2)
    descriptor = torch.randn(
        2, 7, 8, generator=rng, device=default_device(), dtype=torch.float64
    )
    atype = torch.tensor(
        [[0, 1, 2, 0, 2, 1, 1], [1, 2, 0, 1, 2, 0, 2]], device=default_device()
    )

    def output(fitting: EnergyFittingNet) -> torch.Tensor:
        return fitting(descriptor, atype)["energy"]

    plain = EnergyFittingNet(**options).to(default_device())
    fitting = EnergyFittingNet(**options, moe={"n_experts": 2}).to(default_device())
    features = {}
    empty = fitting.call_graph(
        descriptor[0, :0], atype[0, :0], feature_outputs=features
    )
    assert empty["energy"].shape == (0, 1)
    assert features["atomic_feature"].shape == (0, options["neuron"][-1])
    # The batched products of the chunks round as the plain product does not.
    torch.testing.assert_close(output(fitting), output(plain), atol=1e-13, rtol=1e-12)
    set_component_state(
        fitting, lambda value: torch.empty_like(value).normal_(0.0, 0.05, generator=rng)
    )
    reference = output(fitting)
    assert torch.abs(reference - output(plain)).max() > 1e-6
    torch.testing.assert_close(
        output(EnergyFittingNet.deserialize(fitting.serialize()).to(default_device())),
        reference,
        rtol=0,
        atol=0,
    )

    # Every element kept: the same output without router and task increments.
    merged = fitting.merge_experts(ExpertScenario(elements=ALL_ELEMENTS)).to(
        default_device()
    )
    assert merged.has_experts() and not merged.has_expert_router()
    torch.testing.assert_close(output(merged), reference, rtol=1e-12, atol=1e-12)
    # In a mixed batch only hydrogen retains its expert contribution.
    hydrogen = fitting.merge_experts(ExpertScenario(elements=("H",))).to(
        default_device()
    )
    dropped = fitting.merge_experts(ExpertScenario()).to(default_device())
    assert not dropped.has_experts()
    record, expected = dropped.serialize(), plain.serialize()
    assert record["nets"]["network_type"] == expected["nets"]["network_type"]
    assert set(record["@variables"]) == set(expected["@variables"])
    selected = torch.where(atype[..., None] == 0, reference, output(dropped))
    torch.testing.assert_close(output(hydrogen), selected, rtol=1e-12, atol=1e-12)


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
