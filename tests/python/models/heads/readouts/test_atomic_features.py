# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reading hidden activations preserves the prediction and the output contract."""

import pytest
import torch

from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("cls", "key", "shape", "mixed"),
    [
        (InvarFitting, "energy", (1,), True),
        (InvarFitting, "energy", (1,), False),
        (DipoleFitting, "dipole", (3,), True),
        (PolarFitting, "polarizability", (3, 3), True),
    ],
)
def test_atomic_features(
    cls: type, key: str, shape: tuple[int, ...], mixed: bool
) -> None:
    """Each atom reads the last hidden layer of its own network."""
    rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=rng, device=default_device(), dtype=torch.float64
        )

    descriptor = sample(2, 3, 5)
    atype = torch.tensor([[0, 0, 1], [1, 0, 0]], device=default_device())
    options = {"ntypes": 2, "dim_descrpt": 5, "neuron": [7, 6], "seed": GLOBAL_SEED}
    if cls is InvarFitting:
        fitting = cls(
            "energy",
            dim_out=1,
            mixed_types=mixed,
            numb_fparam=2,
            numb_aparam=3,
            **options,
        )
        fparam = sample(2, 2)
        aparam = sample(2, 3, 3)
        inputs = {"fparam": fparam, "aparam": aparam}
        columns = torch.cat(
            [descriptor, fparam[:, None].expand(-1, 3, -1), aparam], dim=-1
        )
    else:
        fitting = cls(mixed_types=mixed, embedding_width=4, **options)
        inputs = {"gr": sample(2, 3, 4, 3)}
        columns = descriptor

    fitting.to(default_device())
    plain = fitting(descriptor, atype, **inputs)
    features = {}
    result = fitting(descriptor, atype, feature_outputs=features, **inputs)
    assert result.keys() == plain.keys() == {key}
    assert result[key].shape == (*atype.shape, *shape)
    torch.testing.assert_close(result[key], plain[key], rtol=0, atol=0)
    hidden = features["atomic_feature"]
    assert hidden.shape == (*atype.shape, 6)
    for species in (0, 1):
        net = fitting.nets[0 if mixed else species]
        mask = atype == species
        torch.testing.assert_close(
            hidden[mask], net.call_until_last(columns)[mask], rtol=1e-7, atol=0
        )

    assert fitting(descriptor, atype, **inputs).keys() == {key}
    assert "atomic_feature" not in fitting.output_def().keys()


@pytest.mark.parametrize("name", ["middle_output", "atomic_feature"])
def test_linear_features_and_property_name(name: str) -> None:
    """A fitted property and the projection input retain independent names."""
    descriptor = torch.arange(8, device=default_device(), dtype=torch.float64).reshape(
        1, 2, 4
    )
    types = torch.tensor([[0, 1]], device=default_device())
    fitting = PropertyFittingNet(2, 4, neuron=[], seed=GLOBAL_SEED).to(default_device())
    named = PropertyFittingNet.deserialize(
        {**fitting.serialize(), "var_name": name}
    ).to(default_device())
    features = {}
    result = named(descriptor, types, feature_outputs=features)
    torch.testing.assert_close(features["atomic_feature"], descriptor, rtol=0, atol=0)
    torch.testing.assert_close(
        result[name], fitting(descriptor, types)["property"], rtol=0, atol=0
    )
