# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reading hidden activations preserves the prediction and the output contract."""

import pytest
import torch

from deepmd.execution.heads import (
    DipoleFitting,
    InvarFitting,
    PolarFitting,
    PropertyFittingNet,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)

from ....cases.seed import (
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
def test_middle_output(
    cls: type, key: str, shape: tuple[int, ...], mixed: bool
) -> None:
    """Each atom reads the last hidden layer of its own network."""
    rng = torch.Generator(device=DEVICE).manual_seed(GLOBAL_SEED)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=rng, device=DEVICE, dtype=torch.float64)

    descriptor = sample(2, 3, 5)
    atype = torch.tensor([[0, 0, 1], [1, 0, 0]], device=DEVICE)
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

    fitting.to(DEVICE)
    plain = fitting(descriptor, atype, **inputs)
    assert "middle_output" not in plain
    assert "middle_output" not in fitting.output_def().keys()
    result = fitting(descriptor, atype, return_middle_output=True, **inputs)
    assert result[key].shape == (*atype.shape, *shape)
    torch.testing.assert_close(result[key], plain[key], rtol=0, atol=0)
    hidden = result["middle_output"]
    assert hidden.shape == (*atype.shape, 6)
    for species in (0, 1):
        net = fitting.nets[0 if mixed else species]
        mask = atype == species
        torch.testing.assert_close(
            hidden[mask], net.call_until_last(columns)[mask], rtol=1e-7, atol=0
        )

    assert "middle_output" not in fitting(descriptor, atype, **inputs)
    assert "middle_output" not in fitting.output_def().keys()


def test_linear_features_and_property_name() -> None:
    """A physical property may use the feature name in a prediction alone."""
    descriptor = torch.arange(8, device=DEVICE, dtype=torch.float64).reshape(1, 2, 4)
    types = torch.tensor([[0, 1]], device=DEVICE)
    fitting = PropertyFittingNet(2, 4, neuron=[], seed=GLOBAL_SEED).to(DEVICE)
    result = fitting(descriptor, types, return_middle_output=True)
    torch.testing.assert_close(result["middle_output"], descriptor, rtol=0, atol=0)
    named = PropertyFittingNet.deserialize(
        {**fitting.serialize(), "var_name": "middle_output"}
    ).to(DEVICE)
    torch.testing.assert_close(
        named(descriptor, types)["middle_output"], result["property"], rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="middle_output"):
        named(descriptor, types, return_middle_output=True)
