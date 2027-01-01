# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    BaseModel,
)
from deepmd.dpmodel.descriptor.embedding.radial import (
    RadialBasis,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.periodic import (
    periodic_geometry,
)
from tests.cases.model_inputs.dpa4 import (
    single_block_config,
)
from tests.cases.training.config import (
    normalize_model,
)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bessel_curvature_at_contact(precision: str) -> None:
    """The Bessel limit sin(kr)/r has first derivative zero and curvature -k³/3."""
    import torch

    basis = RadialBasis(6.0, n_radial=1, exponent=0, precision=precision).cpu()
    radius = torch.tensor(
        [[0.0], [1.0e-7]], dtype=getattr(torch, precision), requires_grad=True
    )
    value = basis(radius)
    (slope,) = torch.autograd.grad(value.sum(), radius, create_graph=True)
    (curvature,) = torch.autograd.grad(slope.sum(), radius)
    limit = -((np.pi / 6.0) ** 3) / 3
    torch.testing.assert_close(slope, limit * radius, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        curvature, torch.full_like(radius, limit), rtol=1e-6, atol=0
    )


def _explicit_config() -> dict:
    config = single_block_config()
    config["descriptor"]["type"] = "dpa4"
    config["fitting_net"].update(type="dpa4_ener", neuron=[8])
    return config


@pytest.mark.parametrize("basis_type", ["bessel", "gaussian"])
def test_single_envelope_normalization_and_roundtrip(basis_type: str) -> None:
    """Preserve the integer envelope configuration and its energy/force function."""
    config = _explicit_config()
    config["descriptor"].update(env_exp=5, basis_type=basis_type)
    model_params = normalize_model(config)
    assert model_params["descriptor"]["env_exp"] == 5
    model = build(model_params).to(default_device()).eval()
    generator = torch.Generator(device=default_device()).manual_seed(29)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(
                0.01
                * torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
            )
    restored = BaseModel.deserialize(model.serialize()).to(default_device()).eval()
    for candidate in (model, restored):
        descriptor = candidate.atomic_model.descriptor
        assert descriptor.env_exp == 5
        assert descriptor.radial_basis.exponent == 0
        assert descriptor.radial_basis.envelope is None
    coord, atype, cell = periodic_geometry([0, 0, 0, 1, 1], default_device())
    coord.requires_grad_(True)
    expected = forward_graph(model, coord, atype, cell.reshape(1, 9))
    actual = forward_graph(restored, coord, atype, cell.reshape(1, 9))
    assert expected["force"].abs().max().item() > 1e-10
    for key in ("energy", "force", "virial"):
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-12, atol=1e-12)
