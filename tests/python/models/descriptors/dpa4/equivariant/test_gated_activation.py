# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)


@pytest.mark.parametrize("layout", ["nfdc", "ndfc", "fndc"])
@pytest.mark.parametrize("explicit_gate", [False, True])
def test_vector_gate_third_derivative(layout: str, explicit_gate: bool) -> None:
    """Check third derivatives of the gated nonscalar coefficients in each layout."""
    layer = GatedActivation(
        lmax=2,
        mmax=1,
        channels=2,
        n_focus=2,
        precision="float64",
        layout=layout,
        mlp_bias=True,
        seed=20261029,
    ).cpu()
    shape = {"nfdc": (3, 2, 7, 2), "ndfc": (3, 7, 2, 2), "fndc": (2, 3, 7, 2)}[layout]
    rng = np.random.default_rng(20261029)
    x, dx, gate, dg = (torch.from_numpy(rng.normal(size=shape)) for _ in range(4))

    def objective(t: torch.Tensor) -> torch.Tensor:
        y = layer(x + t * dx, gate + t * dg if explicit_gate else None)
        return y.movedim(layout.index("d"), 0)[1:].square().sum()

    curvature = torch.func.grad(torch.func.grad(objective))
    origin = x.new_zeros(())
    third = torch.func.grad(curvature)(origin)
    step = 2e-5
    expected = (curvature(origin + step) - curvature(origin - step)) / (2 * step)
    assert third.isfinite() and third.abs() > 1e-8
    torch.testing.assert_close(third, expected, rtol=3e-5, atol=1e-7)
