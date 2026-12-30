# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-balanced normalization of equivariant features."""

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4_nn.norm import (
    EquivariantRMSNorm,
)


def reference_norm(norm: EquivariantRMSNorm, x: np.ndarray) -> np.ndarray:
    """Evaluate the equivariant RMSNorm from its definition, degree by degree."""
    lmax = norm.lmax
    row = x[:, 0, 0, :]
    mean = row.mean(axis=-1, keepdims=True)
    centered = row - mean
    # Every degree contributes the mean square of its coefficients and
    # channels with weight 1 / (lmax + 1).
    variance = np.mean(centered**2, axis=-1) / (lmax + 1)
    for ell in range(1, lmax + 1):
        block = x[:, ell**2 : (ell + 1) ** 2, 0, :]
        variance = variance + np.mean(block**2, axis=(1, 2)) / (lmax + 1)
    inv_rms = 1.0 / np.sqrt(variance + norm.eps)
    out = np.empty_like(x)
    out[:, 0, 0, :] = (row - mean) * inv_rms[:, None] * norm.adam_scale[
        0, 0
    ] + norm.bias[0]
    for ell in range(1, lmax + 1):
        out[:, ell**2 : (ell + 1) ** 2, 0, :] = (
            x[:, ell**2 : (ell + 1) ** 2, 0, :]
            * inv_rms[:, None, None]
            * norm.adam_scale[ell, 0]
        )
    return out


def make_norm(lmax: int, channels: int, rng: np.random.Generator) -> EquivariantRMSNorm:
    """Return a norm with non-trivial affine parameters."""
    norm = EquivariantRMSNorm(lmax, channels, eps=1e-5, precision="float64")
    norm.adam_scale = rng.uniform(0.5, 1.5, norm.adam_scale.shape)
    norm.bias = rng.normal(size=norm.bias.shape)
    return norm


@pytest.mark.parametrize("lmax", [1, 2, 3])
def test_norm_matches_definition(lmax: int) -> None:
    """The masked implementation reproduces the degree-wise statistics."""
    rng = np.random.default_rng(11)
    norm = make_norm(lmax, 6, rng)
    x = rng.normal(size=(4, (lmax + 1) ** 2, 1, 6)) * 0.3
    np.testing.assert_allclose(
        norm.call(x), reference_norm(norm, x), rtol=1e-12, atol=1e-12
    )


def test_norm_reads_degree_axis_through_mask() -> None:
    """The norm traces without slicing and is independent of the input layout."""
    rng = np.random.default_rng(13)
    norm = make_norm(2, 6, rng)
    x = torch.as_tensor(rng.normal(size=(5, 9, 1, 6)))
    graph = make_fx(lambda features: norm.call(features))(x)
    targets = {
        str(node.target) for node in graph.graph.nodes if node.op == "call_function"
    }
    assert not any("slice" in t or "select.int" in t for t in targets), targets
    strided = x.permute(3, 1, 2, 0).contiguous().permute(3, 1, 2, 0)
    assert not strided.is_contiguous()
    torch.testing.assert_close(norm.call(strided), norm.call(x), rtol=0, atol=1e-13)


def test_norm_gradients() -> None:
    """First and second feature derivatives agree with finite differences."""
    rng = np.random.default_rng(17)
    norm = make_norm(2, 3, rng)
    x = torch.as_tensor(rng.normal(size=(2, 9, 1, 3)), dtype=torch.float64)
    x.requires_grad_()
    assert torch.autograd.gradcheck(norm.call, (x,))
    assert torch.autograd.gradgradcheck(norm.call, (x,))
