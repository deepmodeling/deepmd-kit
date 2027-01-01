# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-balanced normalization of equivariant features."""

import numpy as np
import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    EquivariantRMSNorm,
)


def reference_norm(norm: EquivariantRMSNorm, x: np.ndarray) -> np.ndarray:
    """Evaluate the equivariant RMSNorm from its definition, degree by degree."""
    lmax = norm.lmax
    scale = norm.adam_scale.detach().numpy()
    bias = norm.bias.detach().numpy()
    row = x[:, 0]
    mean = row.mean(axis=-1, keepdims=True)
    centered = row - mean
    # Every degree contributes the mean square of its coefficients and
    # channels with weight 1 / (lmax + 1).
    variance = np.mean(centered**2, axis=-1) / (lmax + 1)
    for ell in range(1, lmax + 1):
        block = x[:, ell**2 : (ell + 1) ** 2]
        variance = variance + np.mean(block**2, axis=(1, 3)) / (lmax + 1)
    inv_rms = 1.0 / np.sqrt(variance + norm.eps)
    out = np.empty_like(x)
    out[:, 0] = centered * inv_rms[..., None] * scale[0] + bias
    for ell in range(1, lmax + 1):
        out[:, ell**2 : (ell + 1) ** 2] = (
            x[:, ell**2 : (ell + 1) ** 2] * inv_rms[:, None, :, None] * scale[ell]
        )
    return out


def make_norm(
    lmax: int, channels: int, rng: np.random.Generator, n_focus: int = 1
) -> EquivariantRMSNorm:
    """Return a norm with non-trivial affine parameters."""
    norm = EquivariantRMSNorm(
        lmax, channels, n_focus, eps=1e-5, precision="float64"
    ).cpu()
    with torch.no_grad():
        norm.adam_scale.copy_(
            torch.from_numpy(rng.uniform(0.5, 1.5, norm.adam_scale.shape))
        )
        norm.bias.copy_(torch.from_numpy(rng.normal(size=norm.bias.shape)))
    return norm


@pytest.mark.parametrize("lmax", [1, 2, 3])
def test_norm_matches_definition(lmax: int) -> None:
    """The masked implementation reproduces the degree-wise statistics."""
    rng = np.random.default_rng(11)
    norm = make_norm(lmax, 6, rng)
    x = rng.normal(size=(4, (lmax + 1) ** 2, 1, 6)) * 0.3
    torch.testing.assert_close(
        norm(torch.from_numpy(x)),
        torch.from_numpy(reference_norm(norm, x)),
        rtol=1e-12,
        atol=1e-12,
    )


def test_traced_norm_preserves_strided_focus_streams() -> None:
    """Each focus retains its own statistics in a traced graph."""
    rng = np.random.default_rng(13)
    norm = make_norm(2, 6, rng, n_focus=2)
    x = torch.as_tensor(rng.normal(size=(5, 9, 2, 6)))
    graph = make_fx(norm)(x)
    strided = x.permute(3, 1, 2, 0).contiguous().permute(3, 1, 2, 0)
    assert not strided.is_contiguous()
    expected = torch.from_numpy(reference_norm(norm, x.numpy()))
    torch.testing.assert_close(graph(strided), expected, rtol=0, atol=1e-13)


def test_norm_rejects_broadcastable_scale() -> None:
    """Every degree and channel must retain its own affine parameter."""
    record = EquivariantRMSNorm(2, 6).serialize()
    variables = record["@variables"]
    variables["adam_scale"] = variables["adam_scale"][..., :1]
    with pytest.raises(ValueError, match=r"adam_scale.*shape"):
        EquivariantRMSNorm.deserialize(record)


def test_norm_gradients() -> None:
    """First and second feature derivatives agree with finite differences."""
    rng = np.random.default_rng(17)
    norm = make_norm(2, 3, rng)
    x = torch.as_tensor(rng.normal(size=(2, 9, 1, 3)), dtype=torch.float64)
    x.requires_grad_()
    assert torch.autograd.gradcheck(norm, (x,))
    assert torch.autograd.gradgradcheck(norm, (x,))
