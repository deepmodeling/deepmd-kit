# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 SO(3)-grid per-degree frame mixers.

Covers ``FrameContract``, ``FrameExpand``, and ``_build_frame_degree_index``,
including serialization round-trips, empty batches, array-API namespaces, and
gradient parity of ``xp_einsum`` / ``_xp_einsum_fallback`` against ``torch.einsum``.
"""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import FrameContract as DPFrameContract
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import FrameExpand as DPFrameExpand
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    _build_frame_degree_index,
)
from deepmd.dpmodel.descriptor.dpa4_nn.indexing import (
    build_m_major_l_index,
)


@pytest.mark.parametrize("cls", [DPFrameContract, DPFrameExpand])  # mixer class
def test_serialize_roundtrip(cls) -> None:
    """Serialize -> deserialize -> forward is identical; @version == 1."""
    lmax, channels, n_frames = 2, 4, 3
    coeff_dim = (lmax + 1) ** 2
    n_batch, n_focus = 3, 2
    rng = np.random.default_rng(505)

    mod = cls(
        lmax=lmax,
        mmax=lmax,
        coefficient_layout="packed",
        n_frames=n_frames,
        channels=channels,
        precision="float64",
        trainable=True,
        seed=5,
    )
    mod.weight = mod.weight + 0.1 * rng.normal(size=mod.weight.shape)

    data = mod.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == n_frames
    assert set(data["@variables"]) == {"weight"}
    restored = cls.deserialize(data)
    np.testing.assert_array_equal(restored.weight, mod.weight)

    in_ch = mod.weight.shape[1]
    coeff = rng.normal(size=(n_batch, coeff_dim, n_focus, in_ch))
    out0 = mod.call(coeff)
    out1 = restored.call(coeff)
    np.testing.assert_allclose(
        np.asarray(out0), np.asarray(out1), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("lmax,mmax", [(2, 2), (3, 3), (3, 1)])  # degree, order
@pytest.mark.parametrize("layout", ["packed", "m_major"])  # coefficient layout
def test_degree_index(lmax: int, mmax: int, layout: str) -> None:
    """``_build_frame_degree_index`` maps each ``(l, m)`` row to its degree ``l``."""
    dp_idx = np.asarray(
        _build_frame_degree_index(lmax=lmax, mmax=mmax, coefficient_layout=layout)
    )
    if layout == "packed":
        expected = np.repeat(
            np.arange(lmax + 1), [2 * min(deg, mmax) + 1 for deg in range(lmax + 1)]
        )
    else:
        expected = np.asarray(build_m_major_l_index(lmax, mmax))
    np.testing.assert_array_equal(dp_idx, expected)


@pytest.mark.parametrize("cls", [DPFrameContract, DPFrameExpand])  # mixer class
def test_torch_namespace(cls) -> None:
    """Mixer ``call`` on torch input matches the numpy-input result."""
    import torch

    lmax, channels, n_frames = 2, 4, 3
    coeff_dim = (lmax + 1) ** 2
    n_batch, n_focus = 3, 2
    rng = np.random.default_rng(606)

    mod = cls(
        lmax=lmax,
        mmax=lmax,
        coefficient_layout="packed",
        n_frames=n_frames,
        channels=channels,
        precision="float64",
        trainable=True,
        seed=9,
    )
    in_ch = mod.weight.shape[1]
    coeff = rng.normal(size=(n_batch, coeff_dim, n_focus, in_ch))
    np_out = mod.call(coeff)
    torch_out = mod.call(torch.from_numpy(coeff))
    np.testing.assert_allclose(
        np.asarray(np_out),
        torch_out.detach().cpu().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "cls",
    [
        DPFrameContract,  # (N, D, F, K*C) -> (N, D, F, C)
        DPFrameExpand,  # (N, D, F, C) -> (N, D, F, K*C)
    ],
)
def test_empty_batch_passes_through(cls) -> None:
    """An empty node axis yields ``(0, D, F, o)`` on every namespace."""
    import torch

    lmax, kmax, channels, n_focus = 2, 1, 4, 2
    n_frames = 2 * kmax + 1
    coeff_dim = (lmax + 1) ** 2
    mod = cls(
        lmax=lmax,
        mmax=lmax,
        coefficient_layout="packed",
        n_frames=n_frames,
        channels=channels,
        precision="float64",
        trainable=True,
        seed=7,
    )
    in_dim = n_frames * channels if cls is DPFrameContract else channels
    out_dim = channels if cls is DPFrameContract else n_frames * channels
    coeff = np.zeros((0, coeff_dim, n_focus, in_dim), dtype=np.float64)
    out = mod.call(coeff)
    assert out.shape == (0, coeff_dim, n_focus, out_dim)
    t_out = mod.call(torch.from_numpy(coeff))
    assert tuple(t_out.shape) == (0, coeff_dim, n_focus, out_dim)


@pytest.mark.parametrize(
    "cls",
    [
        DPFrameContract,  # (N, D, F, K*C) -> (N, D, F, C)
        DPFrameExpand,  # (N, D, F, C) -> (N, D, F, K*C)
    ],
)
def test_focus_batched_lowering_matches_einsum_backward(cls) -> None:
    """``F > 1`` forward and backward parity against ``einsum('ndfi,dio->ndfo')``."""
    import torch

    from deepmd.dpmodel.array_api import (
        _xp_einsum_fallback,
        xp_einsum,
    )

    lmax, kmax, channels = 2, 1, 4
    n_frames = 2 * kmax + 1
    coeff_dim = (lmax + 1) ** 2
    n_batch, n_focus = 5, 2
    rng = np.random.default_rng(2026)

    mod = cls(
        lmax=lmax,
        mmax=lmax,
        coefficient_layout="packed",
        n_frames=n_frames,
        channels=channels,
        precision="float64",
        trainable=True,
        seed=7,
    )
    in_dim = mod.weight.shape[1]
    degree_index = torch.from_numpy(np.asarray(mod.degree_index, dtype=np.int64))
    base_weight = torch.from_numpy(np.asarray(mod.weight, dtype=np.float64))
    coeff_np = rng.normal(size=(n_batch, coeff_dim, n_focus, in_dim))

    coeff_ref = torch.from_numpy(coeff_np).requires_grad_(True)
    weight_ref = base_weight.clone().requires_grad_(True)
    ref = torch.einsum(
        "ndfi,dio->ndfo", coeff_ref, weight_ref.index_select(0, degree_index)
    )
    grad_out = torch.from_numpy(rng.normal(size=tuple(ref.shape)))
    ref.backward(grad_out)

    # Module call agrees with the einsum contract on values.
    np.testing.assert_allclose(
        np.asarray(mod.call(coeff_np)), ref.detach().numpy(), rtol=1e-12, atol=1e-12
    )

    for fn in (xp_einsum, _xp_einsum_fallback):
        coeff_t = torch.from_numpy(coeff_np).requires_grad_(True)
        weight_t = base_weight.clone().requires_grad_(True)
        out = fn("ndfi,dio->ndfo", coeff_t, weight_t.index_select(0, degree_index))
        np.testing.assert_allclose(
            out.detach().numpy(), ref.detach().numpy(), rtol=1e-12, atol=1e-12
        )
        out.backward(grad_out)
        np.testing.assert_allclose(
            coeff_t.grad.numpy(), coeff_ref.grad.numpy(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            weight_t.grad.numpy(), weight_ref.grad.numpy(), rtol=1e-12, atol=1e-12
        )
