# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 ``EquivariantFFN`` SO(3)-grid (``ffn_so3_grid``) path."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.ffn import EquivariantFFN as DPFFN
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import SO3GridNet as DPSO3GridNet


def _build_ffn(
    *, lmax: int, channels: int, hidden_channels: int, ffn_config: dict, seed: int = 7
) -> DPFFN:
    """Build a dpmodel ``EquivariantFFN`` with perturbed ``so3_linear_2`` weights."""
    ffn = DPFFN(
        lmax=lmax,
        channels=channels,
        hidden_channels=hidden_channels,
        precision="float64",
        trainable=True,
        seed=seed,
        **ffn_config,
    )
    rng = np.random.default_rng(2100)
    ffn.so3_linear_2.weight = ffn.so3_linear_2.weight + 0.1 * rng.normal(
        size=ffn.so3_linear_2.weight.shape
    )
    return ffn


def test_ffn_so3_grid_constructs() -> None:
    """The dp FFN with ``ffn_so3_grid=True`` constructs and runs cleanly."""
    lmax, channels, hidden_channels, kmax = 3, 8, 8, 1
    ffn = _build_ffn(
        lmax=lmax,
        channels=channels,
        hidden_channels=hidden_channels,
        ffn_config={
            "kmax": kmax,
            "ffn_so3_grid": True,
            "grid_mlp": False,
            "grid_branch": 0,
        },
        seed=3,
    )
    assert isinstance(ffn.act, DPSO3GridNet)
    assert ffn.grid_n_frames == 2 * kmax + 1
    assert ffn.so3_linear_1.out_channels == 2 * ffn.grid_n_frames * hidden_channels
    assert ffn.so3_linear_2.in_channels == ffn.grid_n_frames * hidden_channels
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, (lmax + 1) ** 2, 1, channels))
    out = np.asarray(ffn.call(x))
    assert out.shape == x.shape
    assert np.max(np.abs(out)) > 1e-6


@pytest.mark.parametrize(
    "grid_mlp,grid_branch",  # grid op: (False,0)->glu, (True,0)->mlp, (False,1)->branch
    [(False, 0), (True, 0), (False, 1)],
)
def test_ffn_so3_serialize_roundtrip(grid_mlp: bool, grid_branch: int) -> None:
    """``ffn_so3_grid`` FFN serialize -> deserialize -> forward is identical."""
    lmax, channels, hidden_channels, kmax = 3, 8, 8, 1
    dp_ffn = _build_ffn(
        lmax=lmax,
        channels=channels,
        hidden_channels=hidden_channels,
        ffn_config={
            "kmax": kmax,
            "ffn_so3_grid": True,
            "grid_mlp": grid_mlp,
            "grid_branch": grid_branch,
        },
    )
    data = dp_ffn.serialize()
    assert data["@class"] == "EquivariantFFN"
    assert data["config"]["ffn_so3_grid"] is True
    restored = DPFFN.deserialize(data)
    rng = np.random.default_rng(33)
    x = rng.normal(size=(5, (lmax + 1) ** 2, 1, channels))
    out = np.asarray(dp_ffn.call(x))
    assert np.max(np.abs(out)) > 1e-6
    np.testing.assert_allclose(
        np.asarray(restored.call(x)), out, rtol=1e-12, atol=1e-12
    )
