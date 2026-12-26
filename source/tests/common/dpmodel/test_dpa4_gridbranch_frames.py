# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the frame-aware DPA4 ``GridBranch``."""

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import GridBranch as DPGridBranch


def _make_grid_fns(to_mat: np.ndarray, from_mat: np.ndarray, n_frames: int):
    """Build namespace-agnostic frame-aware ``to_grid``/``from_grid`` closures."""

    def to_grid(coeff):
        xp = array_api_compat.array_namespace(coeff)
        dev = array_api_compat.device(coeff)
        mat = xp.asarray(to_mat, device=dev)
        if mat.dtype != coeff.dtype:
            mat = xp.astype(mat, coeff.dtype)
        n_batch, coeff_dim, n_focus, _ = coeff.shape
        cv = xp.reshape(coeff, (n_batch, coeff_dim, n_focus, n_frames, -1))
        prod = mat[None, :, :, None, :, None] * cv[:, None, :, :, :, :]
        prod = xp.sum(prod, axis=4)
        return xp.sum(prod, axis=2)

    def from_grid(grid):
        xp = array_api_compat.array_namespace(grid)
        dev = array_api_compat.device(grid)
        mat = xp.asarray(from_mat, device=dev)
        if mat.dtype != grid.dtype:
            mat = xp.astype(mat, grid.dtype)
        n_batch, _, n_focus, n_channels = grid.shape
        coeff_dim = from_mat.shape[0]
        grid_p = xp.permute_dims(grid, (0, 2, 1, 3))
        prod = mat[None, :, None, :, :, None] * grid_p[:, None, :, None, :, :]
        prod = xp.sum(prod, axis=4)
        return xp.reshape(prod, (n_batch, coeff_dim, n_focus, n_frames * n_channels))

    return to_grid, from_grid


@pytest.mark.parametrize("n_frames", [1, 2])  # number of Wigner-D frames
@pytest.mark.parametrize("n_branches", [1, 2])  # scalar-routed product branches
def test_gridbranch_serialize_roundtrip(n_frames: int, n_branches: int) -> None:
    """Serialize -> deserialize -> forward is identical; n_frames in config."""
    channels, n_batch, coeff_dim, n_focus, grid_size = 4, 3, 9, 2, 7
    rng = np.random.default_rng(404)
    to_mat = rng.normal(size=(grid_size, coeff_dim, n_frames))
    from_mat = rng.normal(size=(coeff_dim, n_frames, grid_size))
    to_grid, from_grid = _make_grid_fns(to_mat, from_mat, n_frames)

    branch = DPGridBranch(
        channels=channels,
        n_branches=n_branches,
        n_frames=n_frames,
        precision="float64",
        trainable=True,
        seed=5,
    )
    for proj in (
        branch.left_proj,
        branch.right_proj,
        branch.router,
        branch.out_proj,
    ):
        proj.weight = proj.weight + 0.1 * rng.normal(size=proj.weight.shape)

    data = branch.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == n_frames
    restored = DPGridBranch.deserialize(data)

    left = rng.normal(size=(n_batch, coeff_dim, n_focus, n_frames * channels))
    right = rng.normal(size=(n_batch, coeff_dim, n_focus, n_frames * channels))
    scalar_pair = rng.normal(size=(n_batch, n_focus, 2 * channels))
    out0 = branch.call(left, right, scalar_pair, to_grid=to_grid, from_grid=from_grid)
    out1 = restored.call(left, right, scalar_pair, to_grid=to_grid, from_grid=from_grid)
    assert out0.shape == (n_batch, coeff_dim, n_focus, n_frames * channels)
    np.testing.assert_allclose(
        np.asarray(out0), np.asarray(out1), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("n_frames", [1, 2])  # number of Wigner-D frames
@pytest.mark.parametrize("n_branches", [1, 2])  # scalar-routed product branches
def test_gridbranch_torch_namespace(n_frames: int, n_branches: int) -> None:
    """``GridBranch.call`` on torch input matches the numpy-input result."""
    import torch

    channels, n_batch, coeff_dim, n_focus, grid_size = 4, 3, 9, 2, 7
    rng = np.random.default_rng(77)
    to_mat = rng.normal(size=(grid_size, coeff_dim, n_frames))
    from_mat = rng.normal(size=(coeff_dim, n_frames, grid_size))
    to_grid, from_grid = _make_grid_fns(to_mat, from_mat, n_frames)

    branch = DPGridBranch(
        channels=channels,
        n_branches=n_branches,
        n_frames=n_frames,
        precision="float64",
        trainable=True,
        seed=9,
    )
    left = rng.normal(size=(n_batch, coeff_dim, n_focus, n_frames * channels))
    right = rng.normal(size=(n_batch, coeff_dim, n_focus, n_frames * channels))
    scalar_pair = rng.normal(size=(n_batch, n_focus, 2 * channels))

    np_out = branch.call(left, right, scalar_pair, to_grid=to_grid, from_grid=from_grid)
    torch_out = branch.call(
        torch.from_numpy(left),
        torch.from_numpy(right),
        torch.from_numpy(scalar_pair),
        to_grid=to_grid,
        from_grid=from_grid,
    )
    np.testing.assert_allclose(
        np.asarray(np_out),
        torch_out.detach().cpu().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
