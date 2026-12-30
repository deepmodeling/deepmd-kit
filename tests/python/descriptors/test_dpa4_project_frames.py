# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 projections and grid operations on single and multiple frames."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    GridBranch,
    GridMLP,
    _project_frames,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so3 import ChannelLinear as DPChannelLinear


@pytest.mark.parametrize("n_frames", [1, 2, 3])  # number of Wigner-D frames
def test_project_frames_matches_per_frame_linear(n_frames: int) -> None:
    """``_project_frames`` applies ``ChannelLinear`` independently to each frame."""
    c_in, c_out = 4, 6
    n_batch, coeff_dim, n_focus = 5, 9, 2
    rng = np.random.default_rng(2026)

    dp_proj = DPChannelLinear(
        in_channels=c_in,
        out_channels=c_out,
        precision="float64",
        bias=False,
        trainable=True,
        seed=11,
    )
    dp_proj.weight = dp_proj.weight + 0.1 * rng.normal(size=dp_proj.weight.shape)

    coeff = rng.normal(size=(n_batch, coeff_dim, n_focus, n_frames * c_in))
    dp_out = np.asarray(_project_frames(coeff, dp_proj, n_frames))
    per_frame = coeff.reshape(n_batch, coeff_dim, n_focus, n_frames, c_in)
    expected = np.concatenate(
        [np.asarray(dp_proj.call(per_frame[:, :, :, k, :])) for k in range(n_frames)],
        axis=-1,
    )
    assert dp_out.shape == (n_batch, coeff_dim, n_focus, n_frames * c_out)
    np.testing.assert_allclose(dp_out, expected, rtol=1e-12, atol=1e-12)


def test_project_frames_torch_namespace() -> None:
    """``_project_frames`` on torch input matches the numpy-input result."""
    import torch

    c_in, c_out, n_frames = 4, 5, 2
    dp_proj = DPChannelLinear(
        in_channels=c_in,
        out_channels=c_out,
        precision="float64",
        bias=False,
        trainable=True,
        seed=21,
    )
    rng = np.random.default_rng(99)
    coeff = rng.normal(size=(3, 9, 2, n_frames * c_in))

    np_out = _project_frames(coeff, dp_proj, n_frames)
    torch_out = _project_frames(torch.from_numpy(coeff), dp_proj, n_frames)
    np.testing.assert_allclose(
        np.asarray(np_out),
        torch_out.detach().cpu().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def _make_grid_fns(
    to_mat: np.ndarray, from_mat: np.ndarray, n_frames: int
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """Build namespace-agnostic frame-aware ``to_grid``/``from_grid`` closures."""

    def to_grid(coeff: Any) -> Any:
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

    def from_grid(grid: Any) -> Any:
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


@pytest.mark.parametrize(
    "n_frames,mode,n_branches,backend",
    [
        (1, "self", 0, "numpy"),
        (3, "self", 0, "torch"),
        (1, "cross", 0, "torch"),
        (2, "cross", 0, "torch"),
        (2, "cross", 0, "numpy"),
        (1, None, 1, "numpy"),
        (2, None, 2, "numpy"),
        (2, None, 1, "torch"),
        (2, None, 2, "torch"),
    ],
)
def test_grid_projection_roundtrip(
    n_frames: int, mode: str | None, n_branches: int, backend: str
) -> None:
    """The serialized mixer preserves frame layout and NumPy and Torch values."""
    channels, n_batch, coeff_dim, n_focus, grid_size = 4, 3, 9, 2, 7
    rng = np.random.default_rng(404)
    to_mat = rng.normal(size=(grid_size, coeff_dim, n_frames))
    from_mat = rng.normal(size=(coeff_dim, n_frames, grid_size))
    to_grid, from_grid = _make_grid_fns(to_mat, from_mat, n_frames)
    config = {
        "channels": channels,
        "n_frames": n_frames,
        "precision": "float64",
        "trainable": True,
        "seed": 5,
    }
    if mode is None:
        mixer = GridBranch(n_branches=n_branches, **config)
        scalar_pair = rng.normal(size=(n_batch, n_focus, 2 * channels))
        mixer.router.weight += 0.1 * rng.normal(size=mixer.router.weight.shape)
    else:
        mixer = GridMLP(mode=mode, **config)
        scalar_pair = None
    for proj in (mixer.left_proj, mixer.right_proj, mixer.out_proj):
        proj.weight += 0.1 * rng.normal(size=proj.weight.shape)

    data = mixer.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == n_frames
    restored = type(mixer).deserialize(data)
    shape = (n_batch, coeff_dim, n_focus, n_frames * channels)
    left, right = rng.normal(size=shape), rng.normal(size=shape)
    expected = mixer.call(
        left, right, scalar_pair, to_grid=to_grid, from_grid=from_grid
    )
    assert expected.shape == shape
    if backend == "torch":
        import torch

        left = torch.from_numpy(left)
        right = torch.from_numpy(right)
        if scalar_pair is not None:
            scalar_pair = torch.from_numpy(scalar_pair)
    actual = restored.call(
        left, right, scalar_pair, to_grid=to_grid, from_grid=from_grid
    )
    if backend == "torch":
        actual = actual.detach().cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
