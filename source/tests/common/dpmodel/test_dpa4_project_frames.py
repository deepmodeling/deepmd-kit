# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the frame-aware DPA4 grid helper ``_project_frames``."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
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
