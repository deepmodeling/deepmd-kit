# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-wise frame maps and channel projections on packed coefficients."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    FrameContract,
    FrameExpand,
    GridBranch,
    GridMLP,
    GridNetMode,
    _project_frames,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so3 import (
    ChannelLinear,
)


@pytest.mark.parametrize(
    ("layout", "mmax", "degrees"),
    [
        ("packed", 2, [0, 1, 1, 1, 2, 2, 2, 2, 2]),
        ("packed", 1, [0, 1, 1, 1, 2, 2, 2]),
        ("m_major", 2, [0, 1, 2, 1, 2, 1, 2, 2, 2]),
        ("m_major", 1, [0, 1, 2, 1, 2, 1, 2]),
    ],
)
def test_degree_index(layout: str, mmax: int, degrees: list[int]) -> None:
    """Truncating the order keeps the degree of each retained coefficient."""
    mixer = FrameExpand(
        lmax=2,
        mmax=mmax,
        coefficient_layout=layout,
        n_frames=3,
        channels=4,
        trainable=True,
        seed=5,
    )
    np.testing.assert_array_equal(mixer.degree_index, degrees)


@pytest.mark.parametrize(
    ("cls", "width_in", "width_out"), [(FrameContract, 12, 4), (FrameExpand, 4, 12)]
)
def test_frame_map(
    cls: type[FrameContract] | type[FrameExpand], width_in: int, width_out: int
) -> None:
    """The same weight acts on every order and focus belonging to a degree."""
    import torch

    rng = np.random.default_rng(505)
    mixer = cls(
        lmax=2,
        mmax=2,
        coefficient_layout="packed",
        n_frames=3,
        channels=4,
        precision="float64",
        trainable=True,
        seed=5,
    )
    mixer.weight += 0.1 * rng.normal(size=mixer.weight.shape)
    data = mixer.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == 3
    assert set(data["@variables"]) == {"weight"}
    restored = cls.deserialize(data)
    np.testing.assert_array_equal(restored.weight, mixer.weight)

    coeff = rng.normal(size=(5, 9, 2, width_in))
    empty = coeff[:0]
    assert restored.call(empty).shape == (0, 9, 2, width_out)
    assert restored.call(torch.from_numpy(empty)).shape == (0, 9, 2, width_out)

    # Each degree shares a matrix across its 2*l+1 orders. The weight
    # derivative sums contributions from those rows, all nodes and both foci.
    degree = np.repeat(np.arange(3), [1, 3, 5])
    matrices = mixer.weight[degree]
    expected = np.einsum("ndfi,dio->ndfo", coeff, matrices)
    probe = rng.normal(size=expected.shape)
    grad_coeff = np.einsum("ndfo,dio->ndfi", probe, matrices)
    grad_weight = np.zeros_like(mixer.weight)
    np.add.at(grad_weight, degree, np.einsum("ndfi,ndfo->dio", coeff, probe))
    np.testing.assert_allclose(mixer.call(coeff), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(restored.call(coeff), expected, rtol=1e-12, atol=1e-12)

    x = torch.from_numpy(coeff).requires_grad_()
    weight = torch.from_numpy(restored.weight).requires_grad_()
    restored.weight = weight
    output = restored.call(x)
    dx, dw = torch.autograd.grad(output, (x, weight), torch.from_numpy(probe))
    np.testing.assert_allclose(
        output.detach().numpy(), expected, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(dx.numpy(), grad_coeff, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dw.numpy(), grad_weight, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n_frames", [1, 2, 3])
def test_project_frames(n_frames: int) -> None:
    """The channel map acts independently on the final axis of each frame."""
    import torch

    projection = ChannelLinear(
        in_channels=4,
        out_channels=6,
        precision="float64",
        bias=False,
        trainable=True,
        seed=11,
    )
    rng = np.random.default_rng(2026)
    frames = rng.normal(size=(5, 9, 2, n_frames, 4))
    coeff = frames.reshape(5, 9, 2, n_frames * 4)
    expected = (frames @ projection.weight).reshape(5, 9, 2, n_frames * 6)
    actual = _project_frames(coeff, projection, n_frames)
    tensor = _project_frames(torch.from_numpy(coeff), projection, n_frames)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tensor.numpy(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("n_frames", "mode", "branches"),
    [(1, "self", 0), (3, "self", 0), (2, "cross", 0), (1, None, 1), (2, None, 2)],
)
def test_grid_product(n_frames: int, mode: GridNetMode | None, branches: int) -> None:
    """Channel mixing commutes with frame projection before the grid product."""
    import torch

    rng = np.random.default_rng(404)
    to_mat = rng.normal(size=(7, 9, n_frames))
    from_mat = rng.normal(size=(9, n_frames, 7))
    shape = (3, 9, 2, n_frames * 4)
    operands = rng.normal(size=(2, *shape))
    left, right = operands
    config = {
        "channels": 4,
        "n_frames": n_frames,
        "precision": "float64",
        "trainable": True,
        "seed": 5,
    }
    if mode is None:
        mixer = GridBranch(n_branches=branches, **config)
        scalar_pair = rng.normal(size=(3, 2, 8))
        mixer.router.weight += 0.1 * rng.normal(size=mixer.router.weight.shape)
    else:
        mixer = GridMLP(mode=mode, **config)
        scalar_pair = None
    for proj in (mixer.left_proj, mixer.right_proj, mixer.out_proj):
        proj.weight += 0.1 * rng.normal(size=proj.weight.shape)

    # The reference mixes channels on the grid. The module applies the
    # same maps to the coefficients of each frame independently.
    a, b = np.einsum(
        "gdk,indfkc->ingfc", to_mat, operands.reshape(2, 3, 9, 2, n_frames, 4)
    )
    if mode == "self":
        a = b = np.concatenate([a, b], axis=-1)
    product = (a @ mixer.left_proj.weight) * (b @ mixer.right_proj.weight)
    if mode is None:
        logits = scalar_pair @ mixer.router.weight
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        product = np.einsum(
            "ngfbc,nfb->ngfc", product.reshape(3, 7, 2, branches, 4), weights
        )
    expected = np.einsum(
        "dkg,ngfc->ndfkc", from_mat, product @ mixer.out_proj.weight
    ).reshape(shape)

    data = mixer.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == n_frames
    restored = type(mixer).deserialize(data)

    def to_grid(coeff: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        xp = torch if torch.is_tensor(coeff) else np
        frames = coeff.reshape(3, 9, 2, n_frames, -1)
        return xp.einsum("gdk,ndfkc->ngfc", xp.asarray(to_mat), frames)

    def from_grid(grid: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        xp = torch if torch.is_tensor(grid) else np
        frames = xp.einsum("dkg,ngfc->ndfkc", xp.asarray(from_mat), grid)
        return frames.reshape(3, 9, 2, -1)

    def grid_product(
        a: np.ndarray | torch.Tensor,
        b: np.ndarray | torch.Tensor,
        weights: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray | torch.Tensor:
        value = to_grid(a) * to_grid(b)
        if weights is not None:
            xp = torch if torch.is_tensor(value) else np
            value = xp.einsum(
                "ngfbc,nfb->ngfc", value.reshape(3, 7, 2, branches, 4), weights
            )
        return from_grid(value)

    actual = mixer.call(left, right, scalar_pair, product=grid_product)
    tensor = restored.call(
        torch.from_numpy(left),
        torch.from_numpy(right),
        None if scalar_pair is None else torch.from_numpy(scalar_pair),
        product=grid_product,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tensor.numpy(), expected, rtol=1e-12, atol=1e-12)
