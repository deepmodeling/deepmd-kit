# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-wise frame maps and channel projections on packed coefficients."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    GridNetMode,
    _project_frames,
)
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    FrameContract,
    FrameExpand,
    GridBranch,
    GridMLP,
)
from deepmd.execution.descriptors.dpa4_nn.so3 import (
    ChannelLinear,
)

from ....support.dpa4_parity import (
    perturb_parameters,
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
    assert mixer.degree_index.tolist() == degrees


@pytest.mark.parametrize(
    ("cls", "width_in", "width_out"), [(FrameContract, 12, 4), (FrameExpand, 4, 12)]
)
def test_frame_map(
    cls: type[FrameContract] | type[FrameExpand], width_in: int, width_out: int
) -> None:
    """The same weight acts on every order and focus belonging to a degree."""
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
    perturb_parameters(mixer.cpu(), seed=505)
    data = mixer.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == 3
    assert set(data["@variables"]) == {"weight"}
    restored = cls.deserialize(data).cpu()
    assert torch.equal(restored.weight, mixer.weight)

    coeff = rng.normal(size=(5, 9, 2, width_in))
    x = torch.from_numpy(coeff).requires_grad_()
    assert restored(x[:0]).shape == (0, 9, 2, width_out)

    # Each degree shares a matrix across its 2*l+1 orders. The weight
    # derivative sums contributions from those rows, all nodes and both foci.
    degree = np.repeat(np.arange(3), [1, 3, 5])
    matrices = mixer.weight.detach().numpy()[degree]
    expected = np.einsum("ndfi,dio->ndfo", coeff, matrices)
    probe = rng.normal(size=expected.shape)
    grad_coeff = np.einsum("ndfo,dio->ndfi", probe, matrices)
    grad_weight = np.zeros(mixer.weight.shape)
    np.add.at(grad_weight, degree, np.einsum("ndfi,ndfo->dio", coeff, probe))
    output = restored(x)
    dx, dw = torch.autograd.grad(output, (x, restored.weight), torch.from_numpy(probe))
    torch.testing.assert_close(
        (output, dx, dw),
        tuple(torch.from_numpy(value) for value in (expected, grad_coeff, grad_weight)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("n_frames", [1, 2, 3])
def test_project_frames(n_frames: int) -> None:
    """The channel map acts independently on the final axis of each frame."""
    projection = ChannelLinear(
        in_channels=4,
        out_channels=6,
        precision="float64",
        bias=False,
        trainable=True,
        seed=11,
    ).cpu()
    rng = np.random.default_rng(2026)
    frames = rng.normal(size=(5, 9, 2, n_frames, 4))
    coeff = frames.reshape(5, 9, 2, n_frames * 4)
    expected = (frames @ projection.weight.detach().numpy()).reshape(
        5, 9, 2, n_frames * 6
    )
    actual = _project_frames(torch.from_numpy(coeff), projection, n_frames)
    torch.testing.assert_close(
        actual, torch.from_numpy(expected), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    ("n_frames", "mode", "branches"),
    [(1, "self", 0), (3, "self", 0), (2, "cross", 0), (1, None, 1), (2, None, 2)],
)
def test_grid_product(n_frames: int, mode: GridNetMode | None, branches: int) -> None:
    """Channel mixing commutes with frame projection before the grid product."""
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
    else:
        mixer = GridMLP(mode=mode, **config)
        scalar_pair = None
    perturb_parameters(mixer.cpu(), seed=404)

    # The reference mixes channels on the grid. The module applies the
    # same maps to the coefficients of each frame independently.
    a, b = np.einsum(
        "gdk,indfkc->ingfc", to_mat, operands.reshape(2, 3, 9, 2, n_frames, 4)
    )
    if mode == "self":
        a = b = np.concatenate([a, b], axis=-1)
    product = (a @ mixer.left_proj.weight.detach().numpy()) * (
        b @ mixer.right_proj.weight.detach().numpy()
    )
    if mode is None:
        logits = scalar_pair @ mixer.router.weight.detach().numpy()
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        product = np.einsum(
            "ngfbc,nfb->ngfc", product.reshape(3, 7, 2, branches, 4), weights
        )
    expected = np.einsum(
        "dkg,ngfc->ndfkc", from_mat, product @ mixer.out_proj.weight.detach().numpy()
    ).reshape(shape)

    data = mixer.serialize()
    assert data["@version"] == 1
    assert data["config"]["n_frames"] == n_frames
    restored = type(mixer).deserialize(data).cpu()

    def to_grid(coeff: torch.Tensor) -> torch.Tensor:
        frames = coeff.reshape(3, 9, 2, n_frames, -1)
        return torch.einsum("gdk,ndfkc->ngfc", torch.from_numpy(to_mat), frames)

    def grid_product(
        a: torch.Tensor,
        b: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = to_grid(a) * to_grid(b)
        if weights is not None:
            value = torch.einsum(
                "ngfbc,nfb->ngfc", value.reshape(3, 7, 2, branches, 4), weights
            )
        frames = torch.einsum("dkg,ngfc->ndfkc", torch.from_numpy(from_mat), value)
        return frames.reshape(3, 9, 2, -1)

    actual = restored(
        torch.from_numpy(left),
        torch.from_numpy(right),
        None if scalar_pair is None else torch.from_numpy(scalar_pair),
        product=grid_product,
    )
    torch.testing.assert_close(
        actual, torch.from_numpy(expected), rtol=1e-12, atol=1e-12
    )
