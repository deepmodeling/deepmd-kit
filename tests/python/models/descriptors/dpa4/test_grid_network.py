# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spherical and rotation-grid networks on the same coefficient inputs."""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.ffn import (
    EquivariantFFN,
)
from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    GridNetLayout,
    GridNetMode,
    GridNetOp,
    S2GridNet,
    SO3GridNet,
)
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    WignerDCalculator,
)


def _network(
    mode: GridNetMode,
    op_type: GridNetOp,
    layout: GridNetLayout,
    kmax: int | None,
    n_focus: int,
    scale: float | None,
) -> S2GridNet | SO3GridNet:
    config = {
        "lmax": 2,
        "channels": 4,
        "n_focus": n_focus,
        "mode": mode,
        "op_type": op_type,
        "layout": layout,
        "residual_scale_init": scale,
        "precision": "float64",
        "trainable": True,
        "seed": 7,
    }
    if kmax is None:
        net = S2GridNet(grid_method="lebedev", **config)
    else:
        net = SO3GridNet(kmax=kmax, grid_branches=2, **config)

    # Non-initial weights distinguish restoration from construction with the seed.
    rng = np.random.default_rng(2100)
    maps = [net.scalar_gate]
    if op_type != "glu":
        op = net.grid_op
        maps.extend([op.left_proj, op.right_proj, op.out_proj])
    if op_type == "branch":
        maps.append(net.grid_op.router)
    if kmax is not None and mode == "cross":
        maps.extend([net.frame_expand, net.frame_contract])
    for mapping in maps:
        mapping.weight += 0.1 * rng.normal(size=mapping.weight.shape)
    if scale is not None:
        net.residual_scale += 0.1 * rng.normal(size=net.residual_scale.shape)
    return net


@pytest.mark.parametrize(
    ("mode", "op_type", "layout", "kmax", "n_focus", "scale"),
    [
        ("cross", "glu", "ndfc", None, 2, None),
        ("cross", "mlp", "ndfc", None, 2, 0.5),
        ("cross", "branch", "flat", None, 2, None),
        ("self", "glu", "ndfc", 1, 1, 0.5),
        ("self", "mlp", "ndfc", 2, 2, 0.5),
        ("self", "branch", "ndfc", 2, 1, 0.5),
        ("cross", "glu", "flat", 1, 2, 0.5),
        ("cross", "mlp", "ndfc", 2, 2, 0.5),
        ("cross", "branch", "flat", 2, 2, 0.5),
    ],
)
def test_rotation_and_restoration(
    mode: GridNetMode,
    op_type: GridNetOp,
    layout: GridNetLayout,
    kmax: int | None,
    n_focus: int,
    scale: float | None,
) -> None:
    """Rotating both operands rotates the result by the same Wigner matrix."""
    net = _network(mode, op_type, layout, kmax, n_focus, scale)
    rng = np.random.default_rng(44)
    # Self products consume two sets of frame channels. Cross products
    # receive separate arrays and expand the frames inside the network.
    frames = 1 if kmax is None else 2 * kmax + 1
    width = 4 * frames if mode == "self" else 4
    shape = (4, 9, n_focus * width) if layout == "flat" else (4, 9, n_focus, width)
    if mode == "self":
        query = rng.normal(size=(*shape[:-1], 2 * width))
        context = None
    else:
        query = rng.normal(size=shape)
        context = rng.normal(size=shape)
    quat = rng.normal(size=(4, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    rotation = WignerDCalculator(2, precision="float64")(quat)[0]

    def rotate(coefficients: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj...->ni...", rotation, coefficients)

    expected = net.call(query, context)
    rotated = net.call(rotate(query), None if context is None else rotate(context))
    assert np.max(np.abs(expected)) > 1e-6
    assert rotated.shape == shape
    np.testing.assert_allclose(rotated, rotate(expected), rtol=1e-10, atol=1e-10)

    data = net.serialize()
    assert data["@version"] == 1
    assert data["@class"] == ("S2GridNet" if kmax is None else "SO3GridNet")
    assert data["config"]["residual_scale_init"] == scale
    variables = data["@variables"]
    assert ("residual_scale" in variables) == (scale is not None)
    if kmax is not None:
        assert data["config"]["kmax"] == kmax
        for key in ("frame_expand.weight", "frame_contract.weight"):
            assert (key in variables) == (mode == "cross")

    restored = type(net).deserialize(data)
    if scale is None:
        assert restored.residual_scale is None
    else:
        np.testing.assert_array_equal(restored.residual_scale, net.residual_scale)
    np.testing.assert_allclose(
        restored.call(query, context), expected, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("kmax", [None, 2])
def test_cross_tensor_inputs(kmax: int | None) -> None:
    """The MLP preserves the Torch namespace and matches NumPy evaluation."""
    import torch

    net = _network("cross", "mlp", "ndfc", kmax, 2, 0.7)
    query, context = np.random.default_rng(77).normal(size=(2, 5, 9, 2, 4))
    expected = net.call(query, context)
    actual = net.call(torch.from_numpy(query), torch.from_numpy(context))
    assert torch.is_tensor(actual)
    np.testing.assert_allclose(
        actual.detach().numpy(), expected, rtol=1e-12, atol=1e-12
    )


def test_edge_grid_integrates_the_highest_azimuthal_order() -> None:
    """A rotation by π/4 about the polar axis flips both m=4 operands."""
    net = S2GridNet(
        lmax=4,
        mmax=4,
        channels=1,
        mode="self",
        op_type="glu",
        layout="fndc",
        coefficient_layout="m_major",
        grid_method="e3nn",
        trainable=False,
        seed=17,
    )
    # The product of two m=4 fields has orders 0 and 8, never 4.
    query = np.zeros((1, 1, 25, 2))
    # The m-major order ends with the positive component of degree four.
    query[0, 0, -1] = 1.0
    result = net(query)
    assert abs(result[0, 0, -1, 0]) < 1e-14
    assert np.max(np.abs(result)) > 1e-3


def test_cross_mixed_precision() -> None:
    """A float64 SO(3) network accepts float32 query and context arrays."""
    net = _network("cross", "glu", "ndfc", 1, 1, None)
    query, context = np.random.default_rng(909).normal(size=(2, 3, 9, 1, 4))
    actual = net.call(query.astype(np.float32), context.astype(np.float32))
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, net.call(query, context), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("grid_mlp", "grid_branch"), [(False, 0), (True, 0), (False, 1)]
)
def test_so3_feed_forward(grid_mlp: bool, grid_branch: int) -> None:
    """The two channel projections bracket the SO(3) activation across all frames."""
    ffn = EquivariantFFN(
        lmax=3,
        channels=8,
        hidden_channels=8,
        kmax=1,
        ffn_so3_grid=True,
        grid_mlp=grid_mlp,
        grid_branch=grid_branch,
        precision="float64",
        trainable=True,
        seed=7,
    )
    assert isinstance(ffn.act, SO3GridNet)
    assert ffn.grid_n_frames == 3
    assert ffn.so3_linear_1.out_channels == 2 * 3 * 8
    assert ffn.so3_linear_2.in_channels == 3 * 8
    rng = np.random.default_rng(2100)
    ffn.so3_linear_2.weight += 0.1 * rng.normal(size=ffn.so3_linear_2.weight.shape)
    data = ffn.serialize()
    assert data["@class"] == "EquivariantFFN"
    assert data["config"]["ffn_so3_grid"] is True
    restored = EquivariantFFN.deserialize(data)
    x = rng.normal(size=(5, 16, 1, 8))
    out = ffn.call(x)
    assert out.shape == x.shape
    assert np.max(np.abs(out)) > 1e-6
    np.testing.assert_allclose(restored.call(x), out, rtol=1e-12, atol=1e-12)
