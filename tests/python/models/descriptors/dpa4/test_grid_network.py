# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spherical and rotation-grid networks on the same coefficient inputs."""

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
    GridNetLayout,
    GridNetMode,
    GridNetOp,
)
from deepmd.execution.descriptors.dpa4_nn.ffn import (
    EquivariantFFN,
)
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.execution.descriptors.dpa4_nn.wignerd import (
    WignerDCalculator,
)

from ....support.dpa4_parity import (
    perturb_parameters,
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
    perturb_parameters(net.cpu(), seed=2100)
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
    rng = torch.Generator().manual_seed(44)
    # Self products consume two sets of frame channels. Cross products
    # receive separate arrays and expand the frames inside the network.
    frames = 1 if kmax is None else 2 * kmax + 1
    width = 4 * frames if mode == "self" else 4
    shape = (4, 9, n_focus * width) if layout == "flat" else (4, 9, n_focus, width)
    if mode == "self":
        query = torch.randn(*shape[:-1], 2 * width, generator=rng, dtype=torch.float64)
        context = None
    else:
        query, context = torch.randn(2, *shape, generator=rng, dtype=torch.float64)
    quat = torch.randn(4, 4, generator=rng, dtype=torch.float64)
    rotation = WignerDCalculator(2, precision="float64").cpu()(
        torch.nn.functional.normalize(quat)
    )[0]

    def rotate(coefficients: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nij,nj...->ni...", rotation, coefficients)

    expected = net(query, context)
    rotated = net(rotate(query), None if context is None else rotate(context))
    assert expected.abs().max() > 1e-6
    assert rotated.shape == shape
    torch.testing.assert_close(rotated, rotate(expected), rtol=1e-10, atol=1e-10)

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

    restored = type(net).deserialize(data).cpu()
    if scale is None:
        assert restored.residual_scale is None
    else:
        assert torch.equal(restored.residual_scale, net.residual_scale)
    torch.testing.assert_close(
        restored(query, context), expected, rtol=1e-12, atol=1e-12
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
    ).cpu()
    # The product of two m=4 fields has orders 0 and 8, never 4.
    query = torch.zeros(1, 1, 25, 2, dtype=torch.float64)
    # The m-major order ends with the positive component of degree four.
    query[0, 0, -1] = 1.0
    result = net(query)
    assert abs(result[0, 0, -1, 0]) < 1e-14
    assert result.abs().max() > 1e-3


def test_cross_mixed_precision() -> None:
    """A float64 SO(3) network accepts float32 query and context arrays."""
    net = _network("cross", "glu", "ndfc", 1, 1, None)
    query, context = torch.randn(
        2, 3, 9, 1, 4, generator=torch.Generator().manual_seed(909), dtype=torch.float64
    )
    actual = net(query.float(), context.float())
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.double(), net(query, context), rtol=1e-4, atol=1e-4
    )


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
    ).cpu()
    assert isinstance(ffn.act, SO3GridNet)
    assert ffn.grid_n_frames == 3
    assert ffn.so3_linear_1.out_channels == 2 * 3 * 8
    assert ffn.so3_linear_2.in_channels == 3 * 8
    perturb_parameters(ffn.so3_linear_2, seed=2100)
    data = ffn.serialize()
    assert data["@class"] == "EquivariantFFN"
    assert data["config"]["ffn_so3_grid"] is True
    restored = EquivariantFFN.deserialize(data).cpu()
    x = torch.randn(
        5, 16, 1, 8, generator=torch.Generator().manual_seed(2101), dtype=torch.float64
    )
    out = ffn(x)
    assert out.shape == x.shape
    assert out.abs().max() > 1e-6
    torch.testing.assert_close(restored(x), out, rtol=1e-12, atol=1e-12)
