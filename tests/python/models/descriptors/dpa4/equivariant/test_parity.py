# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inversion symmetry of the DPA4 building blocks with natural parity."""

from __future__ import (
    annotations,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
    SO2Linear,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    S2GridNet,
    SO3GridNet,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    nio_model_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.support.numerics.derivatives import (
    check_inversion,
)


def _second_order(
    outputs: tuple[torch.Tensor, ...], leaves: tuple[torch.Tensor, ...]
) -> list[tuple[torch.Tensor, ...]]:
    """First and second derivatives of ``sum(output**2)`` for each output."""
    result = []
    for output in outputs:
        first = torch.autograd.grad(output.square().sum(), leaves, create_graph=True)
        second = torch.autograd.grad(sum(item.square().sum() for item in first), leaves)
        result.append((*first, *second))
    return result


@pytest.mark.parametrize("parity,mmax", [(False, 3), (True, 1), (True, 3)])
def test_so2_local_mirror(parity: bool, mmax: int) -> None:
    """Natural-parity local maps commute with the reflection through the edge."""
    layer = SO2Linear(
        lmax=3,
        mmax=mmax,
        parity=parity,
        in_channels=4,
        out_channels=5,
        n_focus=2,
        precision="float64",
        mlp_bias=True,
        seed=31,
        trainable=True,
    ).cpu()
    mirror = [1] * 4
    for m in range(1, mmax + 1):
        # Each order stores its negative-m rows before its positive-m rows.
        mirror.extend([-((-1) ** m)] * (4 - m))
        mirror.extend([(-1) ** m] * (4 - m))
    sign = np.asarray(mirror, dtype=np.float64)[None, None, :, None]
    x = np.random.default_rng(37).normal(size=(2, 7, layer.reduced_dim, 4))
    reflected = layer(torch.from_numpy(x * sign))
    expected = layer(torch.from_numpy(x)) * torch.from_numpy(sign)
    if parity:
        torch.testing.assert_close(reflected, expected, atol=1e-13, rtol=1e-13)
    else:
        assert (reflected - expected).abs().max() > 1e-5
    restored = SO2Linear.deserialize(layer.serialize()).cpu()
    torch.testing.assert_close(
        restored(torch.from_numpy(x * sign)), reflected, atol=1e-13, rtol=1e-13
    )


@pytest.mark.parametrize(
    "lmax,mmax,edges", [(0, 0, 5), (2, 1, 5), (3, 3, 5), (3, 3, 0)]
)
def test_parity_linear_matches_explicit_zero_blocks(
    lmax: int, mmax: int, edges: int
) -> None:
    """Shared order weights match the dense map through second derivatives."""
    module = SO2Linear(
        lmax=lmax,
        mmax=mmax,
        in_channels=2,
        out_channels=3,
        n_focus=2,
        parity=True,
        mlp_bias=True,
        seed=132,
        trainable=True,
        precision="float64",
    ).cpu()
    generator = torch.Generator().manual_seed(133)
    value = torch.randn(
        2,
        edges,
        module.reduced_dim,
        2,
        generator=generator,
        dtype=torch.float64,
        requires_grad=True,
    )
    weight = module._build_so2_weight()
    dense = torch.einsum(
        "fei,ifo->feo", value.reshape(2, edges, module.reduced_dim * 2), weight
    ).reshape(2, edges, module.reduced_dim, 3)
    bias = module.bias0.reshape(2, 1, 1, 3)
    expected = torch.cat([dense[:, :, :1] + bias, dense[:, :, 1:]], dim=2)
    actual = module(value)
    torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-14)
    leaves = (value, *module.parameters())
    want, got = _second_order((expected, actual), leaves)
    for left, right in zip(got, want, strict=True):
        torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize(
    ("op_type", "mode", "grid", "kmax"),
    [
        ("glu", "self", "so3", 0),
        ("glu", "cross", "so3", 2),
        ("mlp", "self", "so3", 1),
        ("mlp", "cross", "so3", 0),
        ("branch", "self", "so3", 2),
        ("branch", "cross", "so3", 1),
        ("glu", "cross", "s2", 0),
        ("mlp", "self", "s2", 0),
        ("branch", "cross", "s2", 0),
    ],
)
def test_grid_inversion_projection_matches_group_average(
    op_type: str, mode: str, grid: str, kmax: int
) -> None:
    """The parity product matches the group average through second derivatives."""
    GridNet = S2GridNet if grid == "s2" else SO3GridNet
    projection = {"grid_resolution_list": [7, 8]} if grid == "s2" else {"kmax": kmax}
    kwargs = dict(
        lmax=2,
        mmax=1,
        channels=2,
        n_focus=2,
        mode=mode,
        op_type=op_type,
        layout="ndfc",
        coefficient_layout="m_major",
        grid_branches=2,
        mlp_bias=True,
        residual_scale_init=0.7,
        trainable=True,
        seed=162,
        precision="float64",
        **projection,
    )
    unrestricted = GridNet(**kwargs, parity=False).cpu()
    projected = GridNet(**kwargs, parity=True).cpu()
    projected.load_state_dict(unrestricted.state_dict(), strict=True)
    generator = torch.Generator().manual_seed(163)
    inputs = [
        torch.randn(
            2,
            7,
            2,
            unrestricted.query_channels,
            dtype=torch.float64,
            generator=generator,
        )
    ]
    if mode == "cross":
        inputs.append(
            torch.randn(
                2,
                7,
                2,
                unrestricted.context_channels,
                dtype=torch.float64,
                generator=generator,
            )
        )
    degree = torch.tensor([0, 1, 2, 1, 2, 1, 2])
    sign = (1 - 2 * (degree % 2))[None, :, None, None]
    results = []
    for net, average in ((unrestricted, True), (projected, False)):
        values = [value.clone().requires_grad_() for value in inputs]
        output = net(*values)
        if average:
            output = 0.5 * (output + sign * net(*(value * sign for value in values)))
        derivatives = torch.autograd.grad(
            output.square().sum(), values, create_graph=True
        )
        loss = output.sum() + sum(value.square().sum() for value in derivatives)
        gradients = torch.autograd.grad(
            loss, tuple(net.parameters()), allow_unused=True
        )
        results.append(((output,), derivatives, gradients))
    for expected, actual in zip(*results, strict=True):
        for left, right in zip(expected, actual, strict=True):
            if left is None:
                assert right is None
            else:
                torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_ci),
        pytest.param(
            "cuda",
            marks=(
                pytest.mark.cuda_ci,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is required"
                ),
            ),
        ),
    ],
)
def test_grid_inversion_projection_uses_loaded_quadrature(device: str) -> None:
    """Checkpoint quadratures govern parity products across precision changes."""
    kwargs = {
        "lmax": 2,
        "kmax": 1,
        "channels": 2,
        "n_focus": 1,
        "mode": "cross",
        "op_type": "glu",
        "layout": "ndfc",
        "trainable": False,
        "seed": 165,
    }
    source = SO3GridNet(**kwargs, precision="float32").cpu()
    reference = SO3GridNet(**kwargs, precision="float64").to(device)
    projected = SO3GridNet(**kwargs, precision="float64", parity=True).to(device)
    for net in (reference, projected):
        net.load_state_dict(source.state_dict(), strict=True)
    generator = torch.Generator(device=device).manual_seed(166)
    query, context = (
        torch.randn(2, 9, 1, 2, dtype=torch.float64, device=device, generator=generator)
        for _ in range(2)
    )
    degree = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2], device=device)
    sign = (1 - 2 * (degree % 2))[None, :, None, None]
    expected = 0.5 * (
        reference(query, context) + sign * reference(sign * query, sign * context)
    )
    torch.testing.assert_close(
        projected(query, context), expected, atol=2e-12, rtol=2e-12
    )


@pytest.mark.parametrize("op_type", ["glu", "mlp", "branch"])  # grid operator
def test_inversion_projection_retains_one_quadrature(op_type: str) -> None:
    """Quadratic parity products keep the original grid and empty batches."""
    module = SO3GridNet(
        lmax=2,
        kmax=1,
        channels=2,
        n_focus=2,
        mode="self",
        op_type=op_type,
        grid_branches=2,
        layout="ndfc",
        parity=True,
        trainable=True,
        precision="float64",
    ).cpu()
    assert module._grid_size == module.projector.grid_size
    query = torch.empty(0, 9, 2, module.query_channels, dtype=torch.float64)
    assert module(query).shape == (0, 9, 2, 6)


@pytest.mark.parametrize(
    "op_type,mode", [("glu", "self"), ("mlp", "cross"), ("branch", "cross")]
)
def test_parity_scalar_on_nonclosed_sphere_grid(op_type: str, mode: str) -> None:
    """Scalar-only synthesis keeps the even part on nonclosed sphere grids."""
    kwargs = {
        "lmax": 2,
        "channels": 2,
        "n_focus": 2,
        "mode": mode,
        "op_type": op_type,
        "grid_branches": 2,
        "grid_method": "e3nn",
        "grid_resolution_list": [7, 8],
        "layout": "ndfc",
        "trainable": True,
        "seed": 141,
        "precision": "float64",
    }
    reference = S2GridNet(**kwargs).cpu()
    projected = S2GridNet(**kwargs, parity=True).cpu()
    projected.load_state_dict(reference.state_dict())
    generator = torch.Generator().manual_seed(142)
    query = torch.randn(
        2,
        9,
        2,
        projected.query_channels,
        dtype=torch.float64,
        generator=generator,
        requires_grad=True,
    )
    context = (
        torch.randn(
            2,
            9,
            2,
            projected.context_channels,
            dtype=torch.float64,
            generator=generator,
            requires_grad=True,
        )
        if mode == "cross"
        else None
    )
    sign = torch.tensor([1, -1, -1, -1, 1, 1, 1, 1, 1], dtype=torch.float64)[
        None, :, None, None
    ]
    reflected_context = context * sign if context is not None else None
    expected = 0.5 * (
        reference.call_scalar(query, context)
        + reference.call_scalar(query * sign, reflected_context)
    )
    actual = projected.call_scalar(query, context)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(
        actual, projected(query, context)[:, :1], atol=2e-12, rtol=2e-12
    )
    leaves = (query, context) if context is not None else (query,)
    want, got = _second_order((expected, actual), leaves)
    for left, right in zip(got, want, strict=True):
        torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("lmax,n_layers", [(1, 0), (2, 2)])
def test_cartesian_edge_preserves_inversion(lmax: int, n_layers: int) -> None:
    """The parity edge Cartesian tensor product commutes with spatial inversion."""
    from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
        EdgeCartesianTensorProduct,
    )

    edge = EdgeCartesianTensorProduct(
        lmax=lmax,
        focus_dim=2,
        n_focus=1,
        n_layers=n_layers,
        activation_function="silu",
        mlp_bias=False,
        eps=1e-7,
        seed=7,
        trainable=True,
        parity=True,
        precision="float64",
    )
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(4, (lmax + 1) ** 2, 2, dtype=torch.float64, generator=rng)
    direction = torch.randn(4, 3, dtype=x.dtype, generator=rng)
    radial = torch.randn(4, lmax + 1, 2, dtype=x.dtype, generator=rng)
    signs = torch.cat(
        [x.new_full((2 * degree + 1,), (-1.0) ** degree) for degree in range(lmax + 1)]
    )[None, :, None]
    edge.cpu()
    reference = edge(x, direction, radial)
    reflected = edge(x * signs, -direction, radial)
    torch.testing.assert_close(reflected, reference * signs, atol=1e-12, rtol=1e-12)


def test_e3nn_grid_requires_even_polar_resolution() -> None:
    """An e3nn sphere grid rejects an odd polar resolution and accepts an even one."""
    from deepmd.dpmodel.descriptor.dpa4.grid.network import (
        S2GridProjector,
    )

    with pytest.raises(ValueError, match="even polar resolution"):
        S2GridProjector(
            lmax=2, mmax=2, grid_resolution_list=[8, 7], precision="float64"
        )
    projector = S2GridProjector(
        lmax=2, mmax=2, grid_resolution_list=[7, 8], precision="float64"
    )
    assert projector.grid_resolution_list == [7, 8]


def test_plain_projector_load_preserves_archived_constants() -> None:
    """Ordinary checkpoints restore their stored geometric projection matrices."""
    from deepmd.dpmodel.descriptor.dpa4.grid.network import (
        S2GridProjector,
    )

    source = S2GridProjector(lmax=2, precision="float64", parity=False)
    state = source.state_dict()
    matrices = ("to_grid_mat", "from_grid_mat")
    for name in matrices:
        state[name] = state[name] * 1.00001
    restored = S2GridProjector(lmax=2, precision="float64", parity=False)
    restored.load_state_dict(state, strict=True)
    for name in matrices:
        torch.testing.assert_close(getattr(restored, name), state[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "use_env_seed": False,
            "s2_activation": [False, False],
            "glu_activation": False,
        },
        {"s2_activation": [True, True], "lebedev_quadrature": False},
        {"s2_activation": [True, True], "grid_mlp": True},
        {"s2_activation": [True, True], "grid_branch": [2, 2, 2]},
        {"node_wise_s2": True, "message_node_s2": True},
        {
            "node_wise_so3": True,
            "message_node_so3": True,
            "grid_mlp": True,
            "grid_branch": [0, 2, 0],
        },
        {"ffn_so3_grid": True, "kmax": 1, "grid_mlp": True},
        {"ffn_so3_grid": True, "kmax": 2, "grid_branch": [0, 0, 2]},
        {"so3_readout": "glu", "readout_layers": 2, "readout_norm": True},
        {"so3_readout": "mlp", "readout_layers": 2, "kmax": 2},
        {"edge_cartesian": True, "node_cartesian": "default:2"},
        {
            "n_focus": 2,
            "atten_f_mix": True,
            "atten_v_proj": True,
            "atten_o_proj": True,
            "n_atten_head": 2,
        },
        {"radial_so2_mode": "degree", "radial_so2_rank": 0},
        {
            "radial_so2_mode": "degree_channel",
            "radial_so2_rank": 0,
            "so2_attn_res": "dependent",
            "mixing_layers": 2,
        },
        {
            "full_attn_res": "dependent",
            "extra_node_l": 1,
            "l_schedule": [2, 1],
            "so3_readout": "mlp",
        },
        {"extra_node_l": 1, "l_schedule": [1, 2], "so3_readout": "mlp"},
        {"block_attn_res": "independent", "l_schedule": [2, 1]},
        {"n_blocks": 0, "extra_node_l": 1, "so3_readout": "mlp"},
    ],
)
def test_o3_spin_free_physical_symmetries(options: dict) -> None:
    """Every descriptor branch preserves inversion for nonzero trained weights."""
    config = {"type": "dpa4", **nio_model_config()}
    config["descriptor"].update(parity=True, channels=8, **options)
    model = build(config)
    model = model.to(device="cpu", dtype=torch.float64).eval()
    perturb_parameters(model, 517)
    coord, atype, _, _ = (torch.from_numpy(value) for value in four_atom_spin_inputs())
    check_inversion(
        forward_graph(model, coord, atype),
        forward_graph(model, -coord, atype),
        energy_tol=2e-10,
    )
