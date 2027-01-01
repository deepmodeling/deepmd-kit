# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 ``SO2Convolution`` cross-mode grid products."""

from dataclasses import (
    replace,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
)
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    build_edge_quaternion,
)
from deepmd.execution.descriptors.dpa4_nn.grid_net import (
    S2GridNet,
)
from deepmd.execution.descriptors.dpa4_nn.so2 import (
    SO2Convolution,
)
from deepmd.execution.descriptors.dpa4_nn.wignerd import (
    WignerDCalculator,
)

from ....support.dpa4_parity import (
    perturb_parameters,
)

NLOC = 5
NNEI = 4


def _build_conv(**overrides: object) -> tuple[SO2Convolution, dict]:
    kwargs = {
        "lmax": 3,
        "mmax": 1,
        "kmax": 1,
        "channels": 4,
        "n_focus": 1,
        "focus_dim": 0,
        "focus_compete": True,
        "so2_norm": False,
        "mixing_layers": 2,
        "so2_attn_res": "none",
        "layer_scale": False,
        "n_atten_head": 1,
        "radial_so2_mode": "degree_channel",
        "radial_so2_rank": 1,
        "lebedev_quadrature": True,
        "activation_function": "silu",
        "mlp_bias": False,
        "eps": 1e-7,
        "precision": "float64",
        "seed": 17,
        "trainable": True,
    }
    kwargs.update(overrides)
    mod = SO2Convolution(**kwargs).cpu().eval()
    perturb_parameters(mod, seed=2060)
    return mod, kwargs


def _build_edge_data(
    *, lmax: int, channels: int
) -> tuple[EdgeCache, torch.Tensor, torch.Tensor]:
    """Build a padded edge cache with three masked slots."""
    rng = torch.Generator().manual_seed(2061)
    n_edge = NLOC * NNEI
    dst = torch.arange(NLOC).repeat_interleave(NNEI)
    src = (dst + torch.arange(1, NNEI + 1).repeat(NLOC)) % NLOC
    mask = torch.ones(n_edge, dtype=torch.bool)
    mask[[3, NNEI + 1, -1]] = False
    edge_vec = torch.randn(n_edge, 3, generator=rng, dtype=torch.float64)
    edge_vec = torch.nn.functional.normalize(edge_vec)
    quat = build_edge_quaternion(edge_vec)
    d_full, dt_full = WignerDCalculator(lmax, precision="float64").cpu()(quat)
    edge_env = edge_vec.new_empty(n_edge, 1).uniform_(0.2, 1.0, generator=rng)
    deg = (edge_env[:, 0].square() * mask).reshape(NLOC, NNEI).sum(dim=1)
    radial = edge_vec.new_empty(n_edge, lmax + 1, channels).normal_(generator=rng)
    x = edge_vec.new_empty(NLOC, (lmax + 1) ** 2, channels).normal_(generator=rng)
    cache = EdgeCache(
        src=src,
        dst=dst,
        edge_type_feat=edge_vec.new_zeros(n_edge, channels),
        edge_vec=edge_vec,
        edge_len=torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True),
        edge_rbf=edge_vec.new_zeros(n_edge, 1),
        edge_env=edge_env,
        deg=deg,
        inv_sqrt_deg=(deg + 1.0).rsqrt().reshape(NLOC, 1, 1),
        D_full=d_full,
        Dt_full=dt_full,
        edge_mask=mask,
    )
    return cache, radial, x


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"node_wise_s2": True}, id="node-s2"),
        pytest.param(
            {"node_wise_so3": True, "lebedev_quadrature": False},
            id="node-so3",
        ),
        pytest.param({"message_node_s2": True}, id="msg-s2"),
        pytest.param(
            {
                "message_node_so3": True,
                "lebedev_quadrature": False,
            },
            id="msg-so3",
        ),
        pytest.param(
            {
                "node_wise_so3": True,
                "message_node_so3": True,
                "n_focus": 2,
                "mixing_layers": 3,
                "lebedev_quadrature": False,
            },
            id="both-so3",
        ),
        pytest.param(
            {
                "message_node_so3": True,
                "message_node_grid_mlp": True,
                "lebedev_quadrature": False,
            },
            id="grid-mlp",
        ),
        pytest.param(
            {
                "message_node_so3": True,
                "message_node_grid_branch": 2,
                "lebedev_quadrature": False,
            },
            id="grid-branch",
        ),
    ],
)
def test_so2_cross_grid_roundtrip_and_masked_inertness(overrides: dict) -> None:
    """Cross-grid SO2 convolutions round-trip exactly and ignore masked edges."""
    mod, kwargs = _build_conv(**overrides)
    cache, radial, x = _build_edge_data(
        lmax=kwargs["lmax"], channels=kwargs["channels"]
    )
    out = mod(x, cache, radial)
    assert out.shape == x.shape
    assert out.abs().max() > 1e-6
    restored = SO2Convolution.deserialize(mod.serialize()).cpu().eval()
    torch.testing.assert_close(restored(x, cache, radial), out, rtol=1e-12, atol=1e-14)
    perturbed = radial.clone()
    perturbed[~cache.edge_mask] = 999.0
    torch.testing.assert_close(mod(x, cache, perturbed), out, rtol=1e-12, atol=1e-14)


EDGE_GRID = {
    "lmax": 4,
    "mmax": 4,
    "channels": 1,
    "coefficient_layout": "m_major",
    "layout": "fndc",
    "mode": "self",
    "op_type": "glu",
    "precision": "float64",
    "trainable": False,
    "seed": 33,
}


@pytest.mark.parametrize("size", [None, 12 * 14, 14 * 14])
def test_flat_record_retains_the_edge_quadrature(size: int | None) -> None:
    """An unlabelled order-four edge grid uses twelve azimuths."""
    conv, _ = _build_conv(
        lmax=4, mmax=4, channels=1, s2_activation=True, lebedev_quadrature=False
    )
    record = conv.serialize()
    key = "non_linearities.0.projector.grid_size"
    if size is None:
        record["@variables"].pop(key)
    else:
        record["@variables"][key] = np.asarray(size)
    restored = SO2Convolution.deserialize(record).cpu().eval()
    expected_size = size or 12 * 14
    assert restored.serialize()["@variables"][key] == expected_size
    expected = S2GridNet(
        **EDGE_GRID,
        grid_resolution_list=[expected_size // 14, 14],
    )
    x = torch.zeros(1, 1, 25, 2, dtype=torch.float64)
    x[0, 0, -1, :] = 1.0
    torch.testing.assert_close(
        restored.non_linearities[0](x), expected.cpu()(x), rtol=1e-12, atol=1e-14
    )


def test_state_dict_retains_the_edge_quadrature() -> None:
    """Loading a degree-four edge grid preserves its sampled product."""
    grid = S2GridNet(**EDGE_GRID).cpu().eval()
    sampled = S2GridNet(**EDGE_GRID, grid_resolution_list=[12, 14]).cpu().eval()
    x = torch.zeros(1, 1, 25, 2, dtype=torch.float64)
    x[0, 0, -1, :] = 1.0
    x.requires_grad_()
    expected = sampled(x)
    assert (expected - grid(x)).abs().max() > 1e-3
    with torch.inference_mode():
        grid.load_state_dict(sampled.state_dict())
    assert not grid.projector.training
    actual = grid(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x)
    )
    grid.load_state_dict(sampled.state_dict())


@pytest.mark.parametrize(("n_atten_head", "mlp_bias"), [(0, True), (1, False)])
def test_so2_explicit_mask_matches_folded_envelope(
    n_atten_head: int, mlp_bias: bool
) -> None:
    """Explicit masks act once on the envelope in both aggregation paths."""
    mod, kwargs = _build_conv(n_atten_head=n_atten_head, mlp_bias=mlp_bias)
    cache, radial, x = _build_edge_data(
        lmax=kwargs["lmax"], channels=kwargs["channels"]
    )
    x.requires_grad_()
    radial.requires_grad_()
    cache.edge_env.requires_grad_()
    folded = replace(
        cache, edge_mask=None, edge_env=cache.edge_env * cache.edge_mask[:, None]
    )
    outputs = []
    gradients = []
    masked = ~cache.edge_mask
    perturbed = radial.detach().clone()
    perturbed[masked] += 1.0
    for edges in (cache, folded):
        output = mod(x, edges, radial)
        assert output.shape == x.shape and torch.isfinite(output).all()
        assert torch.equal(mod(x, edges, perturbed), output)
        outputs.append(output)
        gradients.append(
            torch.autograd.grad(output.square().sum(), (x, radial, cache.edge_env))
        )
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0.0, atol=0.0)
    for grad in gradients[0][1:]:
        assert grad[~masked].any()
        assert not grad[masked].any()
