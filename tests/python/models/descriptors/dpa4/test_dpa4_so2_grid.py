# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 ``SO2Convolution`` cross-mode grid products."""

from dataclasses import (
    replace,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
    EdgeCache,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Convolution as DPSO2Conv
from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
    WignerDCalculator,
    build_edge_quaternion,
)

NLOC = 5
NNEI = 4


def _build_conv(**overrides: object) -> tuple[DPSO2Conv, dict]:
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
    mod = DPSO2Conv(**kwargs)
    rng = np.random.default_rng(2060)
    data = mod.serialize()
    for key, arr in data["@variables"].items():
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.floating):
            data["@variables"][key] = arr + (0.1 * rng.normal(size=arr.shape)).astype(
                arr.dtype
            )
    return DPSO2Conv.deserialize(data), kwargs


def _build_edge_data(
    rng: np.random.Generator,
    *,
    lmax: int,
    channels: int,
) -> tuple[EdgeCache, np.ndarray, np.ndarray]:
    """Build a padded dpmodel ``EdgeCache`` with three masked slots."""
    n_edge = NLOC * NNEI
    dim_full = (lmax + 1) ** 2
    src = np.array(
        [(i + 1 + k) % NLOC for i in range(NLOC) for k in range(NNEI)],
        dtype=np.int64,
    )
    dst = np.repeat(np.arange(NLOC, dtype=np.int64), NNEI)
    mask = np.ones(n_edge, dtype=np.float64)
    mask[[3, NNEI + 1, -1]] = 0.0

    edge_vec = rng.normal(size=(n_edge, 3))
    edge_vec /= np.linalg.norm(edge_vec, axis=-1, keepdims=True)
    quat = build_edge_quaternion(edge_vec)
    d_full, dt_full = WignerDCalculator(lmax, precision="float64").call(quat)
    edge_env = rng.uniform(0.2, 1.0, size=(n_edge, 1))
    deg = ((edge_env[:, 0] ** 2) * mask).reshape(NLOC, NNEI).sum(axis=1)
    inv_sqrt_deg = (1.0 / np.sqrt(deg + 1.0)).reshape(NLOC, 1, 1)
    radial = rng.normal(size=(n_edge, lmax + 1, channels))
    x = rng.normal(size=(NLOC, dim_full, channels))
    cache = EdgeCache(
        src=src,
        dst=dst,
        edge_type_feat=np.zeros((n_edge, channels), dtype=np.float64),
        edge_vec=edge_vec,
        edge_len=np.linalg.norm(edge_vec, axis=-1, keepdims=True),
        edge_rbf=np.zeros((n_edge, 1), dtype=np.float64),
        edge_env=edge_env,
        deg=deg,
        inv_sqrt_deg=inv_sqrt_deg,
        D_full=np.asarray(d_full),
        Dt_full=np.asarray(dt_full),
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
    rng = np.random.default_rng(2061)
    cache, radial, x = _build_edge_data(
        rng, lmax=kwargs["lmax"], channels=kwargs["channels"]
    )
    out = np.asarray(mod.call(x, cache, radial))
    assert out.shape == x.shape
    assert np.max(np.abs(out)) > 1e-6

    # Serialization round-trip preserves output identically.
    restored = DPSO2Conv.deserialize(mod.serialize())
    np.testing.assert_allclose(
        np.asarray(restored.call(x, cache, radial)), out, rtol=1e-12, atol=1e-14
    )

    # Perturbing radial features on masked slots must not change the output.
    radial_perturbed = radial.copy()
    radial_perturbed[cache.edge_mask < 0.5] = 999.0
    np.testing.assert_allclose(
        np.asarray(mod.call(x, cache, radial_perturbed)), out, rtol=1e-12, atol=1e-14
    )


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
    from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import (
        S2GridNet,
    )

    conv, _ = _build_conv(
        lmax=4, mmax=4, channels=1, s2_activation=True, lebedev_quadrature=False
    )
    record = conv.serialize()
    key = "non_linearities.0.projector.grid_size"
    if size is None:
        record["@variables"].pop(key)
    else:
        record["@variables"][key] = np.asarray(size)
    restored = DPSO2Conv.deserialize(record)
    expected_size = size or 12 * 14
    assert restored.serialize()["@variables"][key] == expected_size
    expected = S2GridNet(
        **EDGE_GRID,
        grid_resolution_list=[expected_size // 14, 14],
    )
    x = np.zeros((1, 1, 25, 2))
    x[0, 0, -1, :] = 1.0
    np.testing.assert_allclose(
        restored.non_linearities[0](x), expected(x), rtol=1e-12, atol=1e-14
    )


def test_state_dict_retains_the_edge_quadrature() -> None:
    """Loading a degree-four edge grid preserves its sampled product."""
    import torch

    from deepmd.execution.descriptors.dpa4_nn.grid_net import (
        S2GridNet,
    )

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


def _torch_edge_cache(cache: EdgeCache, dtype: Any) -> EdgeCache:
    """Convert a NumPy standalone ``EdgeCache`` to PyTorch tensors."""
    import torch

    return EdgeCache(
        src=torch.as_tensor(cache.src, dtype=torch.int64),
        dst=torch.as_tensor(cache.dst, dtype=torch.int64),
        edge_type_feat=torch.as_tensor(cache.edge_type_feat, dtype=dtype),
        edge_vec=torch.as_tensor(cache.edge_vec, dtype=dtype),
        edge_len=torch.as_tensor(cache.edge_len, dtype=dtype),
        edge_rbf=torch.as_tensor(cache.edge_rbf, dtype=dtype),
        edge_env=torch.as_tensor(cache.edge_env, dtype=dtype),
        deg=torch.as_tensor(cache.deg, dtype=dtype),
        inv_sqrt_deg=torch.as_tensor(cache.inv_sqrt_deg, dtype=dtype),
        D_full=torch.as_tensor(cache.D_full, dtype=dtype),
        Dt_full=torch.as_tensor(cache.Dt_full, dtype=dtype),
        edge_mask=None if cache.edge_mask is None else torch.as_tensor(cache.edge_mask),
    )


@pytest.mark.parametrize(("n_atten_head", "mlp_bias"), [(0, True), (1, False)])
def test_so2_explicit_mask_matches_folded_envelope(
    n_atten_head: int, mlp_bias: bool
) -> None:
    """Explicit masks act once on ``edge_env`` in both envelope and attention paths."""
    import torch

    from deepmd.execution.descriptors.dpa4_nn.so2 import SO2Convolution as TorchSO2Conv

    mod, kwargs = _build_conv(n_atten_head=n_atten_head, mlp_bias=mlp_bias)
    rng = np.random.default_rng(2061)
    cache, radial, x = _build_edge_data(
        rng, lmax=kwargs["lmax"], channels=kwargs["channels"]
    )
    folded = replace(
        cache,
        edge_mask=None,
        edge_env=cache.edge_env * cache.edge_mask[:, None],
    )
    bare = np.asarray(mod.call(x, cache, radial))
    folded_bare = np.asarray(mod.call(x, folded, radial))
    assert bare.shape == x.shape and np.isfinite(bare).all()
    np.testing.assert_allclose(bare, folded_bare, rtol=0.0, atol=0.0)

    perturbed = radial.copy()
    perturbed[cache.edge_mask < 0.5] += 1.0
    np.testing.assert_allclose(
        np.asarray(mod.call(x, cache, perturbed)), bare, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(mod.call(x, folded, perturbed)), folded_bare, rtol=0.0, atol=0.0
    )

    # PyTorch autograd matches the folded envelope and zeroes masked slot gradients.
    pt_conv = TorchSO2Conv.deserialize(mod.serialize()).eval()
    tc = _torch_edge_cache(cache, torch.float64)
    tc.edge_env.requires_grad_(True)
    raw_env = torch.tensor(cache.edge_env, dtype=torch.float64, requires_grad=True)
    tf = replace(
        _torch_edge_cache(folded, torch.float64),
        edge_env=raw_env
        * torch.as_tensor(cache.edge_mask[:, None], dtype=torch.float64),
    )
    tx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    tr = torch.tensor(radial, dtype=torch.float64, requires_grad=True)

    out_m = pt_conv(tx, tc, tr)
    torch.testing.assert_close(out_m, torch.as_tensor(bare), rtol=1e-12, atol=1e-14)
    g_x_m, g_r_m, g_e_m = torch.autograd.grad(
        out_m.square().sum(), (tx, tr, tc.edge_env)
    )
    out_f = pt_conv(tx, tf, tr)
    g_x_f, g_r_f, g_e_f = torch.autograd.grad(out_f.square().sum(), (tx, tr, raw_env))
    torch.testing.assert_close(out_m, out_f, rtol=0.0, atol=0.0)
    torch.testing.assert_close(g_x_m, g_x_f, rtol=0.0, atol=0.0)
    torch.testing.assert_close(g_r_m, g_r_f, rtol=0.0, atol=0.0)
    torch.testing.assert_close(g_e_m, g_e_f, rtol=0.0, atol=0.0)
    masked = cache.edge_mask < 0.5
    assert g_r_m[~masked].any() and g_e_m[~masked].any()
    assert not g_r_m[masked].any()
    assert not g_e_m[masked].any()
