# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for the DPA4 ``SO2Convolution`` cross-mode grid products."""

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


def _build_conv(seed: int = 17, **overrides) -> tuple[DPSO2Conv, dict]:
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
        "seed": seed,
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
    masked: bool = True,
) -> tuple[EdgeCache, np.ndarray, np.ndarray]:
    """Build a padded dpmodel ``EdgeCache`` with optional masked slots."""
    n_edge = NLOC * NNEI
    dim_full = (lmax + 1) ** 2
    src = np.array(
        [(i + 1 + k) % NLOC for i in range(NLOC) for k in range(NNEI)],
        dtype=np.int64,
    )
    dst = np.repeat(np.arange(NLOC, dtype=np.int64), NNEI)
    mask = np.ones(n_edge, dtype=np.float64)
    if masked:
        mask[3] = 0.0
        mask[NNEI + 1] = 0.0
        mask[-1] = 0.0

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
        pytest.param({"node_wise_s2": True, "lebedev_quadrature": True}, id="node-s2"),
        pytest.param(
            {"node_wise_so3": True, "lmax": 3, "mmax": 1, "lebedev_quadrature": False},
            id="node-so3",
        ),
        pytest.param(
            {"message_node_s2": True, "lebedev_quadrature": True}, id="msg-s2"
        ),
        pytest.param(
            {
                "message_node_so3": True,
                "lmax": 3,
                "mmax": 1,
                "lebedev_quadrature": False,
            },
            id="msg-so3",
        ),
        pytest.param(
            {
                "node_wise_so3": True,
                "message_node_so3": True,
                "lmax": 3,
                "mmax": 1,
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
                "lmax": 3,
                "mmax": 1,
                "lebedev_quadrature": False,
            },
            id="grid-mlp",
        ),
        pytest.param(
            {
                "message_node_so3": True,
                "message_node_grid_branch": 2,
                "lmax": 3,
                "mmax": 1,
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
        rng, lmax=kwargs["lmax"], channels=kwargs["channels"], masked=True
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


def test_so2_no_grid_leaves_products_none() -> None:
    """With all grid flags disabled, no cross-grid submodules are created."""
    mod, kwargs = _build_conv()
    assert mod.node_wise_grid_product is None
    assert mod.message_node_grid_product is None
    cache, radial, x = _build_edge_data(
        np.random.default_rng(2062), lmax=kwargs["lmax"], channels=kwargs["channels"]
    )
    out = np.asarray(mod.call(x, cache, radial))
    assert out.shape == x.shape and np.all(np.isfinite(out))
