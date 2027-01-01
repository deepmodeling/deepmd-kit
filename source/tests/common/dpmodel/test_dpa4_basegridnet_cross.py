# SPDX-License-Identifier: LGPL-3.0-or-later
"""Equivariance, layout, and serialization tests for the generalized DPA4 ``BaseGridNet``."""

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import S2GridNet as DPS2GridNet


def _grid_op_param_names(op_type: str) -> tuple[str, ...]:
    return {
        "glu": (),
        "mlp": ("left_proj", "right_proj", "out_proj"),
        "branch": ("left_proj", "right_proj", "router", "out_proj"),
    }[op_type]


def _build_net(
    *,
    mode: str,
    op_type: str,
    layout: str,
    residual_scale_init: float | None = None,
    lmax: int = 2,
    channels: int = 4,
    n_focus: int = 1,
    grid_branches: int = 1,
    mlp_bias: bool = False,
    grid_resolution_list: list[int] | None = None,
    seed: int = 7,
) -> DPS2GridNet:
    """Build a dpmodel ``S2GridNet`` with deterministically perturbed weights."""
    dp_net = DPS2GridNet(
        lmax=lmax,
        channels=channels,
        n_focus=n_focus,
        mode=mode,
        op_type=op_type,
        layout=layout,
        grid_resolution_list=grid_resolution_list,
        coefficient_layout="packed",
        grid_method="lebedev",
        grid_branches=grid_branches,
        residual_scale_init=residual_scale_init,
        mlp_bias=mlp_bias,
        precision="float64",
        trainable=True,
        seed=seed,
    )
    rng = np.random.default_rng(2100)
    dp_net.scalar_gate.weight = dp_net.scalar_gate.weight + 0.1 * rng.normal(
        size=dp_net.scalar_gate.weight.shape
    )
    if mlp_bias and dp_net.scalar_gate.bias is not None:
        dp_net.scalar_gate.bias = dp_net.scalar_gate.bias + 0.1 * rng.normal(
            size=dp_net.scalar_gate.bias.shape
        )
    for name in _grid_op_param_names(op_type):
        proj = getattr(dp_net.grid_op, name)
        proj.weight = proj.weight + 0.1 * rng.normal(size=proj.weight.shape)
    if residual_scale_init is not None:
        dp_net.residual_scale = dp_net.residual_scale + 0.1 * rng.normal(
            size=dp_net.residual_scale.shape
        )
    return dp_net


def _make_inputs(
    *,
    mode: str,
    layout: str,
    n_batch: int,
    lmax: int,
    n_focus: int,
    channels: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build (query, context) for the given mode/layout; context None for self."""
    coeff_dim = (lmax + 1) ** 2
    if mode == "self":
        if layout == "nfdc":
            query = rng.normal(size=(n_batch, n_focus, coeff_dim, 2 * channels))
        else:
            query = rng.normal(size=(n_batch, coeff_dim, n_focus, 2 * channels))
        return query, None
    if layout == "flat":
        query = rng.normal(size=(n_batch, coeff_dim, n_focus * channels))
        context = rng.normal(size=(n_batch, coeff_dim, n_focus * channels))
    elif layout == "nfdc":
        query = rng.normal(size=(n_batch, n_focus, coeff_dim, channels))
        context = rng.normal(size=(n_batch, n_focus, coeff_dim, channels))
    else:
        query = rng.normal(size=(n_batch, coeff_dim, n_focus, channels))
        context = rng.normal(size=(n_batch, coeff_dim, n_focus, channels))
    return query, context


@pytest.mark.parametrize("op_type", ["glu", "mlp", "branch"])  # grid operation
@pytest.mark.parametrize("layout", ["ndfc", "flat"])  # coefficient tensor layout
def test_s2_cross_equivariance(op_type: str, layout: str) -> None:
    """net(rot(q), rot(c)) == rot(net(q, c)) for a shared SO(3) rotation."""
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
    )

    lmax, n_focus, n_batch, channels = 2, 2, 4, 4
    dp_net = _build_net(
        mode="cross",
        op_type=op_type,
        layout=layout,
        lmax=lmax,
        n_focus=n_focus,
        channels=channels,
    )
    rng = np.random.default_rng(33)
    query, context = _make_inputs(
        mode="cross",
        layout=layout,
        n_batch=n_batch,
        lmax=lmax,
        n_focus=n_focus,
        channels=channels,
        rng=rng,
    )
    quat = rng.normal(size=(n_batch, 4))
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    d_matrix = np.asarray(WignerDCalculator(lmax, precision="float64")(quat)[0])

    def rotate(arr: np.ndarray) -> np.ndarray:
        if layout == "flat":
            return np.einsum("nij,njc->nic", d_matrix, arr)
        return np.einsum("nij,njfc->nifc", d_matrix, arr)

    y_rot_in = np.asarray(dp_net.call(rotate(query), rotate(context)))
    y_then_rot = rotate(np.asarray(dp_net.call(query, context)))
    assert y_rot_in.shape == query.shape
    np.testing.assert_allclose(y_rot_in, y_then_rot, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("residual_scale_init", [None, 0.5])  # residual scale init
def test_residual_scale_roundtrip(residual_scale_init: float | None) -> None:
    """Serialize -> deserialize keeps residual_scale and the forward output."""
    lmax, n_focus, n_batch = 2, 2, 5
    dp_net = _build_net(
        mode="cross",
        op_type="glu",
        layout="ndfc",
        lmax=lmax,
        n_focus=n_focus,
        residual_scale_init=residual_scale_init,
    )
    rng = np.random.default_rng(55)
    query, context = _make_inputs(
        mode="cross",
        layout="ndfc",
        n_batch=n_batch,
        lmax=lmax,
        n_focus=n_focus,
        channels=dp_net.channels,
        rng=rng,
    )
    dp_out = np.asarray(dp_net.call(query, context))

    data = dp_net.serialize()
    assert data["config"]["residual_scale_init"] == residual_scale_init
    if residual_scale_init is None:
        assert "residual_scale" not in data["@variables"]
    else:
        assert "residual_scale" in data["@variables"]
    restored = DPS2GridNet.deserialize(data)
    if residual_scale_init is None:
        assert restored.residual_scale is None
    else:
        np.testing.assert_array_equal(restored.residual_scale, dp_net.residual_scale)
    np.testing.assert_allclose(
        np.asarray(restored.call(query, context)), dp_out, rtol=1e-12, atol=1e-12
    )


def test_torch_namespace() -> None:
    """cross-mode S2GridNet.call on torch.from_numpy input matches numpy result."""
    import torch

    lmax, n_focus, n_batch, channels = 2, 2, 5, 4
    dp_net = _build_net(
        mode="cross",
        op_type="mlp",
        layout="ndfc",
        lmax=lmax,
        n_focus=n_focus,
        channels=channels,
        residual_scale_init=0.7,
    )
    rng = np.random.default_rng(66)
    query, context = _make_inputs(
        mode="cross",
        layout="ndfc",
        n_batch=n_batch,
        lmax=lmax,
        n_focus=n_focus,
        channels=channels,
        rng=rng,
    )
    np_out = np.asarray(dp_net.call(query, context))
    torch_out = dp_net.call(torch.from_numpy(query), torch.from_numpy(context))
    assert array_api_compat.is_torch_array(torch_out)
    np.testing.assert_allclose(
        np_out, torch_out.detach().cpu().numpy(), rtol=1e-12, atol=1e-12
    )
