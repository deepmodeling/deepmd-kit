# SPDX-License-Identifier: LGPL-3.0-or-later
"""Equivariance, layout, and serialization tests for the DPA4 ``SO3GridNet``."""

import array_api_compat
import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa4_nn.grid_net import SO3GridNet as DPSO3GridNet


def _grid_op_param_names(op_type: str) -> tuple[str, ...]:
    return {
        "glu": (),
        "mlp": ("left_proj", "right_proj", "out_proj"),
        "branch": ("left_proj", "right_proj", "router", "out_proj"),
    }[op_type]


def _build_so3_net(
    *,
    mode: str,
    op_type: str,
    layout: str,
    lmax: int = 2,
    mmax: int | None = None,
    kmax: int = 1,
    channels: int = 4,
    n_focus: int = 1,
    grid_branches: int = 1,
    mlp_bias: bool = False,
    lebedev_precision: int | None = None,
    residual_scale_init: float | None = None,
    precision: str = "float64",
    seed: int = 7,
) -> DPSO3GridNet:
    """Build a dpmodel ``SO3GridNet`` with deterministically perturbed weights."""
    dp_net = DPSO3GridNet(
        lmax=lmax,
        mmax=mmax,
        kmax=kmax,
        channels=channels,
        n_focus=n_focus,
        mode=mode,
        op_type=op_type,
        layout=layout,
        lebedev_precision=lebedev_precision,
        coefficient_layout="packed",
        grid_branches=grid_branches,
        residual_scale_init=residual_scale_init,
        mlp_bias=mlp_bias,
        precision=precision,
        trainable=True,
        seed=seed,
    )
    rng = np.random.default_rng(2100)
    dtype = np.float64 if precision == "float64" else np.float32
    dp_net.scalar_gate.weight = dp_net.scalar_gate.weight + (
        0.1 * rng.normal(size=dp_net.scalar_gate.weight.shape)
    ).astype(dtype)
    if mlp_bias and dp_net.scalar_gate.bias is not None:
        dp_net.scalar_gate.bias = dp_net.scalar_gate.bias + (
            0.1 * rng.normal(size=dp_net.scalar_gate.bias.shape)
        ).astype(dtype)
    for name in _grid_op_param_names(op_type):
        proj = getattr(dp_net.grid_op, name)
        proj.weight = proj.weight + (0.1 * rng.normal(size=proj.weight.shape)).astype(
            dtype
        )
    if mode == "cross":
        for mixer in (dp_net.frame_expand, dp_net.frame_contract):
            mixer.weight = mixer.weight + (
                0.1 * rng.normal(size=mixer.weight.shape)
            ).astype(dtype)
    if residual_scale_init is not None:
        dp_net.residual_scale = dp_net.residual_scale + (
            0.1 * rng.normal(size=dp_net.residual_scale.shape)
        ).astype(dtype)
    return dp_net


def _make_so3_inputs(
    *,
    dp_net: DPSO3GridNet,
    mode: str,
    layout: str,
    n_batch: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build (query, context) for the given mode/layout; context None for self."""
    coeff_dim = dp_net.projector.coeff_dim // dp_net.n_frames
    n_focus = dp_net.n_focus
    if mode == "self":
        channels = dp_net.query_channels
        query = rng.normal(size=(n_batch, coeff_dim, n_focus, channels))
        return query, None
    channels = dp_net.context_channels
    if layout == "flat":
        query = rng.normal(size=(n_batch, coeff_dim, n_focus * channels))
        context = rng.normal(size=(n_batch, coeff_dim, n_focus * channels))
    else:
        query = rng.normal(size=(n_batch, coeff_dim, n_focus, channels))
        context = rng.normal(size=(n_batch, coeff_dim, n_focus, channels))
    return query, context


@pytest.mark.parametrize(
    ("mode", "op_type", "layout", "kmax", "n_focus"),
    [
        ("self", "glu", "ndfc", 1, 1),
        ("self", "mlp", "ndfc", 2, 2),
        ("self", "branch", "ndfc", 2, 1),
        ("cross", "glu", "flat", 1, 2),
        ("cross", "mlp", "ndfc", 2, 2),
        ("cross", "branch", "flat", 2, 2),
    ],
)
def test_rotation_and_restoration(
    mode: str, op_type: str, layout: str, kmax: int, n_focus: int
) -> None:
    """Each grid map commutes with a shared rotation of the query and context."""
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        WignerDCalculator,
    )

    lmax, n_batch = 2, 4
    dp_net = _build_so3_net(
        mode=mode,
        op_type=op_type,
        layout=layout,
        lmax=lmax,
        kmax=kmax,
        n_focus=n_focus,
        grid_branches=2,
        residual_scale_init=0.5,
    )
    rng = np.random.default_rng(44)
    query, context = _make_so3_inputs(
        dp_net=dp_net, mode=mode, layout=layout, n_batch=n_batch, rng=rng
    )
    quat = rng.normal(size=(n_batch, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    rotation = np.asarray(WignerDCalculator(lmax, precision="float64")(quat)[0])

    def rotate(coefficients: np.ndarray) -> np.ndarray:
        return np.einsum("nij,nj...->ni...", rotation, coefficients)

    dp_out = np.asarray(dp_net.call(query, context))
    rotated = dp_net.call(rotate(query), None if context is None else rotate(context))
    # Self products pair two channel groups, while cross products have
    # separate query and context arrays of the same width.
    width = query.shape[-1] // 2 if mode == "self" else query.shape[-1]
    assert rotated.shape == (*query.shape[:-1], width)
    np.testing.assert_allclose(rotated, rotate(dp_out), rtol=1e-10, atol=1e-10)

    data = dp_net.serialize()
    assert data["@version"] == 1
    assert data["@class"] == "SO3GridNet"
    assert data["config"]["kmax"] == kmax
    assert "residual_scale" in data["@variables"]
    if mode == "cross":
        assert "frame_expand.weight" in data["@variables"]
        assert "frame_contract.weight" in data["@variables"]
    else:
        assert "frame_expand.weight" not in data["@variables"]

    restored = DPSO3GridNet.deserialize(data)
    np.testing.assert_array_equal(restored.residual_scale, dp_net.residual_scale)
    np.testing.assert_allclose(
        np.asarray(restored.call(query, context)), dp_out, rtol=1e-12, atol=1e-12
    )


def test_torch_namespace() -> None:
    """cross-mode SO3GridNet.call on torch.from_numpy input matches numpy."""
    import torch

    lmax, n_focus, n_batch, kmax = 2, 2, 5, 2
    dp_net = _build_so3_net(
        mode="cross",
        op_type="mlp",
        layout="ndfc",
        lmax=lmax,
        kmax=kmax,
        n_focus=n_focus,
        residual_scale_init=0.7,
    )
    rng = np.random.default_rng(77)
    query, context = _make_so3_inputs(
        dp_net=dp_net, mode="cross", layout="ndfc", n_batch=n_batch, rng=rng
    )
    np_out = np.asarray(dp_net.call(query, context))
    torch_out = dp_net.call(torch.from_numpy(query), torch.from_numpy(context))
    assert array_api_compat.is_torch_array(torch_out)
    np.testing.assert_allclose(
        np_out, torch_out.detach().cpu().numpy(), rtol=1e-12, atol=1e-12
    )


def test_so3_cross_mixed_precision_runs() -> None:
    """fp32 inputs through an fp64 SO3GridNet cross net run cleanly."""
    dp_net = _build_so3_net(
        mode="cross", op_type="glu", layout="ndfc", precision="float64"
    )
    rng = np.random.default_rng(909)
    query, context = _make_so3_inputs(
        dp_net=dp_net, mode="cross", layout="ndfc", n_batch=3, rng=rng
    )
    out32 = np.asarray(
        dp_net.call(query.astype(np.float32), context.astype(np.float32))
    )
    out64 = np.asarray(dp_net.call(query, context))
    assert np.all(np.isfinite(out32))
    np.testing.assert_allclose(out32, out64, rtol=1e-4, atol=1e-4)
