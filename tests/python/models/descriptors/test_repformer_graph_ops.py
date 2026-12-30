# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare Repformer attention, reductions and derivatives against explicit slots."""

from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.message_passing import (
    _cal_hg,
    _make_nei_g1,
    symmetrization_op,
)
from deepmd.dpmodel.descriptor.repformers import (
    Atten2EquiVarApply,
    Atten2Map,
    Atten2MultiHeadApply,
    LocalAtten,
    RepformerLayer,
    _cal_hg_graph,
    _SmoothAttention,
    symmetrization_op_graph,
)
from deepmd.dpmodel.neighbor.graph import (
    center_edge_pairs,
)

NF, NLOC, NNEI, NG = 2, 5, 7, 6


def _mk(seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(NF, NLOC, NNEI, NG))
    h = rng.normal(size=(NF, NLOC, NNEI, 3))
    mask = rng.random((NF, NLOC, NNEI)) > 0.3
    sw = rng.random((NF, NLOC, NNEI)) * mask
    n_total = NF * NLOC
    dst = np.repeat(np.arange(n_total, dtype=np.int64), NNEI)
    return g, h, mask, sw, n_total, dst


def _torch_inputs(*arrays: np.ndarray) -> tuple[Any, ...]:
    torch = pytest.importorskip("torch")
    return tuple(torch.from_numpy(array) for array in arrays)


@pytest.mark.parametrize(
    ("smooth", "use_sqrt_nnei", "tensor"),
    [
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (False, False, False),
        pytest.param(True, True, True, id="torch"),
    ],
)
def test_cal_hg_graph_parity(smooth: bool, use_sqrt_nnei: bool, tensor: bool) -> None:
    g, h, mask, sw, n_total, dst = _mk()
    options = {"smooth": smooth, "use_sqrt_nnei": use_sqrt_nnei}
    ref = _cal_hg(g, h, mask, sw, **options)
    inputs = (g.reshape(-1, NG), h.reshape(-1, 3), mask.ravel(), sw.ravel(), dst)
    if tensor:
        inputs = _torch_inputs(*inputs)
    got = _cal_hg_graph(*inputs, n_total, NNEI, **options)
    np.testing.assert_allclose(got, ref.reshape(n_total, 3, NG), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("axis_neuron", [2, 4])
def test_symmetrization_op_graph_parity(axis_neuron):
    g, h, mask, sw, n_total, dst = _mk(1)
    ref = symmetrization_op(g, h, mask, sw, axis_neuron)
    got = symmetrization_op_graph(
        g.reshape(-1, NG),
        h.reshape(-1, 3),
        mask.reshape(-1),
        sw.reshape(-1),
        dst,
        n_total,
        NNEI,
        axis_neuron,
    )
    np.testing.assert_allclose(
        got, ref.reshape(n_total, axis_neuron * NG), rtol=1e-12, atol=1e-12
    )


def _mk_layer(g1_out_conv: bool = True, seed: int = 0, **kwargs: Any) -> RepformerLayer:
    cfg = {
        "rcut": 4.0,
        "rcut_smth": 0.5,
        "sel": NNEI,
        "ntypes": 2,
        "g1_dim": 8,
        "g2_dim": NG,
        "axis_neuron": 2,
        "update_chnnl_2": True,
        "g1_out_conv": g1_out_conv,
        "g1_out_mlp": True,
        "precision": "float64",
        "seed": seed,
    }
    cfg.update(kwargs)
    return RepformerLayer(**cfg)


def _mk_g1_nlist(seed=3):
    rng = np.random.default_rng(seed)
    n_total = NF * NLOC
    g1 = rng.normal(size=(n_total, 8))
    # ghost-free: neighbors index local atoms of the SAME frame
    nlist = rng.integers(0, NLOC, size=(NF, NLOC, NNEI)).astype(np.int64)
    mask = rng.random((NF, NLOC, NNEI)) > 0.3
    nlist = np.where(mask, nlist, -1)
    sw = rng.random((NF, NLOC, NNEI)) * mask
    # flat-edge view of the same topology
    src = (nlist + np.arange(NF)[:, None, None] * NLOC).reshape(-1)
    src = np.where(mask.reshape(-1), src, 0).astype(np.int64)
    dst = np.repeat(np.arange(n_total, dtype=np.int64), NNEI)
    return g1, nlist, mask, sw, src, dst, n_total


@pytest.mark.parametrize(
    ("g1_out_conv", "tensor"),
    [(True, False), (False, False), pytest.param(True, True, id="torch")],
)
def test_update_g1_conv_graph_parity(g1_out_conv: bool, tensor: bool) -> None:
    layer = _mk_layer(g1_out_conv)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist()
    rng = np.random.default_rng(4)
    g2 = rng.normal(size=(NF, NLOC, NNEI, NG))
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, np.where(mask, nlist, 0))
    ref = layer._update_g1_conv(gg1, g2, mask, sw)
    inputs = (g1[src], g2.reshape(-1, NG), mask.ravel(), sw.ravel(), dst)
    if tensor:
        inputs = _torch_inputs(*inputs)
    got = layer._update_g1_conv_graph(*inputs, n_total, NNEI)
    np.testing.assert_allclose(got, ref.reshape(n_total, -1), rtol=1e-12, atol=1e-12)


def test_update_g2_g1g1_graph_parity():
    layer = _mk_layer(True)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(5)
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, np.where(mask, nlist, 0))
    ref = layer._update_g2_g1g1(g1_ext, gg1, mask, sw)
    got = layer._update_g2_g1g1_graph(
        g1, g1[src], dst, mask.reshape(-1), sw.reshape(-1)
    )
    np.testing.assert_allclose(
        got, ref.reshape(n_total * NNEI, -1), rtol=1e-12, atol=1e-12
    )


def _pairs(mask, dst, n_total):
    q_e, k_e, pm = center_edge_pairs(
        dst,
        mask.reshape(-1),
        n_total,
        include_self=True,
        ordered=True,
        static_nnei=NNEI,
    )
    return q_e, k_e, pm


@pytest.mark.parametrize(
    ("has_gate", "smooth", "heads", "tensor"),
    [
        (True, True, 2, False),
        (False, True, 3, False),
        (True, False, 3, False),
        pytest.param(True, True, 2, True, id="torch"),
    ],
)
def test_attention_matrix_and_readouts(
    has_gate: bool, smooth: bool, heads: int, tensor: bool
) -> None:
    g2, h2, mask, sw, n_total, dst = _mk(6)
    mapping = Atten2Map(
        NG, 4, heads, has_gate=has_gate, smooth=smooth, precision="float64", seed=7
    )
    dense = mapping.call(g2, h2, mask, sw)
    query, key, valid = _pairs(mask, dst, n_total)
    n_edges = dst.size
    inputs = (g2.reshape(-1, NG), h2.reshape(-1, 3), query, key, valid)
    switch, centers = sw.ravel(), dst
    if tensor:
        inputs = _torch_inputs(*inputs)
        switch, centers = _torch_inputs(switch, centers)
    rows = None
    if smooth:
        rows = _SmoothAttention.full(switch, centers, n_total, NNEI).for_pairs(
            centers, inputs[2], inputs[3]
        )
    attention = mapping.call_graph(*inputs, n_edges, rows)
    reference = dense.reshape(n_total, NNEI, NNEI, heads)[
        dst[query], query % NNEI, key % NNEI
    ]
    np.testing.assert_allclose(attention, reference, rtol=1e-12, atol=1e-12)
    # A padded query must not contribute to either readout.
    np.testing.assert_array_equal(np.asarray(attention)[~mask.ravel()[query]], 0)
    for cls, slots, edges, seed in (
        (Atten2MultiHeadApply, g2, inputs[0], 11),
        (Atten2EquiVarApply, h2, inputs[1], 14),
    ):
        readout = cls(NG, heads, precision="float64", seed=seed)
        expected = readout.call(dense, slots)
        actual = readout.call_graph(attention, edges, inputs[2], inputs[3], n_edges)
        np.testing.assert_allclose(
            actual, expected.reshape(n_edges, -1), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("smooth", [True, False])
def test_local_atten_parity(smooth):
    la = LocalAtten(8, 4, 2, smooth=smooth, precision="float64", seed=15)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(20)
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, np.where(mask, nlist, 0))
    ref = la.call(g1_ext, gg1, mask, sw)  # (nf, nloc, ng1)
    got = la.call_graph(
        g1,
        np.take(g1, src, axis=0),
        mask.reshape(-1),
        dst,
        n_total,
        _SmoothAttention.full(sw.ravel(), dst, n_total, NNEI) if smooth else None,
    )
    np.testing.assert_allclose(
        np.asarray(got), ref.reshape(n_total, 8), rtol=1e-12, atol=1e-12
    )


def _constant_value_attention() -> LocalAtten:
    """Map unit inputs to a logit of -30 and a value of one."""
    layer = LocalAtten(1, 1, 1, smooth=True, precision="float64", seed=1)
    layer.mapq.w = np.array([[1.0]])
    layer.mapkv.w = np.array([[-30.0, 1.0]])
    layer.head_map.w = np.array([[1.0]])
    layer.head_map.b = np.array([0.0])
    return layer


def test_local_atten_below_phantom_dense_parity() -> None:
    """With all slots occupied, even logits below the vacant-slot logit sum to unit weight."""
    la = _constant_value_attention()
    nf, nloc, nnei = 1, 1, 2
    g1 = np.ones((nf * nloc, 1))
    gg1 = np.ones((nf, nloc, nnei, 1))
    mask = np.ones((nf, nloc, nnei), dtype=bool)
    sw = np.ones((nf, nloc, nnei))
    ref = la.call(g1.reshape(nf, nloc, 1), gg1, mask, sw)  # == [[[1.0]]]
    dst = np.zeros(nnei, dtype=np.int64)
    got = la.call_graph(
        g1,
        gg1.reshape(-1, 1),
        mask.reshape(-1),
        dst,
        nf * nloc,
        _SmoothAttention.full(sw.ravel(), dst, nf * nloc, nnei),
    )
    np.testing.assert_allclose(np.asarray(got), ref.reshape(1, 1), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.asarray(got), [[1.0]], rtol=1e-12)


def test_local_atten_cutoff_crossing_below_phantom_continuous() -> None:
    """An entering neighbor with vanishing switch weight leaves the output continuous."""
    la = _constant_value_attention()
    sel = 1
    n_total = 1

    def run(sw_edges: np.ndarray) -> float:
        nnei = sw_edges.shape[0]
        g1 = np.ones((n_total, 1))
        gg1 = np.ones((nnei, 1))
        mask = np.ones(nnei, dtype=bool)
        dst = np.zeros(nnei, dtype=np.int64)
        rows = _SmoothAttention.full(sw_edges, dst, n_total, sel)
        out = la.call_graph(g1, gg1, mask, dst, n_total, rows)
        return float(np.asarray(out)[0, 0])

    outside = run(np.array([1.0]))
    np.testing.assert_allclose(outside, 1.0, rtol=1e-12)
    prev_gap = None
    for s in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
        inside = run(np.array([1.0, s]))
        assert np.isfinite(inside)
        gap = abs(inside - outside)
        if prev_gap is not None:
            assert gap < prev_gap  # converging, not plateauing at a jump
        prev_gap = gap
    assert prev_gap < 1e-7


def test_atten2map_below_phantom_dense_parity():
    """Same below-``-attnw_shift`` regime for the pair attention map: with
    all key slots real (phantom count 0) graph must equal dense exactly.
    """
    a2m = Atten2Map(1, 1, 1, has_gate=False, smooth=True, precision="float64", seed=2)
    a2m.mapqk.w = np.array([[1.0, -30.0]])  # query 1, key -30 -> logits -30
    nf, nloc, nnei = 1, 1, 2
    g2 = np.ones((nf, nloc, nnei, 1))
    h2 = np.zeros((nf, nloc, nnei, 3))
    h2[..., 0] = 1.0
    mask = np.ones((nf, nloc, nnei), dtype=bool)
    sw = np.ones((nf, nloc, nnei))
    ref = a2m.call(g2, h2, mask, sw)  # (nf, nloc, nnei, nnei, nh)
    n_total = nf * nloc
    dst = np.repeat(np.arange(n_total, dtype=np.int64), nnei)
    q_e, k_e, pm = center_edge_pairs(
        dst,
        mask.reshape(-1),
        n_total,
        include_self=True,
        ordered=True,
        static_nnei=nnei,
    )
    got = a2m.call_graph(
        g2.reshape(-1, 1),
        h2.reshape(-1, 3),
        q_e,
        k_e,
        pm,
        nf * nloc * nnei,
        _SmoothAttention.full(sw.ravel(), dst, n_total, nnei).for_pairs(dst, q_e, k_e),
    )
    ref_pairs = ref[0, 0, np.asarray(q_e) % nnei, np.asarray(k_e) % nnei, :]
    np.testing.assert_allclose(np.asarray(got), ref_pairs, rtol=1e-12, atol=0.0)
    # Each key has weight 0.5, multiplied by the angular factor 1 / sqrt(3).
    np.testing.assert_allclose(np.asarray(got), 0.5 / np.sqrt(3.0), rtol=1e-12)


_LAYER_CASES = {
    "defaults": {},
    "no_g2_attn": {"update_g2_has_attn": False},
    "update_h2": {"update_h2": True},
    "conv_only": {
        "update_g1_has_conv": True,
        "g1_out_conv": False,  # feed conv output into g1_mlp (else g1_mlp is empty)
        "update_g1_has_drrd": False,
        "update_g1_has_grrg": False,
        "update_g1_has_attn": False,
        "update_g2_has_g1g1": False,
        "update_g2_has_attn": False,
        "update_h2": False,
    },
    "no_linear1": {
        "update_g1_has_drrd": False,
        "update_g1_has_grrg": False,
        "g1_out_conv": True,
        "g1_out_mlp": True,
    },
    "no_g1_out": {"g1_out_conv": False, "g1_out_mlp": False},
    "no_chnnl_2_no_gg1": {
        # Exercises update_chnnl_2=False (skips g2/h2 updates) and cal_gg1=False (gg1=None).
        # With g1_out_mlp=False, g1_mlp starts with [g1] identity seed for xp.concat.
        "update_chnnl_2": False,
        "update_g1_has_conv": False,
        "update_g1_has_grrg": False,
        "update_g1_has_drrd": False,
        "update_g1_has_attn": False,
        "update_g2_has_g1g1": False,
        "update_g2_has_attn": False,
        "update_h2": False,
        "g1_out_conv": False,
        "g1_out_mlp": False,
    },
}


@pytest.mark.parametrize(
    ("case_name", "tensor"),
    [
        *((name, False) for name in _LAYER_CASES),
        pytest.param("defaults", True, id="torch"),
    ],
)
def test_repformer_layer_call_graph_parity(case_name: str, tensor: bool) -> None:
    layer = _mk_layer(seed=21, **_LAYER_CASES[case_name])
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(23)
    rng = np.random.default_rng(24)
    g2 = rng.normal(size=(NF, NLOC, NNEI, NG))
    h2 = rng.normal(size=(NF, NLOC, NNEI, 3))
    g1_ext = g1.reshape(NF, NLOC, 8)
    nlist0 = np.where(nlist == -1, 0, nlist)

    ref_g1, ref_g2, ref_h2 = layer.call(g1_ext, g2, h2, nlist0, mask, sw)

    g2_flat = g2.reshape(-1, NG)
    h2_flat = h2.reshape(-1, 3)
    mask_flat = mask.reshape(-1)
    sw_flat = sw.reshape(-1)

    pairs = None
    if layer.update_chnnl_2 and (layer.update_g2_has_attn or layer.update_h2):
        pairs = _pairs(mask, dst, n_total)
    inputs = (g1, g2_flat, h2_flat, src, dst, mask_flat, sw_flat)
    if tensor:
        inputs = _torch_inputs(*inputs)
        if pairs is not None:
            pairs = _torch_inputs(*pairs)
    node = _SmoothAttention.full(inputs[6], inputs[4], n_total, NNEI)
    edge = node.for_pairs(inputs[4], pairs[0], pairs[1]) if pairs is not None else None
    got_g1, got_g2, got_h2 = layer.call_graph(
        *inputs, n_total, NNEI, pairs, node_attention=node, edge_attention=edge
    )

    np.testing.assert_allclose(
        got_g1, ref_g1.reshape(n_total, -1), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(got_g2, ref_g2.reshape(-1, NG), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_h2, ref_h2.reshape(-1, 3), rtol=1e-12, atol=1e-12)


def test_local_atten_gradient_continuous_below_phantom() -> None:
    """Check both one-sided slopes where the first logit equals the vacant-slot logit."""
    la = LocalAtten(1, 1, 1, smooth=True, precision="float64", seed=1)
    la.mapq.w = np.array([[1.0]])
    # key = x (logit = q*k = x); value = 0.5*x + 11 -> v(-20)=1, v(-18)=2
    la.mapkv.w = np.array([[1.0, 0.5]])
    la.mapkv.b = np.array([0.0, 11.0])
    la.head_map.w = np.array([[1.0]])
    la.head_map.b = np.array([0.0])
    n_total, sel = 1, 1

    def out(x1: float) -> float:
        gg1 = np.array([[x1], [-18.0]])
        o = la.call_graph(
            np.ones((n_total, 1)),
            gg1,
            np.ones(2, dtype=bool),
            np.zeros(2, dtype=np.int64),
            n_total,
            _SmoothAttention.full(
                np.ones(2), np.zeros(2, dtype=np.int64), n_total, sel
            ),
        )
        return float(np.asarray(o)[0, 0])

    # For x >= -20 the denominator in units of exp(-20) is
    # exp(x + 20) + exp(2) - 1. The first value varies as x / 2 + 11.
    ratio = np.exp(-2.0)
    np.testing.assert_allclose(out(-20.0), 2 + ratio, rtol=1e-3)
    d = 1e-6
    left = (out(-20.0 - d) - out(-20.0 - 3.0 * d)) / (2.0 * d)
    right = (out(-20.0 + 3.0 * d) - out(-20.0 + d)) / (2.0 * d)
    np.testing.assert_allclose(right, -(0.5 + ratio) * ratio, rtol=1e-3)
    np.testing.assert_allclose(left, right, rtol=5e-3)


def test_atten2map_gradient_continuous_below_phantom():
    """Same C1-at-the-surface guarantee through the pair attention map:
    sweep one edge feature so a single pair logit crosses -attnw_shift while
    the segment stays binding (sel=1 < 2 keys); the FD slope of the
    attention map must match across the crossing.
    """
    a2m = Atten2Map(1, 1, 1, has_gate=False, smooth=True, precision="float64", seed=2)
    # q = g2, k = -g2 -> logit(q,k) = -g_q*g_k: negative-definite pairing
    # keeps every pair logit NEAR the -20 phantom level (a positive pairing
    # pins self-logits >= 0, drowning the crossing pair 20+ units below the
    # segment max where the softmax renders it invisible to FD)
    a2m.mapqk.w = np.array([[1.0, -1.0]])
    n_total, nnei = 1, 2
    dst = np.repeat(np.arange(n_total, dtype=np.int64), nnei)
    mask = np.ones(nnei, dtype=bool)
    q_e, k_e, pm = center_edge_pairs(
        dst, mask, n_total, include_self=True, ordered=True, static_nnei=nnei
    )
    h2 = np.zeros((nnei, 3))
    h2[:, 0] = 1.0

    def out(x: float) -> float:
        # pair logits: {-x*x, -5x, -5x, -25}; -5x crosses -20 at x = 4 with
        # the self pair at -16 in-design and the (1,1) pair statically below
        g2 = np.array([[x], [5.0]])
        rows = _SmoothAttention.full(np.ones(nnei), dst, n_total, 1).for_pairs(
            dst, q_e, k_e
        )
        att = a2m.call_graph(g2, h2, q_e, k_e, pm, n_total * nnei, rows)
        return float(np.sum(np.asarray(att)))

    d = 1e-6
    left = (out(4.0 - 3.0 * d) - out(4.0 - d)) / (-2.0 * d)
    right = (out(4.0 + d) - out(4.0 + 3.0 * d)) / (-2.0 * d)
    assert abs(left) > 1e-6 and abs(right) > 1e-6
    np.testing.assert_allclose(left, right, rtol=5e-3)


def _identity_attention(precision: str) -> LocalAtten:
    attention = LocalAtten(1, 1, 1, smooth=True, precision=precision, seed=1)
    attention.mapq.w.fill(1.0)
    attention.mapkv.w.fill(1.0)
    attention.head_map.w.fill(1.0)
    attention.head_map.b.fill(0.0)
    return attention


def test_local_atten_float32_high_logit_backward_finite() -> None:
    """Large positive logits must preserve finite gradients through the inactive tail."""
    import torch

    la = _identity_attention("float32")
    n_total, nnei, sel = 1, 2, 2

    gg1_np = np.array([[68.0], [69.0]], dtype=np.float32)
    mask_np = np.ones(nnei, dtype=bool)
    sw_np = np.ones(nnei, dtype=np.float32)

    # graph route, torch float32, gradients w.r.t. g1 and gg1
    g1_t = torch.ones(n_total, 1, dtype=torch.float32, requires_grad=True, device="cpu")
    gg1_t = torch.from_numpy(gg1_np).clone().requires_grad_(True)
    dst = torch.zeros(nnei, dtype=torch.int64, device="cpu")
    out_g = la.call_graph(
        g1_t,
        gg1_t,
        torch.from_numpy(mask_np),
        dst,
        n_total,
        _SmoothAttention.full(torch.from_numpy(sw_np), dst, n_total, sel),
    )
    out_g.sum().backward()
    assert torch.all(torch.isfinite(g1_t.grad))
    assert torch.all(torch.isfinite(gg1_t.grad))

    # dense reference gradients on the same weights
    g1_d = torch.ones(1, 1, 1, dtype=torch.float32, requires_grad=True, device="cpu")
    gg1_d = torch.from_numpy(gg1_np.reshape(1, 1, nnei, 1)).clone().requires_grad_(True)
    out_d = la.call(
        g1_d,
        gg1_d,
        torch.from_numpy(mask_np.reshape(1, 1, nnei)),
        torch.from_numpy(sw_np.reshape(1, 1, nnei)),
    )
    out_d.sum().backward()
    np.testing.assert_allclose(out_g.detach().sum(), out_d.detach().sum(), rtol=1e-6)
    np.testing.assert_allclose(
        g1_t.grad.numpy().reshape(-1), g1_d.grad.numpy().reshape(-1), rtol=1e-4
    )
    np.testing.assert_allclose(
        gg1_t.grad.numpy().reshape(-1), gg1_d.grad.numpy().reshape(-1), rtol=1e-4
    )


def test_local_atten_float32_log_spaced_sw_matches_float64() -> None:
    """Compare the active set for widely separated cutoff weights at fixed input rounding."""
    n_total, nnei, sel = 1, 4, 3
    sw32 = np.array([1.0, 0.1, 0.01, 5e-7], dtype=np.float32)

    def run(prec: str) -> float:
        la = _identity_attention(prec)
        dt = np.dtype(prec)
        o = la.call_graph(
            np.ones((n_total, 1), dtype=dt),
            np.full((nnei, 1), -30.0, dtype=dt),
            np.ones(nnei, dtype=bool),
            np.zeros(nnei, dtype=np.int64),
            n_total,
            _SmoothAttention.full(
                sw32.astype(dt), np.zeros(nnei, dtype=np.int64), n_total, sel
            ),
        )
        return float(np.asarray(o)[0, 0])

    np.testing.assert_allclose(run("float32"), run("float64"), rtol=1e-3)
