# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare Repformer attention, reductions and derivatives against explicit slots."""

from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.blocks.message_passing import (
    _cal_hg,
    _make_nei_g1,
    symmetrization_op,
)
from deepmd.dpmodel.descriptor.dpa2.repformer import (
    Atten2EquiVarApply,
    Atten2Map,
    Atten2MultiHeadApply,
    DescrptBlockRepformers,
    LocalAtten,
    RepformerLayer,
    _cal_hg_graph,
    symmetrization_op_graph,
)
from deepmd.dpmodel.descriptor.dpa2.smooth_attention import (
    SmoothAttention,
)
from deepmd.dpmodel.neighbor.local.edge_pairs import (
    center_edge_pairs,
)
from deepmd.tensors.device import (
    default_device,
)

NF, NLOC, NNEI, NG = 2, 5, 7, 6


def _mk(
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(NF, NLOC, NNEI, NG))
    h = rng.normal(size=(NF, NLOC, NNEI, 3))
    mask = rng.random((NF, NLOC, NNEI)) > 0.3
    sw = rng.random((NF, NLOC, NNEI)) * mask
    n_total = NF * NLOC
    dst = np.repeat(np.arange(n_total, dtype=np.int64), NNEI)
    return g, h, mask, sw, n_total, dst


def _torch_inputs(*arrays: np.ndarray) -> tuple[Any, ...]:
    return tuple(torch.as_tensor(array, device=default_device()) for array in arrays)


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
    if tensor:
        got = got.cpu().numpy()
    np.testing.assert_allclose(got, ref.reshape(n_total, 3, NG), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("axis_neuron", [2, 4])
def test_symmetrization_op_graph_parity(axis_neuron: int) -> None:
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
        "nlayers": 2,
        "g1_out_conv": g1_out_conv,
        "g1_out_mlp": True,
        "precision": "float64",
        "seed": seed,
    }
    cfg.update(kwargs)
    return DescrptBlockRepformers(**cfg).layers[0]


def _mk_g1_nlist(
    seed: int = 3,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
]:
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
    return (*_torch_inputs(g1, nlist, mask, sw, src, dst), n_total)


@pytest.mark.parametrize("g1_out_conv", [True, False])
def test_update_g1_conv_graph_parity(g1_out_conv: bool) -> None:
    layer = _mk_layer(g1_out_conv)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist()
    rng = np.random.default_rng(4)
    g2 = torch.as_tensor(rng.normal(size=(NF, NLOC, NNEI, NG)), device=default_device())
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, nlist.masked_fill(~mask, 0))
    ref = layer._update_g1_conv(gg1, g2, mask, sw)
    inputs = (g1[src], g2.reshape(-1, NG), mask.ravel(), sw.ravel(), dst)
    got = layer._update_g1_conv_graph(*inputs, n_total, NNEI)
    torch.testing.assert_close(got, ref.reshape(n_total, -1), rtol=1e-12, atol=1e-12)


def test_update_g2_g1g1_graph_parity() -> None:
    layer = _mk_layer(True)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(5)
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, nlist.masked_fill(~mask, 0))
    ref = layer._update_g2_g1g1(g1_ext, gg1, mask, sw)
    got = layer._update_g2_g1g1_graph(
        g1, g1[src], dst, mask.reshape(-1), sw.reshape(-1)
    )
    torch.testing.assert_close(
        got, ref.reshape(n_total * NNEI, -1), rtol=1e-12, atol=1e-12
    )


def _pairs(
    mask: torch.Tensor, dst: torch.Tensor, n_total: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
    "has_gate,smooth,heads",
    [(True, True, 2), (False, True, 3), (True, False, 3)],
)
def test_attention_matrix_and_readouts(
    has_gate: bool, smooth: bool, heads: int
) -> None:
    g2, h2, mask, sw, n_total, dst = _mk(6)
    g2, h2, mask, sw, dst = _torch_inputs(g2, h2, mask, sw, dst)
    mapping = Atten2Map(
        NG, 4, heads, has_gate=has_gate, smooth=smooth, precision="float64", seed=7
    )
    dense = mapping(g2, h2, mask, sw)
    query, key, valid = _pairs(mask, dst, n_total)
    n_edges = dst.numel()
    inputs = (g2.reshape(-1, NG), h2.reshape(-1, 3), query, key, valid)
    switch, centers = sw.ravel(), dst
    rows = None
    if smooth:
        rows = SmoothAttention.full(switch, centers, n_total, NNEI).for_pairs(
            centers, inputs[2], inputs[3]
        )
    attention = mapping.call_graph(*inputs, n_edges, rows)
    reference = dense.reshape(n_total, NNEI, NNEI, heads)[
        dst[query], query % NNEI, key % NNEI
    ]
    torch.testing.assert_close(attention, reference, rtol=1e-12, atol=1e-12)
    # A padded query must not contribute to either readout.
    assert not torch.count_nonzero(attention[~mask.ravel()[query]])
    for cls, slots, edges, seed in (
        (Atten2MultiHeadApply, g2, inputs[0], 11),
        (Atten2EquiVarApply, h2, inputs[1], 14),
    ):
        readout = cls(NG, heads, precision="float64", seed=seed)
        expected = readout(dense, slots)
        actual = readout.call_graph(attention, edges, inputs[2], inputs[3], n_edges)
        torch.testing.assert_close(
            actual, expected.reshape(n_edges, -1), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("smooth", [True, False])
def test_local_atten_parity(smooth: bool) -> None:
    la = LocalAtten(8, 4, 2, smooth=smooth, precision="float64", seed=15)
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(20)
    g1_ext = g1.reshape(NF, NLOC, 8)
    gg1 = _make_nei_g1(g1_ext, nlist.masked_fill(~mask, 0))
    ref = la(g1_ext, gg1, mask, sw)  # (nf, nloc, ng1)
    got = la.call_graph(
        g1,
        src,
        mask.reshape(-1),
        dst,
        SmoothAttention.full(sw.ravel(), dst, n_total, NNEI) if smooth else None,
    )
    torch.testing.assert_close(got, ref.reshape(n_total, 8), rtol=1e-12, atol=1e-12)


@torch.no_grad()
def _constant_value_attention() -> LocalAtten:
    """Map unit inputs to a logit of -30 and a value of one."""
    layer = LocalAtten(1, 1, 1, smooth=True, precision="float64", seed=1)
    layer.mapq.w.fill_(1.0)
    layer.mapkv.w.copy_(layer.mapkv.w.new_tensor([[-30.0, 1.0]]))
    layer.head_map.w.fill_(1.0)
    layer.head_map.b.zero_()
    return layer


def test_local_atten_below_phantom_dense_parity() -> None:
    """With all slots occupied, even logits below the vacant-slot logit sum to unit weight."""
    la = _constant_value_attention()
    nf, nloc, nnei = 1, 1, 2
    g1 = torch.ones((nf * nloc, 1), dtype=torch.float64, device=default_device())
    gg1 = torch.ones((nf, nloc, nnei, 1), dtype=torch.float64, device=default_device())
    mask = torch.ones((nf, nloc, nnei), dtype=torch.bool, device=default_device())
    sw = torch.ones((nf, nloc, nnei), dtype=torch.float64, device=default_device())
    ref = la(g1.reshape(nf, nloc, 1), gg1, mask, sw)  # == [[[1.0]]]
    dst = torch.zeros(nnei, dtype=torch.int64, device=default_device())
    got = la.call_graph(
        g1,
        dst,
        mask.reshape(-1),
        dst,
        SmoothAttention.full(sw.ravel(), dst, nf * nloc, nnei),
    )
    torch.testing.assert_close(got, ref.reshape(1, 1), rtol=1e-12, atol=0.0)
    torch.testing.assert_close(got, torch.ones_like(got), rtol=1e-12, atol=0)


def test_local_atten_cutoff_crossing_below_phantom_continuous() -> None:
    """An entering neighbor with vanishing switch weight leaves the output continuous."""
    la = _constant_value_attention()
    sel = 1
    n_total = 1

    def run(sw_edges: torch.Tensor) -> float:
        nnei = sw_edges.shape[0]
        g1 = torch.ones((n_total, 1), dtype=torch.float64, device=default_device())
        mask = torch.ones(nnei, dtype=torch.bool, device=default_device())
        dst = torch.zeros(nnei, dtype=torch.int64, device=default_device())
        rows = SmoothAttention.full(sw_edges, dst, n_total, sel)
        out = la.call_graph(g1, dst, mask, dst, rows)
        return out[0, 0].item()

    outside = run(torch.ones(1, dtype=torch.float64, device=default_device()))
    np.testing.assert_allclose(outside, 1.0, rtol=1e-12)
    prev_gap = None
    for s in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
        inside = run(
            torch.tensor([1.0, s], dtype=torch.float64, device=default_device())
        )
        assert np.isfinite(inside)
        gap = abs(inside - outside)
        if prev_gap is not None:
            assert gap < prev_gap  # converging, not plateauing at a jump
        prev_gap = gap
    assert prev_gap < 1e-7


@torch.no_grad()
def test_atten2map_below_phantom_dense_parity() -> None:
    """Same below-``-attnw_shift`` regime for the pair attention map: with
    all key slots real (phantom count 0) graph must equal dense exactly.
    """
    a2m = Atten2Map(1, 1, 1, has_gate=False, smooth=True, precision="float64", seed=2)
    a2m.mapqk.w.copy_(
        a2m.mapqk.w.new_tensor([[1.0, -30.0]])
    )  # query 1, key -30 -> logits -30
    nf, nloc, nnei = 1, 1, 2
    g2 = torch.ones((nf, nloc, nnei, 1), dtype=torch.float64, device=default_device())
    h2 = torch.zeros((nf, nloc, nnei, 3), dtype=torch.float64, device=default_device())
    h2[..., 0] = 1.0
    mask = torch.ones((nf, nloc, nnei), dtype=torch.bool, device=default_device())
    sw = torch.ones((nf, nloc, nnei), dtype=torch.float64, device=default_device())
    ref = a2m(g2, h2, mask, sw)  # (nf, nloc, nnei, nnei, nh)
    n_total = nf * nloc
    dst = torch.arange(n_total, device=default_device()).repeat_interleave(nnei)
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
        SmoothAttention.full(sw.ravel(), dst, n_total, nnei).for_pairs(dst, q_e, k_e),
    )
    ref_pairs = ref[0, 0, q_e % nnei, k_e % nnei, :]
    torch.testing.assert_close(got, ref_pairs, rtol=1e-12, atol=0.0)
    # Each key has weight 0.5, multiplied by the angular factor 1 / sqrt(3).
    torch.testing.assert_close(
        got, torch.full_like(got, 0.5 / np.sqrt(3.0)), rtol=1e-12, atol=0
    )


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
    "local_only": {
        "nlayers": 1,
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


@pytest.mark.parametrize("case_name", _LAYER_CASES)
def test_repformer_layer_call_graph_parity(case_name: str) -> None:
    layer = _mk_layer(seed=21, **_LAYER_CASES[case_name])
    g1, nlist, mask, sw, src, dst, n_total = _mk_g1_nlist(23)
    rng = np.random.default_rng(24)
    g2 = torch.as_tensor(rng.normal(size=(NF, NLOC, NNEI, NG)), device=default_device())
    h2 = torch.as_tensor(rng.normal(size=(NF, NLOC, NNEI, 3)), device=default_device())
    g1_ext = g1.reshape(NF, NLOC, 8)
    nlist0 = nlist.clamp_min(0)

    ref_g1, ref_g2, ref_h2 = layer(g1_ext, g2, h2, nlist0, mask, sw)

    g2_flat = g2.reshape(-1, NG)
    h2_flat = h2.reshape(-1, 3)
    mask_flat = mask.reshape(-1)
    sw_flat = sw.reshape(-1)

    pairs = None
    if layer.update_pairs and (layer.update_g2_has_attn or layer.update_h2):
        pairs = _pairs(mask, dst, n_total)
    inputs = (g1, g2_flat, h2_flat, src, dst, mask_flat, sw_flat)
    node = SmoothAttention.full(inputs[6], inputs[4], n_total, NNEI)
    edge = node.for_pairs(inputs[4], pairs[0], pairs[1]) if pairs is not None else None
    got_g1, got_g2, got_h2 = layer.call_graph(
        *inputs, n_total, NNEI, pairs, node_attention=node, edge_attention=edge
    )

    torch.testing.assert_close(
        got_g1, ref_g1.reshape(n_total, -1), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(got_g2, ref_g2.reshape(-1, NG), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_h2, ref_h2.reshape(-1, 3), rtol=1e-12, atol=1e-12)


@torch.no_grad()
def test_local_atten_gradient_continuous_below_phantom() -> None:
    """Check both one-sided slopes where the first logit equals the vacant-slot logit."""
    la = LocalAtten(1, 1, 1, smooth=True, precision="float64", seed=1)
    la.mapq.w.fill_(1.0)
    # key = x (logit = q*k = x); value = 0.5*x + 11 -> v(-20)=1, v(-18)=2
    la.mapkv.w.copy_(la.mapkv.w.new_tensor([[1.0, 0.5]]))
    la.mapkv.set_weight("b", la.mapkv.w.new_tensor([0.0, 11.0]))
    la.head_map.w.fill_(1.0)
    la.head_map.b.zero_()
    n_total, sel = 3, 1

    def out(x1: float) -> float:
        o = la.call_graph(
            torch.tensor(
                [[1.0], [x1], [-18.0]], dtype=torch.float64, device=default_device()
            ),
            torch.tensor([1, 2], device=default_device()),
            torch.ones(2, dtype=torch.bool, device=default_device()),
            torch.zeros(2, dtype=torch.int64, device=default_device()),
            SmoothAttention.full(
                torch.ones(2, dtype=torch.float64, device=default_device()),
                torch.zeros(2, dtype=torch.int64, device=default_device()),
                n_total,
                sel,
            ),
        )
        return o[0, 0].item()

    # For x >= -20 the denominator in units of exp(-20) is
    # exp(x + 20) + exp(2) - 1. The first value varies as x / 2 + 11.
    ratio = np.exp(-2.0)
    np.testing.assert_allclose(out(-20.0), 2 + ratio, rtol=1e-3)
    d = 1e-6
    left = (out(-20.0 - d) - out(-20.0 - 3.0 * d)) / (2.0 * d)
    right = (out(-20.0 + 3.0 * d) - out(-20.0 + d)) / (2.0 * d)
    np.testing.assert_allclose(right, -(0.5 + ratio) * ratio, rtol=1e-3)
    np.testing.assert_allclose(left, right, rtol=5e-3)


@torch.no_grad()
def test_atten2map_gradient_continuous_below_phantom() -> None:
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
    a2m.mapqk.w.copy_(a2m.mapqk.w.new_tensor([[1.0, -1.0]]))
    n_total, nnei = 1, 2
    dst = torch.arange(n_total, device=default_device()).repeat_interleave(nnei)
    mask = torch.ones(nnei, dtype=torch.bool, device=default_device())
    q_e, k_e, pm = center_edge_pairs(
        dst, mask, n_total, include_self=True, ordered=True, static_nnei=nnei
    )
    h2 = torch.zeros((nnei, 3), dtype=torch.float64, device=default_device())
    h2[:, 0] = 1.0

    def out(x: float) -> float:
        # pair logits: {-x*x, -5x, -5x, -25}; -5x crosses -20 at x = 4 with
        # the self pair at -16 in-design and the (1,1) pair statically below
        g2 = torch.tensor([[x], [5.0]], dtype=torch.float64, device=default_device())
        rows = SmoothAttention.full(h2.new_ones(nnei), dst, n_total, 1).for_pairs(
            dst, q_e, k_e
        )
        att = a2m.call_graph(g2, h2, q_e, k_e, pm, n_total * nnei, rows)
        return att.sum().item()

    d = 1e-6
    left = (out(4.0 - 3.0 * d) - out(4.0 - d)) / (-2.0 * d)
    right = (out(4.0 + d) - out(4.0 + 3.0 * d)) / (-2.0 * d)
    assert abs(left) > 1e-6 and abs(right) > 1e-6
    np.testing.assert_allclose(left, right, rtol=5e-3)


@torch.no_grad()
def _identity_attention(precision: str) -> LocalAtten:
    attention = LocalAtten(1, 1, 1, smooth=True, precision=precision, seed=1)
    attention.mapq.w.fill_(1.0)
    attention.mapkv.w.fill_(1.0)
    attention.head_map.w.fill_(1.0)
    attention.head_map.b.fill_(0.0)
    return attention


def test_local_atten_float32_high_logit_backward_finite() -> None:
    """Large positive logits must preserve finite gradients through the inactive tail."""
    la = _identity_attention("float32").cpu()
    nodes = torch.tensor([[1.0], [68.0], [69.0]], requires_grad=True)
    src = torch.tensor([1, 2])
    dst = torch.zeros_like(src)
    mask = torch.ones(2, dtype=torch.bool)
    sw = torch.ones(2)
    graph = la.call_graph(nodes, src, mask, dst, SmoothAttention.full(sw, dst, 3, 2))
    dense = la(
        nodes[:1].reshape(1, 1, 1),
        nodes[1:].reshape(1, 1, 2, 1),
        mask.reshape(1, 1, 2),
        sw.reshape(1, 1, 2),
    )
    torch.testing.assert_close(graph[0], dense[0, 0])
    (graph_grad,) = torch.autograd.grad(graph[0].sum(), nodes)
    (dense_grad,) = torch.autograd.grad(dense.sum(), nodes)
    assert torch.isfinite(graph_grad).all()
    torch.testing.assert_close(graph_grad, dense_grad, rtol=1e-4, atol=1e-6)


def test_local_atten_float32_log_spaced_sw_matches_float64() -> None:
    """Compare the active set for widely separated cutoff weights at fixed input rounding."""
    n_total, nnei, sel = 2, 4, 3
    sw32 = torch.tensor(
        [1.0, 0.1, 0.01, 5e-7], dtype=torch.float32, device=default_device()
    )

    def run(prec: str) -> float:
        la = _identity_attention(prec)
        dt = get_xp_precision(torch, prec)
        o = la.call_graph(
            torch.tensor([[1.0], [-30.0]], dtype=dt, device=default_device()),
            torch.ones(nnei, dtype=torch.int64, device=default_device()),
            torch.ones(nnei, dtype=torch.bool, device=default_device()),
            torch.zeros(nnei, dtype=torch.int64, device=default_device()),
            SmoothAttention.full(
                sw32.to(dt),
                torch.zeros(nnei, dtype=torch.int64, device=default_device()),
                n_total,
                sel,
            ),
        )
        return o[0, 0].item()

    np.testing.assert_allclose(run("float32"), run("float64"), rtol=1e-3)
