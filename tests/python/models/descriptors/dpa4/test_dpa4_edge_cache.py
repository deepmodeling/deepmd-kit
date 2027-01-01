# SPDX-License-Identifier: LGPL-3.0-or-later
"""Edge feature construction and endpoint order in the DPA4 edge cache."""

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
    _edge_cache_from_arrays,
    apply_edge_mask,
    edge_cache_to_dtype,
    restrict_edge_cache,
)
from deepmd.execution.descriptors.dpa4_nn.radial import (
    RadialBasis,
)

from ....support.devices import (
    DEVICES,
)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bessel_curvature_at_contact(precision: str) -> None:
    """The Bessel limit sin(kr)/r has first derivative zero and curvature -k³/3."""
    import torch

    basis = RadialBasis(6.0, n_radial=1, exponent=0, precision=precision).cpu()
    radius = torch.tensor(
        [[0.0], [1.0e-7]], dtype=getattr(torch, precision), requires_grad=True
    )
    value = basis(radius)
    (slope,) = torch.autograd.grad(value.sum(), radius, create_graph=True)
    (curvature,) = torch.autograd.grad(slope.sum(), radius)
    limit = -((np.pi / 6.0) ** 3) / 3
    torch.testing.assert_close(slope, limit * radius, rtol=1e-6, atol=0)
    torch.testing.assert_close(
        curvature, torch.full_like(radius, limit), rtol=1e-6, atol=0
    )


def test_fused_builders_replace_reference_and_initialize_step_cache() -> None:
    calls: dict[str, int] = {"radial": 0, "wigner": 0}
    keep_seen: list[np.ndarray] = []

    def unexpected_reference(_: np.ndarray) -> np.ndarray:
        raise AssertionError("the reference builder must not run")

    def fused_radial(
        edge_len: np.ndarray, edge_keep: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        calls["radial"] += 1
        keep_seen.append(edge_keep.copy())
        edge_env = 2.0 * edge_len * edge_keep
        edge_rbf = np.concatenate([edge_len, edge_len * edge_len], axis=-1)
        return edge_env, edge_rbf * edge_keep

    def fused_wigner(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calls["wigner"] += 1
        marker = np.arange(quaternion.shape[0], dtype=quaternion.dtype)[:, None, None]
        return marker + 1.0, -(marker + 1.0)

    cache = _edge_cache_from_arrays(
        type_ebed=np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]]),
        edge_index=np.array([[1, 2, 0], [0, 0, 1]], dtype=np.int64),
        edge_vec=np.array([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 2.0]]),
        edge_mask=np.array([True, False, True]),
        compute_dtype=np.float64,
        eps=1.0e-12,
        deg_norm_floor=1.0,
        read_distance=None,
        edge_envelope=unexpected_reference,
        radial_basis=unexpected_reference,
        random_gamma=False,
        wigner_calc=fused_wigner,
        fused_radial=fused_radial,
    )

    assert calls == {"radial": 1, "wigner": 1}
    np.testing.assert_array_equal(keep_seen[0], np.array([[1.0], [0.0], [1.0]]))
    np.testing.assert_allclose(cache.edge_env, np.array([[6.0], [0.0], [4.0]]))
    np.testing.assert_allclose(
        cache.edge_rbf,
        np.array([[3.0, 9.0], [0.0, 0.0], [2.0, 4.0]]),
    )
    np.testing.assert_allclose(cache.D_full[:, 0, 0], np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(cache.Dt_full[:, 0, 0], np.array([-1.0, -2.0, -3.0]))
    assert cache.csr_cache == {}

    cache.csr_cache["dst"] = (np.array([0, 2, 1]), np.array([0, 2, 3, 3]))
    cache.wigner_runs[2] = object()
    converted = edge_cache_to_dtype(cache, np.float32)
    assert converted.wigner_runs == {}
    assert 2 in cache.wigner_runs
    assert converted.csr_cache is not cache.csr_cache
    assert converted.csr_cache["dst"] is cache.csr_cache["dst"]

    cache.csr_cache = None
    assert edge_cache_to_dtype(cache, np.float32).csr_cache is None


@pytest.mark.parametrize("device", DEVICES)
def test_csr_sorts_each_endpoint_stably(device: str) -> None:
    import torch

    from deepmd.execution.kernels.dpa4.topology import (
        cached_edge_csr,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    n_node = 1000
    generator = torch.Generator(device=device).manual_seed(7)
    src, dst = torch.randint(0, n_node, (2, 50_000), generator=generator, device=device)
    cache = _edge_cache(src, dst)
    for direction, key in (("src", src), ("dst", dst)):
        order, row_ptr = cached_edge_csr(cache, direction, n_node)
        assert order.dtype == torch.int64 and row_ptr.dtype == torch.int64
        torch.testing.assert_close(
            order, torch.argsort(key, stable=True), rtol=0, atol=0
        )
        counts = torch.bincount(key, minlength=n_node)
        assert row_ptr[0] == 0
        torch.testing.assert_close(row_ptr[1:], torch.cumsum(counts, 0), rtol=0, atol=0)


def _edge_cache(src: Any, dst: Any) -> EdgeCache:
    fields = dict.fromkeys(
        ("edge_type_feat", "edge_vec", "edge_len", "edge_rbf", "edge_env", "deg")
    )
    return EdgeCache(src=src, dst=dst, inv_sqrt_deg=None, **fields)


def test_large_node_counts_keep_int64_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from deepmd.execution.kernels.dpa4 import (
        topology,
    )

    sorted_dtypes = []
    argsort = torch.argsort

    def recording_argsort(key: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        sorted_dtypes.append(key.dtype)
        return argsort(key, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", recording_argsort)
    key = torch.tensor([5, 1, 3, 1, 0, 5])
    expected = argsort(key, dim=0, stable=True)
    for bound in (6, 5):
        monkeypatch.setattr(topology, "_INT32_MAX", bound)
        cache = _edge_cache(key, key.flip(0))
        order, _ = topology.cached_edge_csr(cache, "src", 6)
        torch.testing.assert_close(order, expected, rtol=0, atol=0)
    assert sorted_dtypes == [torch.int32, torch.int64]


def test_apply_edge_mask_folds_once_and_skips_unmasked_cache() -> None:
    """Explicit masks zero invalid envelopes once without mutating the input."""
    env = np.array([[0.4], [np.nan], [0.8]], dtype=np.float64)
    unmasked = EdgeCache(
        src=np.array([0, 1, 2], dtype=np.int64),
        dst=np.array([1, 2, 0], dtype=np.int64),
        edge_type_feat=np.zeros((3, 2), dtype=np.float64),
        edge_vec=np.ones((3, 3), dtype=np.float64),
        edge_len=np.ones((3, 1), dtype=np.float64),
        edge_rbf=np.ones((3, 2), dtype=np.float64),
        edge_env=np.array([[0.4], [0.6], [0.8]], dtype=np.float64),
        deg=np.ones(3, dtype=np.float64),
        inv_sqrt_deg=np.ones((3, 1, 1), dtype=np.float64),
    )
    assert apply_edge_mask(unmasked) is unmasked

    for mask in (
        np.array([1.0, 0.0, 1.0], dtype=np.float64),
        np.array([[True], [False], [True]]),
    ):
        raw = replace(unmasked, edge_env=env.copy(), edge_mask=mask)
        folded = apply_edge_mask(raw)
        assert folded.edge_mask is None
        assert apply_edge_mask(folded) is folded
        np.testing.assert_array_equal(
            folded.edge_env, np.array([[0.4], [0.0], [0.8]], dtype=np.float64)
        )
        assert raw.edge_mask is mask
        assert np.isnan(raw.edge_env[1, 0])


@pytest.mark.parametrize(("n_nodes", "expected_edges"), [(0, 0), (1, 2)])
def test_restrict_edge_cache_empty_graph_guards(
    n_nodes: int, expected_edges: int
) -> None:
    """Zero-node restrictions emit no tail rows; nonempty graphs keep two guards."""
    cache = _edge_cache_from_arrays(
        type_ebed=np.zeros((n_nodes, 2), dtype=np.float64),
        edge_index=np.empty((2, 0), dtype=np.int64),
        edge_vec=np.empty((0, 3), dtype=np.float64),
        edge_mask=np.empty((0,), dtype=bool),
        compute_dtype=np.float64,
        eps=1.0e-12,
        deg_norm_floor=0.25,
        read_distance=None,
        edge_envelope=lambda r, rcut=3.5: np.ones_like(r),
        radial_basis=lambda r, rcut=3.5: np.ones((r.shape[0], 2), dtype=r.dtype),
        random_gamma=False,
        wigner_calc=lambda q: (
            np.empty((q.shape[0], 1, 1), dtype=q.dtype),
            np.empty((q.shape[0], 1, 1), dtype=q.dtype),
        ),
    )
    restricted = restrict_edge_cache(
        cache,
        2.0,
        deg_norm_floor=0.25,
        edge_envelope=lambda r, rcut=2.0: np.ones_like(r),
        radial_basis=lambda r, rcut=2.0: np.ones((r.shape[0], 2), dtype=r.dtype),
    )
    assert restricted.src.shape == (expected_edges,)
    assert restricted.dst.shape == (expected_edges,)
    assert restricted.deg.shape == (n_nodes,)
    assert not restricted.edge_env.any()
    assert not restricted.edge_rbf.any()


def test_segment_envelope_gated_softmax_tiny_envelope_derivatives() -> None:
    """Near-cutoff FP32 envelopes retain exact first and second derivatives."""
    import math

    import torch

    from deepmd.dpmodel.descriptor.dpa4_nn.attention import (
        segment_envelope_gated_softmax,
    )

    dst = torch.tensor([0], dtype=torch.int64)
    z_raw = torch.tensor([[math.log(math.e - 1.0)]], dtype=torch.float32)
    for logit_val in (0.0, 2.0):
        for env_val in (1e-20, 3.62e-24, 8.84e-28):
            env = torch.tensor([env_val], dtype=torch.float32, requires_grad=True)
            logits = torch.tensor(
                [[[logit_val]]], dtype=torch.float32, requires_grad=True
            )
            alpha = segment_envelope_gated_softmax(logits, env, dst, 1, z_raw, eps=1e-7)
            g1_e, g1_l = torch.autograd.grad(
                alpha.sum(), (env, logits), create_graph=True
            )
            (g2_e,) = torch.autograd.grad(g1_e.sum() + g1_l.sum(), env)

            env64 = torch.tensor([env_val], dtype=torch.float64, requires_grad=True)
            log64 = torch.tensor(
                [[[logit_val]]], dtype=torch.float64, requires_grad=True
            )
            a64 = segment_envelope_gated_softmax(
                log64, env64, dst, 1, z_raw.double(), eps=1e-7
            )
            r1_e, r1_l = torch.autograd.grad(
                a64.sum(), (env64, log64), create_graph=True
            )
            (r2_e,) = torch.autograd.grad(r1_e.sum() + r1_l.sum(), env64)
            torch.testing.assert_close(g1_e.double(), r1_e, rtol=1e-5, atol=0)
            torch.testing.assert_close(g2_e.double(), r2_e, rtol=1e-5, atol=0)

    # Muted edges keep zero weight and zero finite derivatives.
    zero_env = torch.tensor([0.0], dtype=torch.float32, requires_grad=True)
    logits = torch.tensor([[[1.0]]], dtype=torch.float32, requires_grad=True)
    alpha0 = segment_envelope_gated_softmax(logits, zero_env, dst, 1, z_raw, eps=1e-7)
    (g1_0,) = torch.autograd.grad(alpha0.sum(), zero_env, create_graph=True)
    (g2_0,) = torch.autograd.grad(g1_0.sum(), zero_env)
    assert alpha0.item() == 0.0 and g1_0.item() == 0.0 and g2_0.item() == 0.0

    # Compiled tracing preserves the shift stop-gradient in both the dpmodel
    # path and the Triton reference fallback so scatter_reduce stays out of
    # compiled first- and second-order graphs.
    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
        _segment_softmax_reference,
    )
    from deepmd.execution.programs.compiler import (
        TensorProgram,
    )
    from deepmd.execution.programs.executor import (
        ModelExecutor,
    )
    from deepmd.execution.programs.graph import (
        forward_graph,
    )

    from .....cases.models.dpa4 import (
        single_block_config,
    )

    dst2 = torch.tensor([0, 0], dtype=torch.int64)
    z_low = torch.tensor([[-5.0]], dtype=torch.float32, requires_grad=True)
    env2 = torch.tensor([1e-17, 1e-18], dtype=torch.float32, requires_grad=True)
    log2 = torch.tensor([[[80.0]], [[70.0]]], dtype=torch.float32, requires_grad=True)

    def traced_dpmodel(
        lg: torch.Tensor, ev: torch.Tensor, zr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = segment_envelope_gated_softmax(lg, ev, dst2, 1, zr, eps=1e-7)
        ge, gl = torch.autograd.grad(alpha.sum(), (ev, lg), create_graph=True)
        return alpha, ge, gl

    def traced_triton_ref(
        lg: torch.Tensor, ev: torch.Tensor, zr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        null_logit = torch.log(torch.nn.functional.softplus(zr).reshape(1) + 1e-7)
        alpha, _ = _segment_softmax_reference(lg.reshape(2, 1), ev, null_logit, dst2, 1)
        ge, gl = torch.autograd.grad(alpha.sum(), (ev, lg), create_graph=True)
        return alpha, ge, gl

    def identity_compiler(
        graph: torch.fx.GraphModule,
        /,
        *,
        device: torch.device,
        training: bool,
        direction_arg: int | None,
    ) -> torch.fx.GraphModule:
        return graph

    for fn in (traced_dpmodel, traced_triton_ref):
        diff_graph = TensorProgram(fn, (log2, env2, z_low), joint=False).compile(
            identity_compiler,
            device=log2.device,
            training=True,
        )
        assert any(
            n.op == "call_function" and n.target is torch.ops.aten.detach.default
            for n in diff_graph.graph.nodes
        )
        _, ge_e, gl_e = fn(log2, env2, z_low)
        _, ge_c, gl_c = diff_graph(log2, env2, z_low)
        g2_e = torch.autograd.grad(ge_e.sum() + gl_e.sum(), (env2, z_low))
        g2_c = torch.autograd.grad(ge_c.sum() + gl_c.sum(), (env2, z_low))
        torch.testing.assert_close(g2_c, g2_e, rtol=0, atol=0)

    # Real compiled DPA4 force training must keep ScatterReduceBackward0 out of
    # the force-loss autograd graph, matching eager execution.
    cfg = single_block_config()
    cfg["descriptor"]["precision"] = "float32"
    cfg["fitting_net"]["precision"] = "float32"
    model = get_model(cfg).cpu().train(True)
    with torch.no_grad():
        for param in model.parameters():
            if param.abs().max() == 0:
                param.fill_(0.05)
    coord3 = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.2]]], dtype=torch.float64
    )
    atype3 = torch.tensor([[0, 1, 0]], dtype=torch.int64)
    executor = ModelExecutor(model, compiler=identity_compiler)
    out_comp = forward_graph(
        model,
        coord3,
        atype=atype3,
        request=frozenset({"energy", "force"}),
        executor=executor,
    )
    visited: set[Any] = set()
    stack = [out_comp["force"].grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        visited.add(node)
        assert "ScatterReduce" not in type(node).__name__
        for nxt, _ in node.next_functions:
            if nxt is not None:
                stack.append(nxt)


def test_edge_cartesian_float16_small_eps_stays_finite() -> None:
    """Half-precision blocks retain compute-precision edge_vec and avoid NaN norms."""
    import torch

    from deepmd.dpmodel.neighbor.graph import (
        build_neighbor_graph,
    )
    from deepmd.execution.descriptors.dpa4 import (
        DescrptDPA4,
    )

    cache = _edge_cache_from_arrays(
        type_ebed=np.zeros((2, 4), dtype=np.float32),
        edge_index=np.array([[1, 0], [0, 1]], dtype=np.int64),
        edge_vec=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32),
        edge_mask=np.array([True, True]),
        compute_dtype=np.float32,
        eps=1e-8,
        deg_norm_floor=0.25,
        read_distance=None,
        edge_envelope=lambda r: np.ones_like(r),
        radial_basis=lambda r: np.ones((r.shape[0], 2), dtype=r.dtype),
        random_gamma=False,
        wigner_calc=None,
    )
    assert edge_cache_to_dtype(cache, np.float16).edge_vec.dtype == np.float32

    desc = (
        DescrptDPA4(
            rcut=4.0,
            ntypes=2,
            channels=8,
            lmax=1,
            n_blocks=1,
            edge_cartesian=True,
            precision="float16",
            eps=1e-8,
            seed=7,
        )
        .cpu()
        .eval()
    )
    for separation in (0.0, 1e-9):
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [separation, 0.0, 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        atype = torch.tensor([[0, 1]], dtype=torch.int64)
        graph = build_neighbor_graph(coord, atype, None, 4.0)
        out = desc.call_graph(graph, atype.reshape(-1)).invariant
        (grad,) = torch.autograd.grad(out.sum(), coord)
        assert torch.isfinite(out).all()
        assert torch.isfinite(grad).all()


def test_wigner_monomial_coefficients_rejects_out_of_range_degree() -> None:
    """Monomial Wigner tables reject degrees outside their supported range."""
    from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
        wigner_monomial_coefficients,
    )

    for bad_degree in (-1, 11):
        with pytest.raises(ValueError, match="Monomial Wigner tables"):
            wigner_monomial_coefficients(bad_degree)
