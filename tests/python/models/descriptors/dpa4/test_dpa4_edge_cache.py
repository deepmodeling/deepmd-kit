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
from deepmd.dpmodel.descriptor.dpa4_nn.radial import (
    RadialBasis,
)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bessel_curvature_at_contact(precision: str) -> None:
    """The Bessel limit sin(kr)/r has first derivative zero and curvature -k³/3."""
    import torch

    basis = RadialBasis(6.0, n_radial=1, exponent=0, precision=precision)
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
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
