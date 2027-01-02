# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import (
    replace,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    EdgeCache,
    _edge_cache_from_arrays,
    apply_edge_mask,
    edge_cache_to_dtype,
    node_rows,
    restrict_edge_cache,
)
from deepmd.dpmodel.descriptor.embedding.radial import (
    RadialBasis,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_displacement_precision_controls_radius_and_node_sums(
    dtype: torch.dtype,
) -> None:
    """Half-ulp contributions survive the reduction only in the wider geometry."""
    vectors = torch.tensor(
        [[1 + 3 * 2**-26, 2**-12, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype
    )
    cache = _edge_cache_from_arrays(
        type_ebed=torch.ones(4, 1, dtype=torch.float32),
        edge_index=torch.tensor([[1, 2, 3], [0, 0, 0]]),
        edge_vec=vectors,
        edge_mask=torch.ones(3, dtype=torch.bool),
        compute_dtype=torch.float32,
        eps=1e-7,
        deg_norm_floor=1.0,
        read_distance=None,
        edge_envelope=lambda r: r.new_tensor([[1.0], [2**-12], [2**-12]]),
        radial_basis=lambda r: r,
        random_gamma=False,
        wigner_calc=None,
    )
    # Rounding the first displacement component before taking the norm
    # removes its increment. Each small squared envelope is half an ulp at 1.
    expected = 1 + 2**-23 if dtype == torch.float64 else 1.0
    assert cache.edge_len.dtype == cache.deg.dtype == torch.float32
    assert cache.edge_len[0, 0] == expected
    assert cache.deg[0] == expected
    nodes = torch.ones_like(cache.deg, requires_grad=True)
    edges = node_rows(nodes, cache.dst, cache.accumulation_dtype)
    (grad,) = torch.autograd.grad(edges, nodes, cache.edge_env[:, 0].square())
    torch.testing.assert_close(grad, cache.deg, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["bessel", "gaussian"])
def test_block_radii_and_frequency_gradients(family: str) -> None:
    """Select physical edges before regularizing and rounding radial features."""
    envelope = C3CutoffEnvelope(4.0)
    basis = RadialBasis(4.0, family, precision="float32").cpu()
    # Both inner neighbors round to 3 in FP32. Regularization alone moves
    # the second across the boundary even in FP64.
    radius = torch.tensor(
        [1.23456789, 3 - 2**-25, 3 - 2**-51, 3.0, 1.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    cache = _edge_cache_from_arrays(
        type_ebed=torch.ones(6, 1, dtype=torch.float32),
        edge_index=torch.tensor([[1, 2, 3, 4, 5], [0, 0, 0, 0, 0]]),
        edge_vec=torch.nn.functional.pad(radius[:, None], (0, 2)),
        edge_mask=torch.tensor([True, True, True, True, False]),
        compute_dtype=torch.float32,
        eps=1e-7,
        deg_norm_floor=1.0,
        variable_cutoffs=True,
        read_distance=None,
        edge_envelope=envelope,
        radial_basis=basis,
        random_gamma=False,
        wigner_calc=None,
    )
    local = restrict_edge_cache(
        cache, 3.0, deg_norm_floor=1.0, edge_envelope=envelope, radial_basis=basis
    )
    torch.testing.assert_close(local.src, torch.tensor([1, 2, 3, 0, 0]))
    masked = replace(cache, edge_mask=cache.src != 2)
    restricted = restrict_edge_cache(
        apply_edge_mask(masked),
        3.0,
        deg_norm_floor=1.0,
        edge_envelope=envelope,
        radial_basis=basis,
    )
    torch.testing.assert_close(restricted.src, torch.tensor([1, 3, 0, 0]))

    def mixed(value: torch.Tensor) -> torch.Tensor:
        (slope,) = torch.autograd.grad(value.sum(), radius, create_graph=True)
        return torch.autograd.grad(slope.sum(), basis.adam_freqs)[0]

    for edges, cutoff, count in ((cache, 4.0, 4), (local, 3.0, 3)):
        r = torch.sqrt(radius[:count, None].square() + 1e-14)
        expected = (envelope(r, rcut=cutoff).float(), basis(r, rcut=cutoff).float())
        actual = (edges.edge_env[:count], edges.edge_rbf[:count])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(mixed(actual[1]), mixed(expected[1]), rtol=0, atol=0)
        assert not edges.edge_env[count:].any()
        assert not edges.edge_rbf[count:].any()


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
        variable_cutoffs=True,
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


def test_edge_cartesian_float16_small_eps_stays_finite() -> None:
    """Half-precision blocks retain compute-precision edge_vec and avoid NaN norms."""
    import torch

    from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
        DescrptDPA4,
    )
    from deepmd.execution.search.dense import (
        build_neighbor_graph,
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


def test_reference_gamma() -> None:
    """An explicit roll reproduces the draw without advancing the stream."""
    rng = np.random.default_rng(43)
    expected = np.random.default_rng(43)
    options = {
        "type_ebed": np.ones((3, 1)),
        "edge_index": np.array([[1, 2, 0], [0, 0, 1]]),
        "edge_vec": np.eye(3),
        "edge_mask": np.ones(3, dtype=bool),
        "compute_dtype": np.float64,
        "eps": 1.0e-12,
        "deg_norm_floor": 1.0,
        "read_distance": None,
        "edge_envelope": np.ones_like,
        "radial_basis": np.ones_like,
        "random_gamma": True,
        "wigner_calc": None,
        "need_quaternion": True,
        "rng": rng,
    }
    sampled = _edge_cache_from_arrays(**options)
    gamma = expected.random(3) * (2 * np.pi)
    pinned = _edge_cache_from_arrays(**options, gamma=gamma)
    assert sampled.edge_quat.shape == (3, 4)
    np.testing.assert_array_equal(sampled.edge_quat, pinned.edge_quat)
    assert rng.random() == expected.random()
