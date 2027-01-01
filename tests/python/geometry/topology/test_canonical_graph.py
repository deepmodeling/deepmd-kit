# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    append_isolated_frames,
)
from deepmd.execution.geometry.batch import (
    build_ragged_neighbor_graph,
)
from deepmd.execution.geometry.compact import (
    INT32_MAX,
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
    canonical_graph_from_pairs,
    canonical_index_bytes,
    canonical_index_values,
    canonical_index_words,
    neighbor_graph_from_canonical,
    validate_canonical_graph_shapes,
    validate_reciprocal_canonical_graph,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.execution.search import nvalchemi_ragged as ragged_nv_graph
from deepmd.execution.search import vesin as vesin_builder
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.execution.search.nvalchemi_availability import (
    is_nv_available,
)
from deepmd.execution.search.vesin import (
    VesinNeighborSearch,
    is_vesin_torch_available,
)
from tests.cases.data.graphs import (
    graph_system,
)
from tests.support.execution.edges import (
    assert_canonical_edges,
)
from tests.support.pytest.targets import (
    DEVICES,
)


def _generic_graph(physical_edge_count: int) -> NeighborGraph:
    storage_count = physical_edge_count + 2
    edge_index = torch.zeros((2, storage_count), dtype=torch.int64)
    edge_vec = torch.zeros((storage_count, 3), dtype=torch.float64)
    edge_mask = torch.zeros(storage_count, dtype=torch.bool)
    if physical_edge_count:
        edge_mask[:physical_edge_count] = True
        edge_index[0, :physical_edge_count] = 0
        edge_index[1, :physical_edge_count] = 0
        edge_vec[:physical_edge_count, 0] = 1.5
    row_ptr = torch.tensor([0, physical_edge_count], dtype=torch.int64)
    return NeighborGraph(
        n_node=torch.tensor([1], dtype=torch.int64),
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        n_local=torch.tensor([1], dtype=torch.int64),
        destination_order=torch.arange(storage_count, dtype=torch.int64),
        destination_row_ptr=row_ptr,
        source_order=torch.arange(storage_count, dtype=torch.int64),
        source_row_ptr=row_ptr.clone(),
        destination_sorted=True,
    )


@pytest.mark.parametrize("physical_edge_count", [0, 1])
def test_storage_guards_remain_outside_csr(physical_edge_count: int) -> None:
    compact = canonical_graph_from_neighbor_graph(_generic_graph(physical_edge_count))
    assert compact.source.shape == (2,)
    assert compact.edge_vec.shape == (2, 3)
    assert compact.source_order.shape == (2,)
    assert compact.source.dtype == torch.uint32
    assert compact.source_order.dtype == torch.int64
    assert int(compact.destination_row_ptr[-1]) == physical_edge_count
    assert int(compact.source_row_ptr[-1]) == physical_edge_count
    validate_canonical_graph_shapes(compact, 1)


def test_global_counts_survive_graph_conversion_without_changing_ownership() -> None:
    """Each frame uses its global count independently of rank-local ownership."""
    counts = torch.tensor([2, 3, 4, 5])
    owned = torch.tensor([0, 2, 3, 0])
    global_atoms = torch.tensor([8, 0, -1, 0])
    empty = torch.empty(0, dtype=torch.int64)
    graph = canonical_graph_from_pairs(empty, empty, torch.empty(0, 3), counts, 14)
    graph = replace(graph, n_local=owned, n_global=global_atoms)
    view = neighbor_graph_from_canonical(graph, 14)
    torch.testing.assert_close(view.n_global, global_atoms)
    torch.testing.assert_close(view.n_local, owned)
    compact = canonical_graph_from_neighbor_graph(view)
    torch.testing.assert_close(compact.n_global, global_atoms)
    torch.testing.assert_close(compact.n_local, owned)
    extended = append_isolated_frames(view, 14, 2)
    torch.testing.assert_close(extended.n_global, torch.tensor([8, 0, -1, 0, 0, 1, 1]))

    with pytest.raises(ValueError, match="n_global"):
        validate_canonical_graph_shapes(replace(graph, n_global=global_atoms[:1]), 14)


def test_reciprocity_checks_periodic_images_and_duplicate_counts() -> None:
    center = torch.tensor([0, 0, 1, 1, 0, 0])
    source = torch.tensor([1, 1, 0, 0, 0, 0])
    vector = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0],
        ]
    )
    for count in (0, 4, 6):
        graph = canonical_graph_from_pairs(
            center[:count], source[:count], vector[:count], torch.tensor([2]), 2
        )
        validate_reciprocal_canonical_graph(graph)
    for count in (1, 3, 5):
        graph = canonical_graph_from_pairs(
            center[:count], source[:count], vector[:count], torch.tensor([2]), 2
        )
        with pytest.raises(ValueError, match="bidirectional"):
            validate_reciprocal_canonical_graph(graph)
    vector[2] = vector[3]
    graph = canonical_graph_from_pairs(center, source, vector, torch.tensor([2]), 2)
    with pytest.raises(ValueError, match="bidirectional"):
        validate_reciprocal_canonical_graph(graph)


@pytest.mark.parametrize("device", DEVICES)
def test_periodic_self_images_need_no_host_vector_matching(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    coord = torch.zeros(4, 1, 3, dtype=torch.float64, device=device)
    types = torch.zeros(4, 1, dtype=torch.int64, device=device)
    box = 1.5 * torch.eye(3, dtype=torch.float64, device=device).repeat(4, 1, 1)
    neighbor = build_neighbor_graph(coord, types, box, 2.0, canonicalize=True)
    graph = canonical_graph_from_neighbor_graph(
        replace(neighbor, n_local=neighbor.n_node)
    )
    with mock.patch.object(
        torch.Tensor, "cpu", side_effect=AssertionError("host transfer")
    ):
        validate_reciprocal_canonical_graph(graph)


@pytest.mark.parametrize("device", DEVICES)
def test_only_ambiguous_image_groups_reach_host_matching(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    # The first edge matches either reverse edge, the second only the first.
    center = torch.tensor([0, 0, 1, 1, 2, 3, 4, 4], device=device)
    source = torch.tensor([1, 1, 0, 0, 3, 2, 4, 4], device=device)
    vector = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [1e-7, 2e-6, 1.0],
            [0.0, -1e-6, -1.0],
            [-1e-7, 1e-6, -1.0],
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        device=device,
    )
    graph = canonical_graph_from_pairs(
        center, source, vector, torch.tensor([5], device=device), 5
    )
    cpu = torch.Tensor.cpu
    transfers = []

    def record_transfer(tensor: torch.Tensor) -> torch.Tensor:
        transfers.append(tuple(tensor.shape))
        return cpu(tensor)

    with mock.patch.object(torch.Tensor, "cpu", record_transfer):
        validate_reciprocal_canonical_graph(graph)
    assert [shape for shape in transfers if len(shape) == 2] == [(4, 3), (4, 3)]


@pytest.mark.parametrize("index_dtype", [torch.uint32, torch.int64])
def test_edge_storage_range_is_independent_of_node_width(
    index_dtype: torch.dtype,
) -> None:
    storage_count = 1 << 32
    graph = CanonicalGraph(
        n_node=torch.empty(1, dtype=torch.int64, device="meta"),
        n_local=torch.empty(1, dtype=torch.int64, device="meta"),
        source=torch.empty(storage_count, dtype=index_dtype, device="meta"),
        edge_vec=torch.empty(
            storage_count,
            3,
            dtype=torch.float32,
            device="meta",
        ),
        destination_row_ptr=torch.empty(2, dtype=torch.int64, device="meta"),
        source_row_ptr=torch.empty(2, dtype=torch.int64, device="meta"),
        source_order=torch.empty(
            storage_count,
            dtype=torch.int64,
            device="meta",
        ),
    )
    validate_canonical_graph_shapes(graph, 1)


@pytest.mark.parametrize(
    "node_count, expected_dtype",
    [(INT32_MAX + 1, torch.uint32), (INT32_MAX + 2, torch.int64)],
)
def test_pairs_choose_width_from_node_extent(
    node_count: int, expected_dtype: torch.dtype
) -> None:
    graph = canonical_graph_from_pairs(
        torch.empty(2, dtype=torch.int64, device="meta"),
        torch.empty(2, dtype=torch.int64, device="meta"),
        torch.empty(2, 3, dtype=torch.float32, device="meta"),
        torch.empty(1, dtype=torch.int64, device="meta"),
        node_count,
    )
    assert graph.source.dtype == expected_dtype
    assert graph.source_order.dtype == torch.int64
    validate_canonical_graph_shapes(graph, node_count)
    carrier = torch.empty((2, 4), device="meta", dtype=torch.uint8)
    narrow = replace(graph, source=carrier)
    if expected_dtype == torch.int64:
        with pytest.raises(ValueError, match="nodes require int64"):
            validate_canonical_graph_shapes(narrow, node_count)
    else:
        validate_canonical_graph_shapes(narrow, node_count)


@pytest.mark.parametrize("dtype", [torch.uint32, torch.int32, torch.int64])
def test_index_byte_carrier_preserves_words_without_copy(dtype: torch.dtype) -> None:
    values = [0, 7, (1 << 40) + 123] if dtype == torch.int64 else [0, 7, INT32_MAX]
    index = torch.tensor(values, dtype=dtype)
    storage = canonical_index_bytes(index)
    restored = canonical_index_words(storage)
    assert storage.shape == (3, index.element_size())
    assert storage.data_ptr() == restored.data_ptr() == index.data_ptr()
    torch.testing.assert_close(
        restored.to(torch.int64), index.to(torch.int64), atol=0, rtol=0
    )
    for carrier in (storage, index):
        torch.testing.assert_close(
            canonical_index_values(carrier), index.to(torch.int64), atol=0, rtol=0
        )


def test_canonical_carrier_requires_a_valid_index_width() -> None:
    graph = canonical_graph_from_neighbor_graph(_generic_graph(2))
    source = torch.zeros((2, 5), dtype=torch.uint8)
    with pytest.raises(ValueError, match="word width"):
        validate_canonical_graph_shapes(replace(graph, source=source), 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("edge_count", [0, 1, 5])
def test_pairs_preserve_geometry_and_both_csr_views(
    device: str, edge_count: int
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    center = torch.tensor([3, 1, 0, 3, 1], device=device)[:edge_count]
    source = torch.tensor([2, 0, 1, 2, 1], device=device)[:edge_count]
    vectors = torch.arange(15, dtype=torch.float64, device=device).reshape(5, 3)
    graph = canonical_graph_from_pairs(
        center,
        source,
        vectors[:edge_count],
        torch.tensor([2, 99, 2, 99], device=device)[::2],
        4,
    )
    validate_canonical_graph_shapes(graph, 4)
    assert_canonical_edges(graph, center, source, vectors[:edge_count])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("edge_count", [0, 1, 7])
def test_neighbor_graph_view_spreads_guards_over_the_nodes(
    device: str, edge_count: int
) -> None:
    """The view of a compact graph keeps every edge and its CSR views.

    The physical edges keep their endpoints and geometry. The guard slots,
    here the storage that a Kokkos build reserves past the physical edges,
    join the nodes to themselves in turn and are masked. Both CSR views are
    those that the graph builder derives from the edges and their mask.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(3)
    center = torch.randint(0, 4, (edge_count,), generator=generator).to(device)
    source = torch.randint(0, 4, (edge_count,), generator=generator).to(device)
    vectors = torch.randn(edge_count, 3, generator=generator, dtype=torch.float64)
    compact = canonical_graph_from_pairs(
        center,
        source,
        vectors.to(device),
        torch.tensor([4], dtype=torch.int64, device=device),
        4,
    )
    reserved = compact.source.shape[0]
    storage = reserved + 5
    compact = replace(
        compact,
        source=torch.cat((compact.source, compact.source.new_zeros(5))),
        edge_vec=torch.cat((compact.edge_vec, compact.edge_vec.new_zeros(5, 3))),
        source_order=torch.cat(
            (compact.source_order, torch.arange(reserved, storage, device=device))
        ),
    )
    view = neighbor_graph_from_canonical(compact, 4)
    assert view.edge_index.shape == (2, storage)
    assert view.destination_sorted
    physical = int(compact.destination_row_ptr[-1])
    slot = torch.arange(storage, device=device)
    torch.testing.assert_close(view.edge_mask, slot < physical)
    torch.testing.assert_close(view.edge_vec[:physical], compact.edge_vec[:physical])
    torch.testing.assert_close(
        view.edge_index[0, :physical], compact.source[:physical].to(torch.int64)
    )
    torch.testing.assert_close(
        view.edge_index[1, :physical],
        torch.repeat_interleave(
            torch.arange(4, device=device), compact.destination_row_ptr.diff()
        ),
    )
    torch.testing.assert_close(
        view.edge_index[:, physical:], (slot[physical:] % 4).expand(2, -1)
    )
    from deepmd.execution.kernels.dpa4.topology import (
        canonical_slot_csr,
    )

    slot_views = canonical_slot_csr(view)
    for endpoint, key in zip(("src", "dst"), view.edge_index, strict=True):
        order, ptr = slot_views[endpoint]
        torch.testing.assert_close(order, torch.argsort(key, stable=True))
        torch.testing.assert_close(ptr.diff(), torch.bincount(key, minlength=4))
    rebuilt = attach_edge_csr(view, 4, destination_sorted=True)
    for name in (
        "destination_order",
        "destination_row_ptr",
        "source_order",
        "source_row_ptr",
    ):
        torch.testing.assert_close(getattr(view, name), getattr(rebuilt, name))


@pytest.mark.parametrize(
    ("nodes", "count"),
    [(1, 0), (1, 1), (1, 2), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)],
)
def test_omitting_source_csr_preserves_the_physical_graph(
    nodes: int, count: int
) -> None:
    """For one node, a full source CSR and its placeholder can have identical shapes."""
    if nodes == 1:
        center = source = torch.zeros(count, dtype=torch.int64)
        vectors = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    else:
        center = torch.tensor([0, 0, 1, 2][:count], dtype=torch.int64)
        source = torch.tensor([1, 2, 2, 0][:count], dtype=torch.int64)
        vectors = [[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0], [0, 0, 1]]
    vec = torch.tensor(vectors[:count], dtype=torch.float64).reshape(count, 3)
    n_node = torch.tensor([nodes])
    full = canonical_graph_from_pairs(center, source, vec, n_node, nodes)
    lean = canonical_graph_from_pairs(
        center, source, vec, n_node, nodes, with_source_csr=False
    )
    for field in ("n_node", "n_local", "source", "edge_vec", "destination_row_ptr"):
        torch.testing.assert_close(
            getattr(full, field), getattr(lean, field), rtol=0, atol=0
        )
    for tensor in (lean.source_row_ptr, lean.source_order):
        assert tensor.dtype == torch.int64
        assert tensor.shape == (2,)
        assert tensor.device == lean.source.device
        assert tensor.is_contiguous()
        torch.testing.assert_close(tensor, torch.zeros(2, dtype=torch.int64))
    assert lean.source.shape == (max(count, 2),)
    assert lean.edge_vec.shape == (max(count, 2), 3)
    assert int(lean.destination_row_ptr[-1]) == count
    if nodes == 1 and count == 2:
        assert full.source_order.tolist() == [0, 1]
        assert full.source_row_ptr.tolist() == [0, 2]
    validate_canonical_graph_shapes(full, nodes)
    validate_canonical_graph_shapes(lean, nodes)


@pytest.mark.parametrize("reciprocal", [False, True])
def test_multi_frame_and_reciprocity_without_source_csr(reciprocal: bool) -> None:
    """Multi-frame node counts and reciprocal validation ignore placeholder CSR."""
    n_node = torch.tensor([2, 2], dtype=torch.int64)
    center = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    source = torch.tensor([1, 0, 3, 2], dtype=torch.int64)
    vec = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=torch.float64,
    )
    if not reciprocal:
        center, source, vec = center[:3], source[:3], vec[:3]
    lean = canonical_graph_from_pairs(
        center, source, vec, n_node, 4, with_source_csr=False
    )
    assert lean.source_row_ptr.tolist() == [0, 0]
    assert lean.source_order.tolist() == [0, 0]
    torch.testing.assert_close(lean.n_node, n_node, rtol=0, atol=0)
    if reciprocal:
        validate_reciprocal_canonical_graph(lean)
    else:
        with pytest.raises(ValueError, match="bidirectional"):
            validate_reciprocal_canonical_graph(lean)


_REQUIRES_CUDA_NV = pytest.mark.skipif(
    not is_nv_available("cuda"),
    reason="ragged NV graph parity tests require CUDA + nvalchemi-toolkit-ops",
)

_REQUIRES_CUDA_OPS = pytest.mark.skipif(
    not (
        is_nvidia("cuda")
        and torch.cuda.is_available()
        and ragged_nv_graph.has_ragged_kernels()
    ),
    reason="requires CUDA + compiled ragged neighbor kernels",
)


@pytest.mark.cuda_ci
@_REQUIRES_CUDA_OPS
@_REQUIRES_CUDA_NV
def test_compact_nv_preserves_images_and_empty_frame_offsets() -> None:
    """Both periodic self images and the final frame survive CSR omission."""
    coord = torch.zeros((3, 3), dtype=torch.float64, device="cuda")
    coord[2, 0] = 1.0
    box = torch.eye(3, dtype=coord.dtype, device=coord.device).repeat(3, 1, 1) * 8
    box[0, 0, 0] = 2.0
    counts = torch.tensor([1, 0, 2], device=coord.device)
    atype = torch.zeros(len(coord), dtype=torch.int64, device=coord.device)
    edges = build_ragged_neighbor_graph("nv", coord, atype, counts, box, 2.1, None)
    source, center = edges.edge_index[:, edges.edge_mask]
    for with_source_csr in (False, True):
        graph = canonical_graph_from_pairs(
            center,
            source,
            edges.edge_vec[edges.edge_mask],
            edges.n_node,
            len(coord),
            with_source_csr=with_source_csr,
        )
        assert graph.n_node.tolist() == [1, 0, 2]
        assert graph.source.tolist() == [0, 0, 2, 1]
        assert graph.destination_row_ptr.tolist() == [0, 2, 3, 4]
        assert sorted(graph.edge_vec[:2, 0].tolist()) == [-2.0, 2.0]
        assert graph.edge_vec[2:, 0].tolist() == [1.0, -1.0]
        assert not torch.count_nonzero(graph.edge_vec[:, 1:])
        if with_source_csr:
            assert graph.source_row_ptr.tolist() == [0, 2, 3, 4]
            assert graph.source_order.tolist() == [0, 1, 3, 2]
        else:
            assert graph.source_row_ptr.tolist() == [0, 0]
            assert graph.source_order.tolist() == [0, 0]


def _requires_vesin(device: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(
        not is_vesin_torch_available(device), reason=f"Vesin unavailable on {device}"
    )


_DEVICES = [
    pytest.param("cpu", marks=(pytest.mark.cpu_ci, _requires_vesin("cpu"))),
    pytest.param("cuda", marks=(pytest.mark.cuda_ci, _requires_vesin("cuda"))),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("periodic", "nloc", "nframes"),
    [
        (False, 0, 1),
        (True, 0, 2),
        (True, 1, 1),
        (False, 1, 2),
        (False, 4, 1),
        (True, 4, 1),
        (False, 4, 2),
        (True, 4, 2),
    ],
)
def test_canonical_vesin_matches_dense(
    device: str, periodic: bool, nloc: int, nframes: int
) -> None:
    coord, atype, box = graph_system(periodic)
    coord = coord[:nloc].unsqueeze(0).repeat(nframes, 1, 1).to(device)
    atype = atype[:, :nloc].repeat(nframes, 1).to(device)
    box = box.unsqueeze(0).repeat(nframes, 1, 1).to(device) if periodic else None
    if nloc == 4:
        atype[0, 1] = -1
        if periodic and nframes == 2:
            # The pair crosses more cells than a signed 32-bit lattice index can encode.
            box[0] = 8 * torch.eye(3, dtype=coord.dtype, device=device)
            coord[0, 0] = coord.new_tensor([-8589934592, 0, 0])
            coord[0, 2] = coord.new_tensor([8589934592.25, 0, 0])
    # Sorted frame blocks remain destination-major after masking and offsets.
    search = VesinNeighborSearch(sorted=nframes > 1)
    for step in range(3 if nloc else 1):
        points = coord.clone()
        if nloc:
            points[-1, 0, 0] += step * 0.3
        with mock.patch.object(search, "compute", wraps=search.compute) as compute:
            edges = vesin_builder.build_neighbor_graph_vesin(
                points, atype, box, 2.0, search=search, canonicalize=True
            )
        actual = canonical_graph_from_neighbor_graph(
            replace(edges, n_local=edges.n_node)
        )
        assert [len(call.args[0]) for call in compute.call_args_list] == [
            count for count in (atype >= 0).sum(1).tolist() if count
        ]
        reference = build_neighbor_graph(points, atype, box, 2.0, canonicalize=True)
        validate_canonical_graph_shapes(actual, nframes * nloc)
        torch.testing.assert_close(actual.n_node, reference.n_node)
        source, center = reference.edge_index[:, reference.edge_mask]
        assert_canonical_edges(
            actual,
            center,
            source,
            reference.edge_vec[reference.edge_mask],
            tolerance=1e-6,
        )
