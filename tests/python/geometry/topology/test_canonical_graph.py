# SPDX-License-Identifier: LGPL-3.0-or-later
from dataclasses import (
    replace,
)
from unittest import (
    mock,
)

import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    append_isolated_frames,
    attach_edge_csr,
    build_neighbor_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    INT32_MAX,
    BorderPlan,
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
    torch.testing.assert_close(view.global_count, torch.tensor([8, 2, 3, 5]))
    torch.testing.assert_close(view.n_local, owned)
    local = replace(view, n_global=None)
    torch.testing.assert_close(local.global_count, torch.tensor([2, 2, 3, 5]))
    torch.testing.assert_close(replace(local, n_local=None).global_count, counts)
    compact = canonical_graph_from_neighbor_graph(view)
    torch.testing.assert_close(compact.n_global, global_atoms)
    torch.testing.assert_close(compact.n_local, owned)
    extended = append_isolated_frames(view, 14, 2)
    torch.testing.assert_close(
        extended.global_count, torch.tensor([8, 2, 3, 5, 0, 1, 1])
    )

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


def test_reciprocity_matching_accepts_periodic_roundoff() -> None:
    graph = canonical_graph_from_pairs(
        torch.tensor([0, 0, 1, 1]),
        torch.tensor([1, 1, 0, 0]),
        torch.tensor(
            [[1e-7, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -1.0, 0.0], [-1e-7, -2.0, 0.0]]
        ),
        torch.tensor([2]),
        2,
    )
    validate_reciprocal_canonical_graph(graph)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_periodic_self_images_are_matched_without_host_transfers(device: str) -> None:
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_only_ambiguous_image_groups_reach_host_matching(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    center = torch.tensor([0, 0, 1, 1, 2, 3, 4, 4], device=device)
    source = torch.tensor([1, 1, 0, 0, 3, 2, 4, 4], device=device)
    vector = torch.tensor(
        [
            [1e-7, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -1.0, 0.0],
            [-1e-7, -2.0, 0.0],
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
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
    torch.testing.assert_close(
        graph.destination_row_ptr.diff(), torch.bincount(center, minlength=4)
    )
    torch.testing.assert_close(
        graph.source_row_ptr.diff(), torch.bincount(source, minlength=4)
    )
    destination = torch.repeat_interleave(
        torch.arange(4, device=device), graph.destination_row_ptr.diff()
    )
    payload = (
        torch.cat(
            (
                destination[:, None],
                graph.source[:edge_count].to(torch.int64)[:, None],
                graph.edge_vec[:edge_count],
            ),
            dim=1,
        )
        .cpu()
        .tolist()
    )
    expected = (
        torch.cat((center[:, None], source[:, None], vectors[:edge_count]), dim=1)
        .cpu()
        .tolist()
    )
    assert sorted(payload) == sorted(expected)
    by_source = graph.source.to(torch.int64).index_select(
        0, graph.source_order[:edge_count].to(torch.int64)
    )
    torch.testing.assert_close(
        by_source,
        torch.repeat_interleave(
            torch.arange(4, device=device), graph.source_row_ptr.diff()
        ),
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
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
    from deepmd.execution.descriptors.dpa4_nn.edge_cache import (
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


def _border_exchange_available() -> bool:
    """Whether the loaded operator library carries the border exchange."""
    import deepmd.execution.runtime.cxx_op  # noqa: F401

    return hasattr(torch.ops.deepmd, "border_exchange")


def _border_plan(device: str) -> tuple[BorderPlan, torch.Tensor]:
    """A plan of three self swaps whose last forwards a row the first received.

    Returns the plan of a node set of four owned rows and four halo rows, and
    the row every row of that set holds after the exchange.
    """
    plan = BorderPlan(
        send_nodes=torch.tensor([1, 3, 0, 4], dtype=torch.int32, device=device),
        swaps=torch.tensor(
            [[0, 0, 2, 2, 4], [0, 0, 1, 1, 6], [0, 0, 1, 1, 7]], dtype=torch.int32
        ),
        communicator=torch.zeros(1, dtype=torch.int64),
    )
    return plan, torch.tensor([0, 1, 2, 3, 1, 3, 0, 1], device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_border_exchange_refreshes_halo_rows_and_returns_their_gradient(
    device: str, dtype: torch.dtype
) -> None:
    """The exchange copies owners into halo rows; its gradient folds back.

    The halo rows take the rows of the atoms they image, an image of an image
    included, and the gradient of every halo row is added onto that atom,
    while the halo rows, whose input values the exchange overwrites, receive
    none: the exchange matches the gather by the owner of every row.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not _border_exchange_available():
        pytest.skip("the operator library lacks the border exchange")
    plan, owner = _border_plan(device)
    generator = torch.Generator(device="cpu").manual_seed(5)
    rows = torch.randn(8, 6, generator=generator, dtype=dtype).to(device)
    cotangent = torch.randn(8, 6, generator=generator, dtype=dtype).to(device)
    rows.requires_grad_(True)
    refreshed = plan.exchange(rows)
    (gradient,) = torch.autograd.grad(refreshed, rows, cotangent)
    reference_rows = rows.detach().clone().requires_grad_(True)
    reference = reference_rows[owner]
    (reference_gradient,) = torch.autograd.grad(reference, reference_rows, cotangent)
    torch.testing.assert_close(refreshed, reference, rtol=0, atol=0)
    torch.testing.assert_close(gradient, reference_gradient)
    assert bool((gradient[4:] == 0).all())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prepared_border_forwards_only_demanded_images(
    device: str, dtype: torch.dtype
) -> None:
    """A corner image needs both intermediate ghosts in earlier swaps."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not _border_exchange_available():
        pytest.skip("the operator library lacks the border exchange")
    send = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32, device=device)
    table = torch.tensor(
        [[0, 0, 2, 2, 2], [0, 0, 2, 2, 4], [0, 0, 2, 2, 6]], dtype=torch.int32
    )
    comm = torch.zeros(1, dtype=torch.int64)
    needed = torch.zeros(8, dtype=torch.int32, device=device)
    rows = torch.arange(8 * 37, dtype=dtype, device=device).reshape(8, 37)
    previous = None
    for owner in (0, 1):
        # The storage of both the send list and the mask survives a rebuild.
        needed.zero_()
        needed[6 + owner] = 1
        swaps, nccl = torch.ops.deepmd.prepare_border_exchange(
            send, table, comm, 8, needed, previous, False
        )
        assert not nccl
        plan = BorderPlan(send_nodes=send, swaps=swaps, communicator=comm)
        source = rows.clone().requires_grad_()
        result = plan.exchange(source)
        expected = rows.clone()
        expected[2 + owner :: 2] = rows[owner]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        # Every untouched image retains its incoming gradient. The two
        # forwarded images and the requested corner contribute to the owner.
        weights = rows + 1
        (gradient,) = torch.autograd.grad(result, source, weights)
        expected_gradient = weights.clone()
        expected_gradient[owner] += weights[2 + owner :: 2].sum(dim=0)
        expected_gradient[2 + owner :: 2] = 0
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
        previous = swaps
    torch.testing.assert_close(send, torch.arange(6, dtype=torch.int32, device=device))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_border_repeated_indices_and_reverse_order(device: str) -> None:
    """Duplicates require reduction and overlapping swaps add in reverse order."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if not _border_exchange_available():
        pytest.skip("the operator library lacks the border exchange")
    send = torch.tensor([0, 1, 0, 0, 1, 1], dtype=torch.int32, device=device)
    table = torch.tensor(
        [[0, 0, 4, 4, 2], [0, 0, 1, 1, 6], [0, 0, 1, 1, 7]], dtype=torch.int32
    )
    comm = torch.zeros(1, dtype=torch.int64)
    # Row zero requires stable additions within a swap. Row one requires
    # descending swap order. Reordering either sum loses its small term.
    cotangent = torch.tensor(
        [0, 0, 2**26, 1, -(2**26), 3, -(2**26), 2**26],
        dtype=torch.float32,
        device=device,
    )[:, None].expand(-1, 513)
    prepared, _ = torch.ops.deepmd.prepare_border_exchange(
        send, table, comm, 8, None, None, False
    )
    for swaps in (table, prepared):
        plan = BorderPlan(send_nodes=send, swaps=swaps, communicator=comm)
        source = torch.zeros_like(cotangent, requires_grad=True)
        (gradient,) = torch.autograd.grad(plan.exchange(source), source, cotangent)
        expected = torch.zeros_like(cotangent)
        expected[0] = 3
        expected[1] = 1
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


@pytest.mark.parametrize("accelerator", [False, True])
@pytest.mark.mpi
def test_partition_border_on_empty_and_ghost_only_ranks(accelerator: bool) -> None:
    """A ghost-only intermediary forwards demand while an empty rank stays idle."""
    if not _border_exchange_available() or not bool(torch.ops.deepmd.enable_mpi()):
        pytest.skip("MPI operators are unavailable")
    mpi = pytest.importorskip("mpi4py.MPI")
    world = mpi.COMM_WORLD
    if world.size < 4:
        pytest.skip("run with at least four MPI ranks")
    device = torch.device("cpu")
    if accelerator:
        local = world.Split_type(mpi.COMM_TYPE_SHARED)
        available = torch.cuda.device_count() >= local.size
        device = torch.device("cuda", local.rank)
        local.Free()
        if not world.allreduce(available, op=mpi.LAND):
            pytest.skip("requires one CUDA device per local rank")

    # Reverse the partition rank order so accidentally using MPI_COMM_WORLD
    # cannot deliver the expected owner. Rank 2 requests all but the first
    # row through rank 1. The resulting 256 rows exceed 512 KiB for the
    # wide features and fit a direct peer write for the FP64 forces.
    partition = world.Split(0, -world.rank)
    rank = partition.rank
    size = partition.size
    count = 257
    nodes = count if rank < 3 else 0
    send = torch.arange(count if rank < 2 else 0, dtype=torch.int32, device=device)
    first = count if rank == 0 else 0
    swaps = []
    for i in range(2):
        sent = count if rank == i else 0
        received = count if rank == i + 1 else 0
        swaps.append([(rank + 1) % size, (rank - 1) % size, sent, received, first])
        first += received
    table = torch.tensor(swaps, dtype=torch.int32)
    communicator = torch.tensor([mpi._addressof(partition)], dtype=torch.int64)
    mask = torch.zeros(nodes, dtype=torch.int32, device=device)
    rows = torch.full((nodes, 513), float(rank), device=device)
    payload = torch.arange((count - 1) * 513, device=device).view(-1, 513)
    cotangent = torch.zeros_like(rows)
    expected_gradient = torch.zeros_like(rows)
    force = torch.zeros((nodes, 3), dtype=torch.float64, device=device)
    if rank == 0:
        rows[1:] = payload
        expected_gradient[1:] = 1
        force[1:] = 2**-31
    if rank == 2:
        mask[1:] = 1
        cotangent[1:] = 1
        force[1:] = 1
    rows.requires_grad_(True)
    ops = torch.ops.deepmd

    def evaluate(plan: BorderPlan) -> tuple[torch.Tensor, ...]:
        result = plan.exchange(rows)
        (gradient,) = torch.autograd.grad(result, rows, cotangent)
        folded = force.clone()
        ops.border_accumulate_(folded, send, plan.swaps, communicator)
        return result.detach(), gradient, folded

    def check(outputs: tuple[torch.Tensor, ...], scale: int = 1) -> None:
        result, gradient, folded = outputs
        expected = rows.detach().clone()
        if rank in (1, 2):
            expected[1:] = payload * scale
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected_gradient * scale, rtol=0, atol=0)
        if rank == 0:
            torch.testing.assert_close(folded[1:], scale + force[1:], rtol=0, atol=0)
        if accelerator:
            torch.cuda.synchronize(device)

    previous = None
    for generation in range(3):
        prepared, capable = ops.prepare_border_exchange(
            send, table, communicator, nodes, mask, previous, True
        )
        plan = BorderPlan(send_nodes=send, swaps=prepared, communicator=communicator)
        previous = prepared
        check(evaluate(plan))
        if not capable:
            break
        activation = ops.activate_border_transport(prepared)
        if not activation:
            break
        # Only the middle generation can reuse warm registered packets.
        if activation == 1:
            check(evaluate(plan))
        else:
            assert activation == 2 and generation == 1
        if nodes:
            with torch.cuda.device(device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                    outputs = evaluate(plan)
                # Each replay must overwrite both directions of the warm packet.
                for scale in (2, 1):
                    if rank == 0:
                        rows.detach()[1:] = payload * scale
                    if rank == 2:
                        cotangent[1:] = scale
                        force[1:] = scale
                    graph.replay()
                    check(outputs, scale)
                graph.reset()
        partition.Barrier()
        ops.select_border_transport(prepared, False, settled=generation == 1)
        check(evaluate(plan))
    partition.Free()


@pytest.mark.mpi
def test_partition_rejects_one_invalid_border_mask() -> None:
    """A local input error must reach all ranks before demand propagation."""
    if not _border_exchange_available() or not bool(torch.ops.deepmd.enable_mpi()):
        pytest.skip("MPI operators are unavailable")
    mpi = pytest.importorskip("mpi4py.MPI")
    world = mpi.COMM_WORLD
    if world.size < 2:
        pytest.skip("run with at least two MPI ranks")
    rank = world.rank
    table = torch.tensor(
        [[(rank + 1) % world.size, (rank - 1) % world.size, 2, 2, 2]],
        dtype=torch.int32,
    )
    mask = torch.ones(3 if rank == 1 else 4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="prepare_border_exchange"):
        torch.ops.deepmd.prepare_border_exchange(
            torch.arange(2, dtype=torch.int32),
            table,
            torch.tensor([mpi._addressof(world)], dtype=torch.int64),
            4,
            mask,
            None,
            False,
        )
