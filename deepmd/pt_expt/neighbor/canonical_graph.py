# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compact canonical graph contract of the CUDA deployment of the DPA4 family."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from itertools import (
    pairwise,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

#: Lower kind of the programs that read the compact canonical graph. Fused
#: compact evaluators consume this schema directly, and the graph forward of
#: the model evaluates any other eligible model (see
#: :func:`~deepmd.pt_expt.model.graph_lower.resolve_canonical_lower`).
CANONICAL_LOWER_KIND = "dpa_canonical"

INT32_MAX = (1 << 31) - 1


def canonical_index_dtype(node_count: int) -> torch.dtype:
    """Choose node-index width; edge counts and CSR positions always use int64.

    Four-byte words retain a signed representation at native host boundaries.
    """
    return torch.uint32 if node_count <= INT32_MAX + 1 else torch.int64


def canonical_index_bytes(index: torch.Tensor) -> torch.Tensor:
    """Expose contiguous integer words as bytes with a final word-size axis."""
    return index.view(torch.uint8).reshape(*index.shape, index.element_size())


def canonical_index_words(storage: torch.Tensor) -> torch.Tensor:
    """Restore a canonical byte carrier to integer words without copying."""
    if storage.dtype != torch.uint8:
        return storage
    if storage.ndim < 2 or not storage.is_contiguous():
        raise ValueError(
            "canonical index bytes require contiguous storage and a word axis"
        )
    width = storage.shape[-1]
    if width not in (4, 8):
        raise ValueError(
            f"canonical index word width must be 4 or 8 bytes, got {width}"
        )
    dtype = torch.int64 if width == 8 else torch.uint32
    return storage.view(dtype).squeeze(-1)


def canonical_cpu_topology(
    source: torch.Tensor, destination_row_ptr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize compact endpoints, mask and destination order for CPU kernels."""
    if source.device.type != "cpu" or destination_row_ptr.device.type != "cpu":
        raise ValueError("Canonical CPU topology requires CPU inputs")
    words = canonical_index_words(source)
    count = int(destination_row_ptr[-1])
    slots = torch.arange(words.shape[0], dtype=torch.int64, device="cpu")
    # Guard slots are storage, not valid endpoints. No row index outside
    # the physical prefix may reach a gather in the reference kernels.
    index = slots.new_zeros((2, slots.numel()))
    index[0, :count] = words[:count]
    index[1, :count] = torch.repeat_interleave(
        torch.arange(destination_row_ptr.shape[0] - 1, dtype=torch.int64, device="cpu"),
        destination_row_ptr.diff(),
        output_size=count,
    )
    return index, slots < count, slots


def canonical_index_values(storage: torch.Tensor) -> torch.Tensor:
    """Read canonical index words, or their byte carrier, as int64 values.

    An exported program keeps the word width of the byte carrier dynamic,
    which no dtype view can follow; the little-endian bytes of a word combine
    arithmetically instead, so one program serves both widths.
    """
    if storage.dtype != torch.uint8:
        return storage.to(torch.int64)
    shift = 8 * torch.arange(
        storage.shape[-1], dtype=torch.int64, device=storage.device
    )
    return (storage.to(torch.int64) << shift).sum(-1)


@dataclass(frozen=True)
class CanonicalGraph:
    """Store a cutoff-compacted destination-major graph without redundant fields.

    The physical edge count is the final value of the destination row-pointer
    tensor. The storage edge axis has length at least ``max(E, 2)``; entries
    past the physical edges are guards excluded from every CSR row.

    The source CSR serves the consumers that group edges by source: the DPA1
    force assembly, the graph forward and force assembly of DPA4, and the
    source-attributed per-atom virial of DPA4C. A DPA4C graph whose caller
    declines the per-atom virial may carry two-entry placeholders in its
    place.

    Parameters
    ----------
    n_node
        Per-frame total node counts with shape ``(nf,)``, int64.
    n_local
        Per-frame owned node counts with shape ``(nf,)``, int64.
    n_global
        Optional int64 counts of owned atoms across all ranks, with shape
        ``(nf,)``. Non-positive values select the local count.
    source
        Source-node index for each edge storage slot with shape ``(S,)``,
        uint32 or int64, selected from the node extent.
        Exported programs carry these words as uint8 with shape ``(S, W)``,
        where the dynamic word width ``W`` is four or eight bytes.
    edge_vec
        Neighbor-minus-center vectors with shape ``(S, 3)``, float32.
    destination_row_ptr
        Destination CSR offsets with shape ``(N + 1,)``, int64.
    source_row_ptr
        Source CSR offsets with shape ``(N + 1,)``, int64, or a placeholder.
    source_order
        Edge storage positions grouped by source with shape ``(S,)``, int64,
        or a placeholder. This width is independent of the node indices.
    """

    n_node: torch.Tensor
    n_local: torch.Tensor
    source: torch.Tensor
    edge_vec: torch.Tensor
    destination_row_ptr: torch.Tensor
    source_row_ptr: torch.Tensor
    source_order: torch.Tensor
    n_global: torch.Tensor | None = None


@dataclass(frozen=True)
class BorderPlan:
    """Store the border plan of the node set of one domain of a decomposed frame.

    The node set holds the owned nodes first, then the halo nodes, images of
    atoms that other swaps of a LAMMPS brick decomposition deliver. A model
    whose further message-passing blocks read features of the edge sources
    refreshes the halo rows of those features from their owners with this
    plan (``source/op/pt/comm/border_exchange.h``), and evaluates the owned nodes
    alone. A node set without halo nodes carries a plan without swaps.

    Parameters
    ----------
    send_nodes
        Nodes that the swaps send, the swaps concatenated in order, with shape
        ``(M,)``, int32, on the device of the graph; entries past the rows of
        the swaps are unused.
    swaps
        Swap table with shape ``(nswap, 5)``, int32, on the CPU: the rank that
        swap ``s`` sends to, the rank it receives from, the counts of the rows
        it sends and receives, and the first halo row it receives into.
    communicator
        Address of the MPI_Comm handle of the decomposition, an int64 CPU
        tensor of one element, zero for a single process.
    """

    send_nodes: torch.Tensor
    swaps: torch.Tensor
    communicator: torch.Tensor

    @classmethod
    def single_domain(cls, device: torch.device) -> BorderPlan:
        """Return the plan of a node set without halo nodes."""
        return cls(
            send_nodes=torch.zeros(2, dtype=torch.int32, device=device),
            swaps=torch.zeros(0, 5, dtype=torch.int32, device="cpu"),
            communicator=torch.zeros(1, dtype=torch.int64, device="cpu"),
        )

    def exchange(self, rows: torch.Tensor) -> torch.Tensor:
        """Refresh the halo rows of a node feature from their owners.

        The exchange is differentiable: its backward adds the gradient of
        every halo row onto the row of the atom it images, on the rank that
        owns it, and leaves none on the halo rows.

        Parameters
        ----------
        rows
            Node feature with shape ``(N, W)``, float32 or float64, on the
            device of the send list.

        Returns
        -------
        torch.Tensor
            A contiguous copy of ``rows`` whose halo rows hold the rows of
            the atoms they image.
        """
        _register_border_exchange()
        return torch.ops.deepmd.border_exchange(
            rows, self.send_nodes, self.swaps, self.communicator
        )


def _border_exchange_fake(
    rows: torch.Tensor,
    send_nodes: torch.Tensor,
    swaps: torch.Tensor,
    communicator: torch.Tensor,
) -> torch.Tensor:
    del send_nodes, swaps, communicator
    return rows.new_empty(rows.shape)


def _border_exchange_setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor,
) -> None:
    del output
    _, send_nodes, swaps, communicator = inputs
    ctx.save_for_backward(send_nodes, swaps, communicator)


def _border_exchange_backward(
    ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor
) -> tuple[torch.Tensor, None, None, None]:
    send_nodes, swaps, communicator = ctx.saved_tensors
    return (
        torch.ops.deepmd.border_exchange_backward(
            gradient, send_nodes, swaps, communicator
        ),
        None,
        None,
        None,
    )


@cache
def _register_border_exchange() -> None:
    """Register the shapes and the gradient of the border exchange operators.

    The operator library implements both directions on the host and on CUDA
    devices; the export tracer needs their shapes, and autograd the backward
    operator as the gradient of the forward one.
    """
    import deepmd.pt_expt.runtime.cxx_op  # noqa: F401

    if not hasattr(torch.ops.deepmd, "border_exchange"):
        raise RuntimeError(
            "the loaded DeePMD-kit operator library lacks deepmd::border_exchange, "
            "which refreshes the halo rows of a decomposed node set; reinstall "
            "DeePMD-kit so that its operator library matches the Python package"
        )
    torch.library.register_fake("deepmd::border_exchange")(_border_exchange_fake)
    torch.library.register_fake("deepmd::border_exchange_backward")(
        _border_exchange_fake
    )
    torch.library.register_autograd(
        "deepmd::border_exchange",
        _border_exchange_backward,
        setup_context=_border_exchange_setup_context,
    )


def validate_reciprocal_canonical_graph(graph: CanonicalGraph) -> None:
    """Check reverse edges of a complete, single-domain graph at construction.

    Every physical edge must have a reverse edge with opposite displacement.
    Periodic images sharing a node pair are matched one-to-one within the
    displacement tolerance. Lexicographic displacement order pairs reciprocal
    images on the graph device. Groups that do not match within tolerance in
    this order are compacted before host-side matching. Storage guards are
    ignored. This check synchronizes the device and belongs at graph
    construction, not inside a captured inference operator. A partitioned
    graph cannot be checked locally.
    """
    device = graph.source.device
    destination = torch.repeat_interleave(
        torch.arange(
            graph.destination_row_ptr.numel() - 1, dtype=torch.int64, device=device
        ),
        graph.destination_row_ptr.diff(),
    )
    count = destination.numel()
    source = canonical_index_words(graph.source)[:count].to(torch.int64)
    vector = graph.edge_vec[:count]

    def ordered(
        center: torch.Tensor, neighbor: torch.Tensor, order: torch.Tensor
    ) -> torch.Tensor:
        """Group endpoints while preserving the supplied displacement order."""
        for column in (neighbor, center):
            order = order[torch.argsort(column[order], stable=True)]
        return order

    # Negating every displacement reverses its lexicographic order. One
    # geometry ordering therefore serves both directions, including self-images.
    geometry_order = torch.arange(count, dtype=torch.int64, device=device)
    for axis in (2, 1, 0):
        geometry_order = geometry_order[
            torch.argsort(vector[geometry_order, axis], stable=True)
        ]
    forward = ordered(destination, source, geometry_order)
    reverse = ordered(source, destination, geometry_order.flip(0))
    message = (
        "multi-block DPA4C requires a globally bidirectional graph: "
        "each edge must have a reverse edge with opposite displacement"
    )
    same_pair = (destination[forward] == source[reverse]) & (
        source[forward] == destination[reverse]
    )
    actual, expected = vector[forward], -vector[reverse]
    aligned = torch.isclose(actual, expected, rtol=2e-6, atol=2e-6).all(dim=1)
    if bool((same_pair & aligned).all()):
        return
    if not bool(same_pair.all()):
        raise ValueError(message)
    # A prefix count identifies groups with any mismatch. Keep every edge of
    # those groups for one-to-one matching, without transferring accepted groups.
    changes = (destination[forward][1:] != destination[forward][:-1]) | (
        source[forward][1:] != source[forward][:-1]
    )
    ends = torch.cat(
        (torch.nonzero(changes).flatten() + 1, source.new_full((1,), count))
    )
    starts = torch.cat((source.new_zeros(1), ends[:-1]))
    sizes = ends - starts
    prefix = torch.cat((source.new_zeros(1), (~aligned).to(torch.int64).cumsum(0)))
    pending = prefix[ends] != prefix[starts]
    selected = torch.repeat_interleave(pending, sizes, output_size=count)
    actual = actual[selected].detach().cpu().numpy()
    expected = expected[selected].detach().cpu().numpy()
    starts = np.cumsum([0, *sizes[pending].cpu().tolist()])
    for begin, end in pairwise(starts):
        adjacent = np.isclose(
            actual[begin:end, None], expected[None, begin:end], rtol=2e-6, atol=2e-6
        ).all(axis=-1)
        if not _match_images(adjacent):
            raise ValueError(message)


def _match_images(adjacent: np.ndarray) -> bool:
    """Find a distinct reverse edge for each image of the same atom pair."""
    owner = [-1] * len(adjacent)

    def augment(node: int, seen: set[int]) -> bool:
        """Reassign images along a path to an unmatched reverse image."""
        for target in np.flatnonzero(adjacent[node]):
            if target in seen:
                continue
            seen.add(target)
            if owner[target] < 0 or augment(owner[target], seen):
                owner[target] = node
                return True
        return False

    return all(augment(node, set()) for node in range(len(adjacent)))


def validate_canonical_graph_shapes(
    graph: CanonicalGraph,
    node_count: int,
) -> None:
    """Validate shape, dtype, and device invariants without reading tensor data.

    The extents of the source CSR are left to the operators that read it,
    because a placeholder is a valid source CSR for a DPA4C graph and the
    deployment trace keeps its extents independent of the node and edge axes.
    """
    index_dtype = graph.source.dtype
    byte_storage = index_dtype == torch.uint8
    if index_dtype not in (torch.uint8, torch.uint32, torch.int64):
        raise ValueError(
            "canonical graph source must be uint32, int64 or exported bytes"
        )
    if graph.n_global is not None and (
        graph.n_global.dtype != torch.int64
        or graph.n_global.shape != graph.n_node.shape
        or graph.n_global.device != graph.n_node.device
        or not graph.n_global.is_contiguous()
    ):
        raise ValueError(
            "canonical n_global must be contiguous int64 with the shape and device of n_node"
        )
    if graph.source_order.dtype != torch.int64:
        raise ValueError("canonical graph source_order must be int64")
    if graph.edge_vec.dtype != torch.float32:
        raise ValueError("canonical graph edge_vec must be float32")
    if graph.n_node.dtype != torch.int64 or graph.n_local.dtype != torch.int64:
        raise ValueError("canonical graph node counts must be int64")
    if (
        graph.destination_row_ptr.dtype != torch.int64
        or graph.source_row_ptr.dtype != torch.int64
    ):
        raise ValueError("canonical graph row pointers must be int64")
    if graph.source.ndim != (2 if byte_storage else 1) or graph.source_order.ndim != 1:
        raise ValueError("canonical graph source arrays have invalid rank")
    # A traced word width is a symbol of range [4, 8]: a bound adds no guard,
    # and the operators that read the words accept only four or eight bytes.
    if byte_storage and not 4 <= graph.source.shape[-1] <= 8:
        raise ValueError("canonical index word width must be four or eight bytes")
    if index_dtype == torch.uint32 and node_count > INT32_MAX + 1:
        raise ValueError("canonical graph nodes require int64 indices")
    if graph.edge_vec.shape != (graph.source.shape[0], 3):
        raise ValueError("canonical edge_vec must have shape (S, 3) matching source")
    if graph.source.shape[0] < 2:
        raise ValueError("canonical graph edge storage must contain at least two slots")
    if graph.destination_row_ptr.shape != (node_count + 1,):
        raise ValueError("destination_row_ptr must have shape (N + 1,)")
    if graph.source_row_ptr.ndim != 1:
        raise ValueError("source_row_ptr must be one-dimensional")
    if graph.n_node.shape != graph.n_local.shape or graph.n_node.ndim != 1:
        raise ValueError("n_node and n_local must share shape (nf,)")
    tensors = (
        graph.n_node,
        graph.n_local,
        graph.source,
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
    )
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("canonical graph tensors must reside on one device")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("canonical graph tensors must be contiguous")


def canonical_graph_from_neighbor_graph(
    graph: NeighborGraph,
) -> CanonicalGraph:
    """Convert a compact generic graph into the source-only deployment contract.

    Parameters
    ----------
    graph
        Destination-major graph whose physical edges form a valid prefix.

    Returns
    -------
    CanonicalGraph
        Source-only graph with exactly two storage slots when ``E < 2``.

    Raises
    ------
    ValueError
        If the graph is not compact, canonical, or dual-CSR.
    """
    if not graph.destination_sorted:
        raise ValueError("canonical deployment requires destination-major payload")
    if (
        graph.destination_row_ptr is None
        or graph.source_order is None
        or graph.source_row_ptr is None
    ):
        raise ValueError("canonical deployment requires destination/source CSR")
    if graph.n_local is None:
        raise ValueError("canonical deployment requires explicit owned-node counts")

    physical_edge_count = int(graph.destination_row_ptr[-1].item())
    if int(graph.source_row_ptr[-1].item()) != physical_edge_count:
        raise ValueError("destination/source CSR physical edge counts differ")
    if physical_edge_count > graph.edge_index.shape[1]:
        raise ValueError("CSR physical edge count exceeds edge storage")
    if not bool(torch.all(graph.edge_mask[:physical_edge_count]).item()):
        raise ValueError("canonical deployment requires all physical edges active")
    if bool(torch.any(graph.edge_mask[physical_edge_count:]).item()):
        raise ValueError("canonical deployment guards must form an inactive suffix")

    node_count = graph.destination_row_ptr.shape[0] - 1

    storage_edge_count = max(physical_edge_count, 2)
    source = torch.zeros(
        storage_edge_count,
        dtype=canonical_index_dtype(node_count),
        device=graph.edge_index.device,
    )
    edge_vec = torch.zeros(
        storage_edge_count,
        3,
        dtype=torch.float32,
        device=graph.edge_vec.device,
    )
    source_order = torch.arange(
        storage_edge_count,
        dtype=torch.int64,
        device=graph.edge_index.device,
    )
    if physical_edge_count:
        source[:physical_edge_count] = graph.edge_index[0, :physical_edge_count].to(
            source.dtype
        )
        edge_vec[:physical_edge_count] = graph.edge_vec[:physical_edge_count].to(
            torch.float32
        )
        source_order[:physical_edge_count] = graph.source_order[
            :physical_edge_count
        ].to(torch.int64)

    result = CanonicalGraph(
        n_node=graph.n_node.contiguous(),
        n_local=graph.n_local.contiguous(),
        n_global=None if graph.n_global is None else graph.n_global.contiguous(),
        source=source,
        edge_vec=edge_vec,
        destination_row_ptr=graph.destination_row_ptr.contiguous(),
        source_row_ptr=graph.source_row_ptr.contiguous(),
        source_order=source_order,
    )
    validate_canonical_graph_shapes(result, node_count)
    return result


def neighbor_graph_from_canonical(
    graph: CanonicalGraph, node_count: int
) -> NeighborGraph:
    """View a compact canonical graph as a destination-major NeighborGraph.

    A physical edge keeps its source and takes the destination of its CSR
    row. Masked guard slots form self edges distributed over the nodes.
    A rank with no nodes has no valid endpoints and exposes an empty edge
    axis. Both CSR views contain only physical edges.

    Parameters
    ----------
    graph
        Compact graph with a complete source CSR.
    node_count
        Flat node count ``N``.

    Returns
    -------
    NeighborGraph
        Graph sharing the edge vectors and both CSR row pointers.
    """
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )

    if node_count == 0:
        edge_vec = graph.edge_vec[:0]
        source_order = graph.source_order[:0]
        slot = source_order
        physical = slot.new_empty(0, dtype=torch.bool)
        edge_index = slot.new_empty((2, 0))
    else:
        edge_vec = graph.edge_vec
        source_order = graph.source_order
        source = canonical_index_values(graph.source)
        slot = torch.arange(source.shape[0], dtype=torch.int64, device=source.device)
        physical = slot < graph.destination_row_ptr[-1:]
        guard = slot % node_count
        # Searching the full CSR offsets keeps their storage offset zero.
        destination = (
            torch.searchsorted(graph.destination_row_ptr, slot, right=True) - 1
        )
        edge_index = torch.stack(
            (
                torch.where(physical, source, guard),
                torch.where(physical, destination, guard),
            )
        )
    return NeighborGraph(
        n_node=graph.n_node,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=physical,
        n_local=graph.n_local,
        n_global=graph.n_global,
        destination_order=slot,
        destination_row_ptr=graph.destination_row_ptr,
        source_order=source_order,
        source_row_ptr=graph.source_row_ptr,
        destination_sorted=True,
    )


def _node_rows(ordered: torch.Tensor, node_count: int) -> torch.Tensor:
    # The upper boundary can exceed the largest representable node index.
    dtype = torch.int64 if node_count > INT32_MAX else ordered.dtype
    boundaries = torch.arange(node_count + 1, dtype=dtype, device=ordered.device)
    return torch.searchsorted(ordered, boundaries)


def canonical_graph_from_pairs(
    center: torch.Tensor,
    source: torch.Tensor,
    edge_vec: torch.Tensor,
    n_node: torch.Tensor,
    node_count: int,
    *,
    with_source_csr: bool = True,
    destination_sorted: bool = False,
) -> CanonicalGraph:
    """Build a local canonical graph from active, unpadded neighbor pairs.

    Parameters
    ----------
    center, source : torch.Tensor
        Valid global node indices with shape (E,), int64, on one device.
    edge_vec : torch.Tensor
        Neighbor-minus-center vectors in angstrom with shape (E, 3), on the
        index device. Geometry is converted to float32 for deployment.
    n_node : torch.Tensor
        Per-frame local node counts with shape (nf,), int64, on the same device.
    node_count : int
        Total number of local nodes across frames, equal to ``n_node.sum()``.
    with_source_csr : bool
        Whether to build the source CSR. ``False`` skips the source sort and
        leaves two-entry zero placeholders for consumers that decline the
        per-atom virial.
    destination_sorted : bool
        Whether centers ascend across the full frame-major edge stream.
        Stable filtering of a sorted search preserves this property.

    Returns
    -------
    CanonicalGraph
        Destination-major graph with destination CSR, optional source CSR, and
        at least two storage slots. All nodes are local; no coordinate
        differentiation is required.
    """
    # Compact keys bound radix-sort traffic. The permutation and CSR
    # offsets remain int64 even for four-byte node indices.
    if not destination_sorted:
        if canonical_index_dtype(node_count) == torch.uint32:
            center = center.to(torch.int32)
        center, destination_order = torch.sort(center, stable=True)
        source = source.index_select(0, destination_order)
        edge_vec = edge_vec.index_select(0, destination_order)
        del destination_order
    # Retire the destination sort before allocating the source transpose.
    rows = _node_rows(center, node_count)
    del center
    return canonical_graph_from_rows(
        source,
        edge_vec,
        rows,
        n_node,
        with_source_csr=with_source_csr,
    )


def canonical_graph_from_rows(
    source: torch.Tensor,
    edge_vec: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    n_node: torch.Tensor,
    *,
    with_source_csr: bool,
) -> CanonicalGraph:
    """Pack the physical rows of a destination-major single-domain graph.

    The source indices and vectors have shapes (E,) and (E, 3). The final
    destination offset is E, so neither row counting nor a host read of that
    offset is necessary. CSR offsets and edge permutations remain int64 even
    when node indices fit in four bytes.
    """
    node_count = destination_row_ptr.shape[0] - 1
    edge_count = source.shape[0]
    index_dtype = canonical_index_dtype(node_count)
    source = source.to(index_dtype).contiguous()
    if with_source_csr:
        # Signed radix keys share the deployment words. A four-byte node
        # index never sets the sign bit, even at the maximum node extent.
        keys = source.view(torch.int32) if index_dtype == torch.uint32 else source
        ordered_source, source_order = torch.sort(keys, stable=True)
        source_row_ptr = _node_rows(ordered_source, node_count)
        del ordered_source
    else:
        source_row_ptr = source_order = destination_row_ptr.new_zeros(2)
    edge_vec = edge_vec.to(torch.float32).contiguous()
    # Canonical storage reserves two slots even on an empty rank. At most
    # one physical edge makes the source permutation the identity.
    if edge_count < 2:
        padding = 2 - edge_count
        source = torch.cat((source, source.new_zeros(padding)))
        edge_vec = torch.cat((edge_vec, edge_vec.new_zeros((padding, 3))))
        if with_source_csr:
            source_order = torch.arange(2, dtype=torch.int64, device=source.device)
    n_node = n_node.contiguous()
    return CanonicalGraph(
        n_node=n_node,
        n_local=n_node,
        source=source,
        edge_vec=edge_vec,
        destination_row_ptr=destination_row_ptr,
        source_row_ptr=source_row_ptr,
        source_order=source_order,
    )


__all__ = [
    "CANONICAL_LOWER_KIND",
    "INT32_MAX",
    "BorderPlan",
    "CanonicalGraph",
    "canonical_graph_from_neighbor_graph",
    "canonical_graph_from_pairs",
    "canonical_graph_from_rows",
    "canonical_index_bytes",
    "canonical_index_dtype",
    "canonical_index_values",
    "canonical_index_words",
    "neighbor_graph_from_canonical",
    "validate_canonical_graph_shapes",
    "validate_reciprocal_canonical_graph",
]
