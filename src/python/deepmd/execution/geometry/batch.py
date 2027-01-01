# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch geometry shared by eager and compiled model forwards."""

from collections.abc import (
    Callable,
    Mapping,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.dpmodel.array_api import (
    xp_type_indices,
)
from deepmd.dpmodel.atomic_model.geometry import (
    BoundedGeometry,
    assemble_bounded_graph,
    check_external_neighbors,
    check_single_domain_ownership,
    restore_model_output,
)
from deepmd.dpmodel.model.base_model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.neighbor.graph.frames import (
    bind_molecular_edges,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    ordered_edge_view,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.dpmodel.output_def import (
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)
from deepmd.execution.neighbor import (
    graph_builder,
)
from deepmd.execution.neighbor.ranked import build_ranked_graph as device_ranked_graph

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )


def check_owned_frames(
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    communicator: torch.Tensor | None = None,
    box: torch.Tensor | None = None,
    *,
    topologies: Mapping[str, "Topology"] | None = None,
) -> None:
    """Require complete ownership for molecular and nonperiodic all-pairs frames.

    A single domain must own all atoms of a complete molecule or an isolated
    frame whose energy sums over every atom pair. Distributed domains own
    separate parts of the frame. Periodic images can remain in the halo
    because the reciprocal-space sum accounts for them.

    Traced programs rely on their callers to validate the node counts.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape ``(nf,)``.
    n_local
        Per-frame owned node counts with shape ``(nf,)``, or ``None``.
    communicator
        The communicator input of the compact lower, a CPU tensor holding the
        address of an MPI_Comm handle or zero, or ``None`` for a single domain.
    box
        Cells of a compact graph. An all-zero tensor denotes an isolated batch.
    topologies
        Long-range inputs of an ordinary graph, including any reciprocal grid.

    Raises
    ------
    ValueError
        If a non-periodic frame of a single domain carries halo nodes.
    """
    from torch._subclasses.fake_tensor import (
        is_fake,
    )

    if n_local is None or n_local is n_node or is_fake(n_local):
        return
    if communicator is not None and int(communicator.reshape(-1)[0]) != 0:
        return
    if box is not None and bool(torch.any(box)):
        return
    check_single_domain_ownership(n_node, n_local, topologies)


class BatchGraph(NamedTuple):
    """A neighbor graph, its flat types and the map back to padded indices."""

    graph: NeighborGraph
    atype: torch.Tensor
    node_index: torch.Tensor | None

    @property
    def counts(self) -> torch.Tensor:
        """Number of output rows per frame before rectangular restoration."""
        return self.graph.n_node

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Keep prefetched graph storage alive on the consuming CUDA stream."""
        tensors = [self.atype, self.node_index, *vars(self.graph).values()]
        if self.graph.selection is not None:
            tensors.extend(vars(self.graph.selection).values())
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(stream)

    def requires_rebuild(
        self,
        coord: torch.Tensor,
        box: torch.Tensor | None,
        grid: torch.Tensor | None,
    ) -> bool:
        """Only independent edge leaves can reuse detached geometry during AD."""
        if self.graph.selection is None and self.graph.coord is None:
            return False
        return (
            coord.requires_grad
            or (box is not None and box.requires_grad)
            or (grid is not None and grid.requires_grad)
        )

    def for_evaluation(self) -> "BatchGraph":
        """Preserve neighbor ranks when a producer emits unordered center blocks."""
        graph = self.graph
        if graph.selection is None or graph.destination_sorted:
            return self
        order = torch.argsort(graph.edge_index[1], stable=True)
        return self._replace(graph=ordered_edge_view(graph, order))

    def bind_molecular_edges(
        self, graph: NeighborGraph, atype: torch.Tensor
    ) -> "BatchGraph":
        """Keep the molecular output indices while attaching selected local edges."""
        return self._replace(graph=bind_molecular_edges(self.graph, graph, atype))

    def nodes(self, value: torch.Tensor) -> torch.Tensor:
        """Select physical rows from a field with a flat leading node axis."""
        return graph_builder.select_nodes(value, self.node_index)

    def restore(
        self,
        result: dict[str, torch.Tensor],
        fields: Mapping[str, OutputVariableDef],
        width: int,
        *,
        extra_nodes: tuple[str, ...] = (),
        grid: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Restore rectangular output columns or retain the packed frame counts."""
        if self.node_index is None:
            result["n_node"] = self.counts
            return result
        return restore_model_output(
            result,
            fields,
            self.node_index,
            self.graph.n_node.shape[0],
            width,
            extra_nodes=extra_nodes,
            grid=grid,
        )

    def topologies(
        self, atomic: torch.nn.Module, coord: torch.Tensor, box: torch.Tensor | None
    ) -> dict[str, "Topology"]:
        """Build any additional neighborhoods on the same compact node axis."""
        if not atomic.required_topologies():
            return {}
        positions = self.nodes(coord.detach().reshape(-1, 3))
        return atomic.build_topologies(
            positions,
            self.graph.n_node,
            None if box is None else box.reshape(self.graph.n_node.shape[0], 9),
            atype=self.atype,
        )


class SiteBatchGraph(BatchGraph):
    """A graph with a pair of sites for every physical output row."""

    __slots__ = ()

    @property
    def counts(self) -> torch.Tensor:
        return self.graph.n_node // 2


def build_bounded_batch(
    spec: BoundedGeometry,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    *,
    coord_dtype: torch.dtype | None = None,
    edge_dtype: torch.dtype | None = None,
    n_node: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    method: str = "auto",
    neighbor_list: NeighborList | ImageEdges | None = None,
    prepare_local: Callable[
        [], tuple[torch.Tensor, float, NeighborList | ImageEdges | None]
    ]
    | None = None,
    with_csr: bool = False,
    identity_index: bool = True,
) -> BatchGraph:
    """Assemble molecules, query points and ranked local edges for PyTorch execution."""
    target_coord_dtype = coord.dtype if coord_dtype is None else coord_dtype
    if grid is not None:
        coord = coord.to(target_coord_dtype)
        box = box.to(target_coord_dtype) if box is not None else None

    def build_local(
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
        n_sources: int | None,
    ) -> NeighborGraph:
        radius = spec.rcut
        provider = neighbor_list
        if prepare_local is not None:
            positions, radius, provider = prepare_local()
        if provider is not None:
            if n_sources is not None:
                raise ValueError("External neighbor lists cannot supply query points.")
            return device_ranked_graph(
                positions,
                types,
                cell,
                radius,
                list(spec.sel),
                pair_excl=spec.pair_excl,
                edge_dtype=edge_dtype,
                coord_dtype=target_coord_dtype,
                sort_neighbors=spec.sort_neighbors,
                mixed_types=spec.mixed_types,
                neighbor_list=provider,
                with_csr=with_csr,
            )
        return build_bounded_graph(
            positions,
            types,
            cell,
            radius,
            spec.limit,
            edge_dtype=edge_dtype,
            coord_dtype=target_coord_dtype,
            pair_excl=spec.pair_excl,
            preserve_holes=not spec.sort_neighbors,
            method=method,
            with_csr=with_csr,
            n_sources=n_sources,
        )

    return BatchGraph(
        *assemble_bounded_graph(
            spec,
            coord,
            atype,
            box,
            build_local,
            n_node=n_node,
            grid=grid,
            molecule_coord=coord.to(target_coord_dtype)
            if spec.complete_frames
            else None,
            pad_ragged=lambda c, a, n: graph_builder.pad_frames(c, a, n)[:2],
            compact_ragged=lambda g, a: graph_builder.compact_rectangular_graph(g, a)[
                :2
            ],
            identity_index=identity_index,
        )
    )


def reads_broadcast_buffers(model: torch.nn.Module) -> bool:
    """Whether neighbor construction reads buffers broadcast during DDP forward."""
    return model.atomic_model.pair_excl is not None or hasattr(
        model, "virtual_scale_mask"
    )


def build_batch_graph(
    model: torch.nn.Module,
    method: str | None,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    neighbor_list: NeighborList | None = None,
    spin: torch.Tensor | None = None,
    grid: torch.Tensor | None = None,
    with_csr: bool = False,
) -> BatchGraph:
    """Build the discrete neighborhood before the lower creates its geometry leaves."""
    # Padding uses -1 even when the input contains only nonnegative types.
    # Frame offsets also index the entire packed node axis.
    atype = xp_type_indices(atype)
    if n_node is not None and n_node.dtype != torch.int64:
        if (
            n_node.is_floating_point()
            or n_node.is_complex()
            or n_node.dtype == torch.bool
        ):
            raise TypeError(f"Expected integer frame counts, got {n_node.dtype}.")
        n_node = n_node.long()
    atomic = model.atomic_model
    if grid is not None:
        if not model.has_grid():
            raise ValueError("The model does not accept grid queries.")
        if any(value is not None for value in (n_node, spin, neighbor_list)):
            raise ValueError(
                "Grid queries require rectangular frames without spin or an external neighbor list."
            )
    # An explicit provider supplies selected rows even when the model
    # ordinarily evaluates every neighbor inside the cutoff.
    if neighbor_list is not None:
        if method is not None:
            raise ValueError(
                "neighbor_list cannot be combined with neighbor_graph_method."
            )
        check_external_neighbors(atomic)
    elif not model_uses_bounded_neighbors(model):
        return _build_full_batch_graph(
            model,
            "dense" if method is None else method,
            coord,
            atype,
            box,
            n_node,
            with_csr=with_csr,
        )
    if method is None:
        method = "auto"
    if model.has_grid() and grid is None:
        raise ValueError("The model requires grid coordinates for prediction.")
    spec = BoundedGeometry.from_atomic(atomic, has_grid=model.has_grid())
    if spin is not None and spec.complete_frames:
        raise ValueError("Molecular frames do not support spin.")
    if spin is not None and hasattr(type(model), "build_site_graph"):
        return model.build_site_graph(
            coord, atype, spin, box, n_node, method=method, with_csr=with_csr
        )
    edge_dtype = (
        get_xp_precision(torch, spec.edge_precision)
        if spec.edge_precision is not None
        else None
    )
    return build_bounded_batch(
        spec,
        coord,
        atype,
        box,
        coord_dtype=coord.dtype,
        edge_dtype=edge_dtype,
        n_node=n_node,
        grid=grid,
        method=method,
        neighbor_list=neighbor_list,
        with_csr=with_csr,
    )


@torch.no_grad()
def _build_full_batch_graph(
    model: torch.nn.Module,
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    n_node: torch.Tensor | None,
    *,
    with_csr: bool,
) -> BatchGraph:
    """Search on physical nodes before the full graph creates its edge leaves."""
    pair_excl = model.atomic_model.pair_excl
    rcut = model.get_rcut()
    if n_node is not None:
        graph = graph_builder.build_ragged_neighbor_graph(
            method, coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
        return BatchGraph(graph, atype, None)

    return BatchGraph(
        *graph_builder.build_rectangular_neighbor_graph(
            method, coord, atype, box, rcut, pair_excl, with_csr=with_csr
        )
    )
