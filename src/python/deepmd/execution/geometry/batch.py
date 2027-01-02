# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch geometry shared by eager and compiled model forwards."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.atomistic.cell import (
    validate_cells,
)
from deepmd.atomistic.neighbors import (
    NeighborList,
)
from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.conditions.inputs import (
    matches_atom_layout,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    OutputVariableDef,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    compact_nodes,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    BoundedGeometry,
    assemble_bounded_graph,
    check_external_neighbors,
    check_single_domain_ownership,
    restore_model_output,
    select_ranked_graph,
)
from deepmd.dpmodel.neighbor.local.selection import (
    ordered_edge_view,
)
from deepmd.dpmodel.neighbor.local.sites import (
    bind_molecular_edges,
)
from deepmd.dpmodel.neighbor.local.virtual_sites import (
    site_indices,
)
from deepmd.dpmodel.neighbor.topology.geometry import (
    build_topologies,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.search import method as graph_builder
from deepmd.execution.search import nvalchemi_ragged as ragged
from deepmd.tensors.array_api import (
    xp_type_indices,
)
from deepmd.tensors.segments import (
    check_frame_counts,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )
    from deepmd.execution.binding.evaluator import (
        Evaluator,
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
    frame whose energy sums over every atom pair. Periodic images can
    remain in the halo because the reciprocal-space sum accounts for them.

    Traced programs rely on their callers to validate the node counts.

    Parameters
    ----------
    n_node
        Per-frame node counts with shape ``(nf,)``.
    n_local
        Per-frame owned node counts with shape ``(nf,)``, or ``None``.
    communicator
        A single int64 CPU slot containing zero, or ``None``. Compact
        evaluation requires a complete frame on one domain.
    box
        Cells of a compact graph. An all-zero tensor denotes an isolated batch.
    topologies
        Long-range inputs of an ordinary graph, including any reciprocal grid.

    Raises
    ------
    ValueError
        If the communicator is invalid or a non-periodic frame carries halo nodes.
    """
    from torch._subclasses.fake_tensor import (
        is_fake,
    )

    if communicator is not None and not is_fake(communicator):
        from deepmd.execution.exchange.local import (
            check_local_communicator,
        )

        check_local_communicator(communicator)
    if n_local is None or n_local is n_node or is_fake(n_local):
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

    def reconnect(
        self,
        positions: torch.Tensor,
        strain: torch.Tensor | None,
        *,
        grid: torch.Tensor | None,
        offsets: torch.Tensor | None,
    ) -> "BatchGraph":
        """Attach current input variations while retaining the selected images.

        The zero-valued Cartesian increments preserve rounded image endpoints.
        Strain moves the physical images and leaves Cartesian moments fixed.
        Complete molecules additionally consume the compact coordinates.
        """
        if (
            strain is None
            and not positions.requires_grad
            and (grid is None or not grid.requires_grad)
            and (offsets is None or not offsets.requires_grad)
        ):
            return self
        graph = self.graph
        index = self.node_index
        assert index is not None
        if grid is not None:
            positions = torch.cat((positions, grid), dim=1)
        delta = (positions - positions.detach()).reshape(-1, 3)[index]
        source, center = graph.edge_index
        selection = graph.selection

        def deform(
            value: torch.Tensor, shift: torch.Tensor, row: torch.Tensor
        ) -> torch.Tensor:
            value = value + shift.to(value.dtype)
            if strain is None:
                return value
            transform = strain[row // positions.shape[1]].to(value.dtype)
            return value + (transform @ value.unsqueeze(-1)).squeeze(-1)

        if offsets is not None:
            assert selection is not None and selection.displacements is not None
            local = graph.n_local // 2 if graph.n_local is not None else None
            sites = site_indices(graph.n_node // 2, local, len(index))
            first, second = sites.owner[source], sites.owner[center]
            # Cancel common motion before summation. Coincident partners can
            # exert opposite forces much larger than the net force on an atom.
            shift = torch.where(
                (first != second)[:, None], delta[first] - delta[second], 0.0
            )
            physical = deform(selection.displacements, shift, index[second])
            offset = offsets.reshape(-1, 3)[index]
            change = torch.where(
                sites.is_virtual[:, None], (offset - offset.detach())[sites.owner], 0.0
            )
            motion = physical - physical.detach() + (change[source] - change[center])
            # The paired-site selection assigns the full relative variation
            # to the source, including for views that cast endpoints separately.
            sources = selection.sources
            if sources is not None:
                sources = sources + motion.to(sources.dtype)
            selection = replace(selection, sources=sources, displacements=physical)
            vectors = graph.edge_vec + motion.to(graph.edge_vec.dtype)
            return self._replace(
                graph=replace(graph, edge_vec=vectors, selection=selection)
            )

        shift = delta[source] - delta[center]
        rows = index[center]
        displacement = selection.displacements if selection is not None else None
        if displacement is None:
            vectors = deform(graph.edge_vec, shift, rows)
        else:
            displacement = deform(displacement, shift, rows)
            motion = displacement - displacement.detach()
            vectors = graph.edge_vec + motion.to(graph.edge_vec.dtype)
        if selection is not None:
            sources = selection.sources
            if sources is not None:
                sources = deform(sources, delta[source], rows)
            selection = replace(
                selection,
                centers=deform(selection.centers, delta, index),
                sources=sources,
                displacements=displacement,
            )
        coord = graph.coord
        if coord is not None:
            coord = deform(coord, delta, index)
        return self._replace(
            graph=replace(graph, edge_vec=vectors, selection=selection, coord=coord)
        )

    def bind_molecular_edges(
        self, graph: NeighborGraph, atype: torch.Tensor
    ) -> "BatchGraph":
        """Keep the molecular output indices while attaching selected local edges."""
        return self._replace(graph=bind_molecular_edges(self.graph, graph, atype))

    def nodes(self, value: torch.Tensor) -> torch.Tensor:
        """Select physical rows from a field with a flat leading node axis."""
        return select_nodes(value, self.node_index)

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
        names = atomic.required_topologies()
        if not names:
            return {}
        positions = self.nodes(coord.detach().reshape(-1, 3))
        return build_topologies(
            names,
            positions,
            self.graph.n_node,
            None if box is None else box.reshape(self.graph.n_node.shape[0], 9),
            atype=self.atype,
            pair_excl=atomic.pair_excl,
            topology_params=atomic.topology_params() if box is not None else None,
        )


def check_preparable(frames: "AtomicFrames") -> None:
    """A selected graph stores Cartesian endpoints without integer image shifts."""
    if frames.pbc is True and frames.cell.requires_grad:
        raise ValueError(
            "Prepared graphs do not retain integer image shifts for cell gradients. "
            "Evaluate directly or request virial for strain."
        )


def require_padded_grid(frames: "AtomicFrames") -> None:
    """Reject segmented points before interpreting the grid as shared."""
    if frames.point_offsets is not None:
        raise ValueError("The selected neighborhood requires padded grids")


def _geometry_inputs(frames: "AtomicFrames") -> dict[str, torch.Tensor]:
    check_preparable(frames)
    if "grid" in frames.conditions:
        require_padded_grid(frames)
    tensors = {"positions": frames.positions, "atom_types": frames.atom_types}
    if frames.pbc is True:
        tensors["cell"] = frames.cell
    for name, value in frames.conditions.items():
        if value is not None:
            tensors[f"conditions.{name}"] = value.values
    return tensors


@dataclass(frozen=True, slots=True)
class PreparedGraph:
    """Central geometry and the binding and input views that selected it."""

    owner: "Evaluator"
    batch: BatchGraph
    inputs: dict[str, tuple[torch.Tensor, int]]
    offsets: torch.Tensor | None

    @classmethod
    def capture(
        cls, owner: "Evaluator", frames: "AtomicFrames", batch: BatchGraph
    ) -> "PreparedGraph":
        tensors = _geometry_inputs(frames)
        if any(value.is_inference() for value in tensors.values()):
            raise ValueError("Graph preparation requires versioned input tensors")
        # Training reconstructs boundaries from frame counts on each call.
        # Keep their values independent of writes through the original view.
        offsets = frames.slot_offsets
        return cls(
            owner,
            batch,
            {name: (value, value._version) for name, value in tensors.items()},
            offsets.clone() if offsets is not None else None,
        )

    def consume(self, owner: "Evaluator", frames: "AtomicFrames") -> BatchGraph:
        tensors = _geometry_inputs(frames)
        offsets = frames.slot_offsets
        if (
            owner is not self.owner
            or tensors.keys() != self.inputs.keys()
            or (self.offsets is None) != (offsets is None)
            or any(
                original._version != version
                or tensors[name].is_inference()
                or tensors[name]._version != version
                or tensors[name].dtype != original.dtype
                or tensors[name].is_neg() != original.is_neg()
                or not tensors[name].is_set_to(original)
                for name, (original, version) in self.inputs.items()
            )
        ):
            raise ValueError(
                "Prepared graph belongs to a different binding or frame batch"
            )
        if self.offsets is not None and (
            self.offsets.device != offsets.device
            or not torch.equal(self.offsets, offsets)
        ):
            raise ValueError("Prepared graph requires the same frame boundaries")
        return self.batch


class SiteBatchGraph(BatchGraph):
    """A graph with a pair of sites for every physical output row."""

    __slots__ = ()

    @property
    def counts(self) -> torch.Tensor:
        return self.graph.n_node // 2


def pad_frames(
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    spin: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Place flat positions, types and optional spins on one rectangular layout.

    Empty frames retain their rows. Padding has type -1 and zero vectors.
    """
    if n_node.ndim != 1 or n_node.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a vector of integer frame counts in n_node.")
    if atype.ndim != 1 or not matches_atom_layout(coord.shape, atype.shape, 3):
        raise ValueError(
            "Ragged inputs require one type and three coordinates per atom."
        )
    atype = xp_type_indices(atype)
    counts = n_node.to(device=atype.device, dtype=torch.int64)
    nf, natoms = counts.numel(), atype.numel()
    width = smallest = total = 0
    real = True
    if nf:
        # Read the bounds and validity with the width needed for allocation.
        minimum, maximum = torch.aminmax(counts)
        width, smallest, total, real = torch.stack(
            (maximum, minimum, counts.sum(), (atype >= 0).all())
        ).tolist()
    check_frame_counts(
        natoms, negative=smallest < 0, mismatch=width > natoms or total != natoms
    )
    if not real:
        raise ValueError("Ragged batches accept real atoms only (atype >= 0).")
    positions = coord.reshape(natoms, 3)
    frame = torch.repeat_interleave(
        torch.arange(nf, dtype=torch.int64, device=counts.device),
        counts,
        output_size=natoms,
    )
    offset = torch.cumsum(counts, 0) - counts
    slot = torch.arange(natoms, dtype=torch.int64, device=counts.device) - offset[frame]
    index = frame * width + slot

    def pad_vectors(values: torch.Tensor) -> torch.Tensor:
        padded = values.new_zeros((nf * width, 3))
        padded[index] = values
        return padded.reshape(nf, width, 3)

    types = atype.new_full((nf * width,), -1)
    types[index] = atype
    return (
        pad_vectors(positions),
        types.reshape(nf, width),
        None if spin is None else pad_vectors(spin.reshape(natoms, 3)),
    )


def select_nodes(value: torch.Tensor, index: torch.Tensor | None) -> torch.Tensor:
    """Gather physical rows from a field in frame-major order."""
    # Compaction preserves input order. Equal lengths imply the identity
    # without reading the index values back from the device.
    if index is None or index.numel() == value.shape[0]:
        return value
    return value.index_select(0, index)


def compact_rectangular_graph(
    graph: NeighborGraph, atype: torch.Tensor
) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
    """Map each physical node back to its original rectangular output slot."""
    flat = atype.reshape(-1)
    compact, index = compact_nodes(graph, flat >= 0)
    return compact, select_nodes(flat, index), index


def build_rectangular_neighbor_graph(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool = False,
) -> tuple[NeighborGraph, torch.Tensor, torch.Tensor]:
    """Search physical atoms and retain the map back to the original frame slots.

    The single-frame NV search uses the compacted node count directly.
    """
    if method == "nv" and ragged.supports_flat_nv_search(coord, atype, box, rcut):
        mask = atype >= 0
        index = torch.nonzero(mask.reshape(-1)).flatten()
        types = select_nodes(atype.reshape(-1), index)
        counts = (
            index.new_full((1,), index.numel()) if len(atype) == 1 else mask.sum(dim=1)
        )
        graph = ragged.try_build_flat_neighbor_graph_nv(
            select_nodes(coord.reshape(atype.numel(), 3), index),
            types,
            counts,
            box,
            rcut,
            pair_excl,
            with_csr=with_csr,
        )
        if graph is not None:
            return graph, types, index

    graph = graph_builder.build_neighbor_graph_for_method(
        method, coord, atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return compact_rectangular_graph(graph, atype)


def build_ragged_neighbor_graph(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool = False,
) -> NeighborGraph:
    """Build a carry-all graph over a batch whose node axis is already flat.

    For ``method == "nv"`` on CUDA, the native ragged builder runs directly on
    the flat coordinates without rectangular padding or compaction. Other
    backends take a rectangular tensor, so the frames are widened to a common
    width and the resulting graph is narrowed back onto the flat axis.

    Parameters
    ----------
    method : str
        The concrete builder, as resolved by :func:`resolve_neighbor_graph_method`.
    coord : torch.Tensor
        Local coordinates with shape ``(N, 3)``, frame-major over ``n_node``.
    atype : torch.Tensor
        Local real atom types with shape ``(N,)`` and nonnegative entries.
    n_node : torch.Tensor
        Nonnegative atom counts per frame with shape ``(nf,)`` summing to ``N``.
    box : torch.Tensor or None
        Simulation cell with shape ``(nf, 3, 3)``, or ``None`` for non-periodic.
    rcut : float
        Cutoff radius.
    pair_excl : PairExclusions or None
        Model-level pair exclusion, folded into the edge mask at build time.
    with_csr : bool, default: False
        Whether to attach destination/source CSR views.

    Returns
    -------
    NeighborGraph
        A graph whose node axis is the one described by ``n_node``.
    """
    if method == "nv":
        graph = ragged.try_build_flat_neighbor_graph_nv(
            coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
        if graph is not None:
            return graph
    padded_coord, padded_atype, _ = pad_frames(coord, atype, n_node)
    graph = graph_builder.build_neighbor_graph_for_method(
        method, padded_coord, padded_atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return compact_nodes(graph, padded_atype.reshape(-1) >= 0)[0]


def build_ranked_graph(
    spec: BoundedGeometry,
    positions: torch.Tensor,
    types: torch.Tensor,
    cell: torch.Tensor | None,
    *,
    method: str = "auto",
    neighbor_list: NeighborList | None = None,
    n_sources: int | None = None,
    with_csr: bool = False,
) -> NeighborGraph:
    """Bind a source of ordered pairs, device images or external rows."""
    graph = select_ranked_graph(
        spec,
        positions,
        types,
        cell,
        allow_bins=graph_builder.allow_cell_bins(method),
        neighbor_list=neighbor_list,
        n_sources=n_sources,
    )
    if with_csr:
        return attach_edge_csr(
            graph,
            types.numel(),
            destination_sorted=graph.destination_sorted,
            presorted=neighbor_list is None and spec.pair_excl is None,
        )
    return graph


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
    if box is not None:
        validate_cells(box)
    if grid is not None:
        if not model.has_grid():
            raise ValueError("The model does not accept grid queries.")
        if any(value is not None for value in (n_node, spin, neighbor_list)):
            raise ValueError(
                "Grid queries require rectangular frames without spin or an external neighbor list."
            )
    bounded = model_uses_bounded_neighbors(model)
    if neighbor_list is not None:
        if method is not None:
            raise ValueError(
                "neighbor_list cannot be combined with neighbor_graph_method."
            )
        check_external_neighbors(atomic, bounded=bounded)
        if model.site_offsets is not None:
            raise ValueError(
                "Virtual sites require complete physical image candidates."
            )
    else:
        method = graph_builder.requested_graph_method(model, method)
    if method is None:
        method = "auto"
    if not bounded:
        return _build_full_batch_graph(
            model, method, coord, atype, box, n_node, with_csr=with_csr
        )
    if model.has_grid() and grid is None:
        raise ValueError("The model requires grid coordinates for prediction.")
    spec = BoundedGeometry.from_atomic(atomic, has_grid=model.has_grid())
    if spin is not None and spec.complete_frames:
        raise ValueError("Molecular frames do not support spin.")
    if model.site_offsets is not None:
        from deepmd.execution.geometry.spin import (
            build_site_batch,
        )

        if spin is None:
            raise ValueError(
                "Virtual sites require spin vectors for the physical atoms."
            )
        return build_site_batch(
            model, coord, atype, spin, box, n_node, method=method, with_csr=with_csr
        )

    def build_local(
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor | None,
        n_sources: int | None,
    ) -> NeighborGraph:
        return build_ranked_graph(
            spec,
            positions,
            types,
            cell,
            method=method,
            neighbor_list=neighbor_list,
            n_sources=n_sources,
            with_csr=with_csr,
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
            pad_ragged=lambda c, a, n: pad_frames(c, a, n)[:2],
            compact_ragged=lambda g, a: compact_rectangular_graph(g, a)[:2],
        )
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
    nf = atype.shape[0] if n_node is None else n_node.numel()
    if method == "auto" and not atype.numel():
        method = "dense"
    method = graph_builder.resolve_graph_builder(method, coord.device, nf=nf)
    if n_node is not None:
        graph = build_ragged_neighbor_graph(
            method, coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
        )
        return BatchGraph(graph, atype, None)

    return BatchGraph(
        *build_rectangular_neighbor_graph(
            method, coord, atype, box, rcut, pair_excl, with_csr=with_csr
        )
    )
