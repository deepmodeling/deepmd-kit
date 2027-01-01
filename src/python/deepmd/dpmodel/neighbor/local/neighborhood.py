# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-to-graph maps for reference prediction and atomic calibration."""

import math
from collections.abc import (
    Callable,
    Mapping,
)
from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
)

import array_api_compat

from deepmd.atomistic.neighbors import (
    ImageEdges,
    NeighborList,
    SelectedSlots,
    SelectedTypeSlots,
)
from deepmd.dpmodel.definition.precision import (
    coordinate_dtype,
    get_xp_precision,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    OutputVariableDef,
)
from deepmd.dpmodel.neighbor.local.dense import (
    _mapped_images,
    build_bounded_graph,
    dense_graph,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    expand_node_values,
    frame_id_from_n_node,
    owned_node_indices,
)
from deepmd.dpmodel.neighbor.local.selection import (
    _within_shell,
    format_nlist,
    full_image_graph,
    nearest_neighbors,
    needs_ranked_view,
    rank_image_rows,
    ranked_image_graph,
)
from deepmd.dpmodel.neighbor.local.sites import (
    bind_molecular_edges,
    pack_molecules,
    prepare_grid,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    DomainPairs,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    KGrid,
    MeshGrid,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)
from deepmd.tensors.array_api import (
    Array,
    statically_compatible_shape,
    xp_check_all,
    xp_stop_gradient,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.terms.site import (
        BaseAtomicModel,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        FrameExchange,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )


def check_single_domain_ownership(
    n_node: Array, n_local: Array, topologies: Mapping[str, "Topology"] | None
) -> None:
    """Require complete molecules and isolated all-pairs frames on one domain.

    A periodic frame may contain halo images. A reciprocal grid with a
    cutoff below the first lattice mode still lists the frame's nodes.
    The first slot is nonnegative in every nonempty periodic frame.
    """
    if n_local.shape != n_node.shape:
        raise ValueError(
            f"Expected n_local with shape {n_node.shape}, got {n_local.shape}."
        )
    xp = array_api_compat.array_namespace(n_node)
    incomplete = n_local != n_node
    if topologies:
        periodic = next((t for t in topologies.values() if t.PERIODIC), None)
        if isinstance(periodic, KGrid):
            incomplete = incomplete & ~xp.any(periodic.slot[:, :1] >= 0, axis=1)
        elif isinstance(periodic, MeshGrid):
            incomplete = incomplete & ~periodic.mask
    if xp.any(incomplete):
        raise ValueError(
            "A complete frame must own every node (n_local == n_node). "
            f"Got n_local={n_local} and n_node={n_node}."
        )


def mask_graph_spin(spin: Array, real: Array) -> Array:
    """Clear padded moments before contractions while preserving halo spins.

    Masking only the resulting energy would let nonfinite padding enter the
    magnetic derivatives and the gradients of shared parameters.
    """
    xp = array_api_compat.array_namespace(real)
    # Bind the atom axis before masking so a single moment cannot broadcast
    # over the graph and a flat vector cannot expand into an outer product.
    if spin.ndim == 1:
        spin = xp.reshape(spin, (-1, 3))
    shape = (real.shape[0], 3)
    if not statically_compatible_shape(spin.shape, shape):
        raise ValueError(f"Expected spin with shape {shape}, got {spin.shape}.")
    return xp.where(real[:, None], spin, 0.0)


def extend_graph_aparam(
    aparam: Array | None,
    n_node: Array,
    n_local: Array | None,
    n_total: int,
) -> Array | None:
    """Map local parameters to the graph axis, leaving flat inputs unchanged.

    Rectangular parameters with shape (nf, width, dim) enumerate the owned
    prefix of each frame. Halo and padding nodes select a shared zero row,
    which remains addressable even when the local width is zero.
    """
    if aparam is None or n_local is None or aparam.ndim != 3:
        return aparam
    xp = array_api_compat.array_namespace(aparam, n_node, n_local)
    nf, width, dim = aparam.shape
    if n_node.shape != (nf,) or n_local.shape != (nf,):
        raise ValueError(
            f"Expected one node and owner count per aparam frame, got "
            f"{n_node.shape} and {n_local.shape} for {nf} frames."
        )
    # A flat gather would read the next frame if a row lacked an owned site.
    xp_check_all(n_local <= width, f"Local atom count exceeds aparam capacity {width}.")
    frame_id = frame_id_from_n_node(n_node, n_total=n_total)
    position, owned = owned_node_indices(n_node, n_local, n_total, frame_id=frame_id)
    rows = xp.reshape(aparam, (nf * width, dim))
    sentinel = xp.zeros((1, dim), dtype=aparam.dtype, device=aparam.device)
    index = xp.where(
        owned, frame_id * width + position, xp.full_like(frame_id, nf * width)
    )
    return xp.take(xp.concat((rows, sentinel), axis=0), index, axis=0)


def validate_grid_inputs(grid: Array | None, aparam: Array | None) -> None:
    """Reject atomic parameters when the graph also contains query nodes."""
    if grid is not None and aparam is not None:
        raise ValueError("Grid queries do not accept atomic parameters.")


def grid_input_coordinates(
    coord: Array,
    box: Array | None,
    grid: Array | None,
    aparam: Array | None = None,
) -> tuple[Array, Array | None, Array | None]:
    """Align grid geometry before promotion to model precision.

    Query points and periodic images must share the precision of the atom
    positions before neighbor ranking. Integral positions use float64 to
    preserve fractional cell vectors and query coordinates.
    """
    validate_grid_inputs(grid, aparam)
    if grid is None:
        return coord, box, None
    xp = array_api_compat.array_namespace(coord, grid)
    coord = xp.astype(coord, coordinate_dtype(xp, coord.dtype), copy=False)
    if box is not None:
        box = xp.astype(box, coord.dtype, copy=False)
    return coord, box, xp.astype(grid, coord.dtype, copy=False)


def topology_cell(
    atomic: "BaseAtomicModel", box: Array | None, local_box: Array | None
) -> Array | None:
    """Keep the physical lattice for mesh selection across a local geometry cast."""
    if box is not local_box and has_periodic_topology(atomic.required_topologies()):
        return box
    return local_box


def check_external_neighbors(atomic: "BaseAtomicModel", *, bounded: bool) -> None:
    """Require a local term that can use externally selected neighbor rows."""
    atomic.check_bounded_neighbors()
    if not bounded:
        raise ValueError("neighbor_list cannot be combined with a full neighbor graph.")
    if not needs_ranked_view(atomic):
        raise ValueError(
            "This model uses complete molecules without local neighbors. "
            "Omit neighbor_list."
        )


@dataclass(frozen=True)
class BoundedGeometry:
    """Model or archive geometry facts driving bounded neighborhood assembly."""

    rcut: float
    sel: tuple[int, ...]
    mixed_types: bool
    pair_excl: PairExclusions | None = None
    sort_neighbors: bool = False
    edge_precision: str | None = None
    complete_frames: bool = False
    has_local_edges: bool = True
    min_frame_size: int = 0
    max_frame_size: int | None = None
    query_type: int | None = None

    @property
    def limit(self) -> int:
        return sum(self.sel)

    @classmethod
    def from_atomic(
        cls,
        atomic: "BaseAtomicModel",
        *,
        has_grid: bool = False,
        preserve_holes: bool | None = None,
    ) -> "BoundedGeometry":
        """Read bounded neighborhood facts from a live atomic model."""
        sort_neighbors = (
            atomic.need_sorted_nlist_for_lower()
            if preserve_holes is None
            else not preserve_holes
        )
        return cls(
            rcut=atomic.get_rcut(),
            sel=tuple(atomic.get_sel()),
            mixed_types=atomic.mixed_types(),
            pair_excl=atomic.pair_excl,
            sort_neighbors=sort_neighbors,
            edge_precision=atomic.ranked_edge_precision(),
            complete_frames=atomic.requires_complete_frames(),
            has_local_edges=needs_ranked_view(atomic),
            min_frame_size=atomic.min_frame_size(),
            max_frame_size=atomic.max_frame_size(),
            query_type=atomic.get_ntypes() - 1 if has_grid else None,
        )


def assemble_bounded_graph(
    spec: BoundedGeometry,
    coord: Array,
    atype: Array,
    box: Array | None,
    build_local: Callable[[Array, Array, Array | None, int | None], NeighborGraph],
    *,
    n_node: Array | None = None,
    grid: Array | None = None,
    n_sources: int | None = None,
    pad_ragged: Callable[[Array, Array, Array], tuple[Array, Array]] | None = None,
    compact_ragged: Callable[[NeighborGraph, Array], tuple[NeighborGraph, Array]]
    | None = None,
) -> tuple[NeighborGraph, Array, Array | None]:
    """Assemble molecules, query points and ranked local edges in one order."""
    molecule = types = index = None
    if spec.complete_frames:
        molecule, types, index = pack_molecules(
            coord,
            atype,
            box,
            n_node,
            min_frame_size=spec.min_frame_size,
            max_frame_size=spec.max_frame_size,
        )
        if not spec.has_local_edges:
            return molecule, types, index
        box = None

    if n_node is not None:
        assert pad_ragged is not None
        coord, atype = pad_ragged(coord, atype, n_node)
    elif grid is not None:
        if spec.query_type is None:
            raise ValueError("The model does not accept grid queries.")
        n_sources = atype.shape[1]
        coord, atype = prepare_grid(coord, atype, grid, spec.query_type)

    graph = build_local(coord, atype, box, n_sources)
    if molecule is not None:
        return bind_molecular_edges(molecule, graph, atype), types, index
    if n_node is not None:
        assert compact_ragged is not None
        graph, flat_types = compact_ragged(graph, atype)
        return graph, flat_types, None
    return _rectangular_nodes(graph, atype)


def _rectangular_nodes(
    graph: NeighborGraph, atype: Array
) -> tuple[NeighborGraph, Array, Array]:
    """Retain input slots so node indices are independent of the padding mask."""
    xp = array_api_compat.array_namespace(atype)
    flat_types = xp.reshape(atype, (-1,))
    node_index = xp.arange(
        flat_types.shape[0], dtype=xp.int64, device=flat_types.device
    )
    return graph, flat_types, node_index


class CandidateSearch(Protocol):
    """Supply frame-local image endpoints without choosing physical neighbors."""

    owned: int | None
    first_atom_type: Array | None
    neighbor_slots: tuple[int, ...] | None

    def images(
        self, positions: Array, types: Array, cell: Array | None
    ) -> ImageEdges: ...


def select_images(
    edges: ImageEdges,
    types: Array,
    cell: Array | None,
    cutoff: float,
    pair_excl: PairExclusions | None,
    spec: BoundedGeometry | None,
    slots: tuple[int, ...] | None,
) -> NeighborGraph:
    """Apply the model cutoff and mixed limit before excluding selected pairs."""
    xp = array_api_compat.array_namespace(types)
    nf, width = types.shape
    centers, images = edges.centers, edges.images
    src, dst, shifts = edges.src, edges.dst, edges.image_shifts
    if spec is None or slots is not None or edges.rows is None:
        flat = xp.reshape(types, (-1,))
        keep = (xp_take_rows(flat, dst) >= 0) & (xp_take_rows(flat, src) >= 0)
        if shifts is not None:
            keep &= (src != dst) | xp.any(shifts != 0, axis=-1)
        if spec is None:
            if slots is not None:
                raise ValueError("Selected slots cannot supply a full neighbor graph.")
            graph = full_image_graph(cutoff, types, cell, edges, keep)
            return apply_pair_exclusion(graph, flat, pair_excl)
        origin = xp_take_rows(centers, dst)
        distance = xp.linalg.vector_norm(xp_stop_gradient(images - origin), axis=-1)
        if cell is not None and shifts is not None:
            keep &= _within_shell(cell, shifts, dst // width, cutoff)
        keep &= distance <= cutoff
    precision = spec.edge_precision
    edge_dtype = get_xp_precision(xp, precision) if precision else None
    if slots is not None:
        return ranked_image_graph(
            ImageEdges(centers, dst, src, xp.where(keep[:, None], images, origin)),
            types,
            cutoff,
            list(slots),
            pair_excl=pair_excl,
            edge_dtype=edge_dtype,
            occupied=keep,
            assigned_slots=True,
        )
    if edges.rows is not None:
        selected, _ = rank_image_rows(edges, cell, width, cutoff, spec.limit)
    else:
        selected = xp.nonzero(keep)[0]
        owners = (
            src if edges.stable_ids is None else xp_take_rows(edges.stable_ids, src)
        )
        order = nearest_neighbors(
            xp_take_rows(dst, selected),
            xp_take_rows(distance, selected),
            nf * width,
            spec.limit,
            owners=xp_take_rows(owners, selected),
            shifts=xp_take_rows(shifts, selected)
            if cell is not None and shifts is not None
            else None,
        )
        selected = xp_take_rows(selected, order)
    return ranked_image_graph(
        ImageEdges(
            edges.centers,
            xp_take_rows(edges.dst, selected),
            xp_take_rows(edges.src, selected),
            xp_take_rows(edges.images, selected),
        ),
        types,
        cutoff,
        list(spec.sel),
        pair_excl=pair_excl,
        edge_dtype=edge_dtype,
        sort_neighbors=spec.sort_neighbors,
    )


@dataclass(frozen=True, slots=True)
class AtomicNeighborhood:
    """Select local rows from the physical atoms of a rectangular frame."""

    atomic: "BaseAtomicModel"
    bounded: bool
    allow_bins: bool = True

    def __call__(
        self, frames: "AtomicFrames", *, candidates: CandidateSearch | None = None
    ) -> tuple[NeighborGraph, Array, Array]:
        return local_graph(
            self.atomic,
            frames.positions,
            frames.atom_types,
            frames.cell if frames.pbc else None,
            bounded_neighbors=self.bounded,
            allow_bins=self.allow_bins,
            candidates=candidates,
        )


def selected_slots(neighborhood: object) -> tuple[int, ...] | None:
    """Return the physical row contract of a bounded atom-only calculation.

    A composite consumes the complete mixed parent ranking. Its children
    still apply their prefixes, cutoffs and species quotas to that row.
    Only an independent species descriptor consumes final type blocks.
    """
    if not isinstance(neighborhood, AtomicNeighborhood) or not neighborhood.bounded:
        return None
    atomic = neighborhood.atomic
    if (
        atomic.requires_complete_frames()
        or atomic.requires_full_neighbors()
        or not atomic.supports_ranked_neighbors()
    ):
        return None
    sel = tuple(atomic.get_sel())
    if any(width < 0 for width in sel) or sum(sel) <= 0:
        return None
    if atomic.mixed_types():
        return (sum(sel),)
    descriptor = getattr(atomic, "descriptor", None)
    if descriptor is None:
        return None
    if any(child is not descriptor for child in descriptor.iter_leaf_descriptors()):
        return (sum(sel),)
    return sel if len(sel) == atomic.get_ntypes() else None


def local_graph(
    atomic: "BaseAtomicModel",
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    bounded_neighbors: bool = True,
    allow_bins: bool = True,
    candidates: CandidateSearch | None = None,
    neighbor_list: NeighborList | None = None,
    preserve_holes: bool | None = None,
    n_sources: int | None = None,
) -> tuple[NeighborGraph, Array, Array]:
    """Build a graph, flat types and their indices in the rectangular input.

    Full and bounded neighborhoods retain the rectangular node axis.
    Padding has no active edges and contributes no atomic outputs. A molecular
    component packs physical atoms and records their original layout in
    the token mask of its packed graph.

    Parameters
    ----------
    atomic
        Atomic model defining the cutoff, selection and pair exclusions.
    coord, atype
        Coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc) and types
        with shape (nf, nloc). Negative types mark padding.
    box
        Periodic cells or None for nonperiodic frames.
    bounded_neighbors
        Apply the model's selection limit unless it requires all neighbors.
    allow_bins
        Permit spatial bins for the ordered image search.
    candidates
        Physical image endpoints for atom-only rows.
    neighbor_list
        External source of bounded neighbor rows.
    preserve_holes
        Whether excluded neighbors keep their rank. By default a model that
        sorts the surviving neighbors removes holes.
    n_sources
        Number of atom columns preceding any query points.
    """
    if candidates is not None and (neighbor_list is not None or n_sources is not None):
        raise ValueError("Candidate images require a single atom-only search.")

    def from_images(
        positions: Array, types: Array, cell: Array | None, spec: BoundedGeometry | None
    ) -> NeighborGraph:
        assert candidates is not None
        graph = select_images(
            candidates.images(positions, types, cell),
            types,
            cell,
            atomic.get_rcut(),
            atomic.pair_excl,
            spec,
            candidates.neighbor_slots,
        )
        if candidates.first_atom_type is not None:
            graph.selection = replace(
                graph.selection, first_atom_type=candidates.first_atom_type
            )
        if candidates.owned is not None:
            xp = array_api_compat.array_namespace(types)
            # A partition is one physical frame. Its constant frame axis
            # selects a single sum instead of a scatter to one shared address.
            graph.n_node = xp.full(
                (1,), types.shape[1], dtype=xp.int64, device=types.device
            )
            graph.n_local = xp.full(
                (1,), candidates.owned, dtype=xp.int64, device=types.device
            )
        return graph

    if neighbor_list is not None:
        check_external_neighbors(atomic, bounded=bounded_neighbors)
    if not bounded_neighbors or atomic.requires_full_neighbors():
        if not atomic.uses_full_neighbors():
            raise NotImplementedError(
                "A full neighbor graph requires every component to support "
                "a mixed-type neighborhood without selection limits."
            )
        if candidates is not None:
            graph = from_images(coord, atype, box, None)
        else:
            xp = array_api_compat.array_namespace(atype)
            graph = dense_graph(
                coord, atype, box, atomic.get_rcut(), n_sources=n_sources
            )
            graph = apply_pair_exclusion(
                graph, xp.reshape(atype, (-1,)), atomic.pair_excl
            )
        return _rectangular_nodes(graph, atype)

    spec = BoundedGeometry.from_atomic(atomic, preserve_holes=preserve_holes)
    if candidates is not None and not spec.has_local_edges:
        raise ValueError(
            "Complete molecules without local terms do not use candidates."
        )

    def build_local(
        positions: Array, types: Array, cell: Array | None, sources: int | None
    ) -> NeighborGraph:
        if candidates is not None:
            return from_images(positions, types, cell, spec)
        return select_ranked_graph(
            spec,
            positions,
            types,
            cell,
            neighbor_list=neighbor_list,
            allow_bins=allow_bins,
            n_sources=sources,
        )

    graph, types, index = assemble_bounded_graph(
        spec, coord, atype, box, build_local, n_sources=n_sources
    )
    assert index is not None
    return graph, types, index


def select_ranked_graph(
    spec: BoundedGeometry,
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    allow_bins: bool = True,
    neighbor_list: NeighborList | None = None,
    n_sources: int | None = None,
) -> NeighborGraph:
    """Select mixed rows from ordered images or an external extended table."""
    xp = array_api_compat.array_namespace(coord)
    precision = spec.edge_precision
    edge_dtype = get_xp_precision(xp, precision) if precision else None
    if neighbor_list is None:
        return build_bounded_graph(
            coord,
            atype,
            box,
            spec.rcut,
            spec.limit,
            edge_dtype=edge_dtype,
            pair_excl=spec.pair_excl,
            preserve_holes=not spec.sort_neighbors,
            n_sources=n_sources,
            allow_bins=allow_bins,
        )
    if n_sources is not None:
        raise ValueError("External neighbor lists cannot supply query points.")
    rcut, sel = spec.rcut, list(spec.sel)
    sort_neighbors, mixed_types = spec.sort_neighbors, spec.mixed_types
    nf, nloc = atype.shape
    result = neighbor_list.candidates(
        xp.reshape(coord, (nf, nloc, 3)), atype, box, rcut, sel
    )
    if isinstance(result, ImageEdges):
        return select_images(result, atype, box, rcut, spec.pair_excl, spec, None)
    selected = isinstance(result, SelectedSlots)
    species_slots = isinstance(result, SelectedTypeSlots)
    if species_slots:
        if mixed_types or sort_neighbors or result.slots.shape[-1] != sum(sel):
            raise ValueError("Expected complete final species blocks")
        _check_type_slots(result, atype, sel)
    if selected:
        sort_neighbors = False
    edges, occupied = _candidate_images(*result, box, rcut, sum(sel), selected=selected)
    return ranked_image_graph(
        edges,
        atype,
        rcut,
        sel,
        pair_excl=spec.pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord.dtype,
        sort_neighbors=sort_neighbors,
        occupied=occupied,
        mixed_types=mixed_types,
        assigned_slots=species_slots,
    )


def _check_type_slots(result: SelectedTypeSlots, atype: Array, sel: list[int]) -> None:
    """Check extended image indices against their declared species blocks."""
    xp = array_api_compat.array_namespace(result.slots)
    nf, nloc, width = result.slots.shape
    rows = xp.reshape(result.slots, (nf, nloc * width))
    xp_check_all(
        (rows >= -1) & (rows < result.types.shape[1]),
        "Selected source is outside the image table",
    )
    indices = xp.where(rows >= 0, rows, 0)
    types = xp.take_along_axis(result.types, indices, axis=1)
    owners = xp.take_along_axis(result.owners, indices, axis=1)
    xp_check_all(
        (rows < 0) | ((owners >= 0) & (owners < nloc)),
        "Selected image requires a local owner",
    )
    local = xp.take_along_axis(atype, xp.where(rows < 0, 0, owners), axis=1)
    types = xp.reshape(types, result.slots.shape)
    xp_check_all(
        (result.slots < 0)
        | ((atype[:, :, None] >= 0) & (types == xp.reshape(local, types.shape))),
        "Selected images must match their physical atom types",
    )
    start = 0
    for species, size in enumerate(sel):
        block = slice(start, start + size)
        xp_check_all(
            (result.slots[:, :, block] < 0) | (types[:, :, block] == species),
            "Selected source type does not match its slot block",
        )
        start += size


def _candidate_images(
    positions: Array,
    types: Array,
    rows: Array,
    owners: Array,
    box: Array | None,
    rcut: float,
    limit: int,
    *,
    selected: bool,
) -> tuple[ImageEdges, Array]:
    """Rank candidates or retain the original columns of physical slots."""
    xp = array_api_compat.array_namespace(positions)
    nf, nloc, width = rows.shape
    nall = owners.shape[1]
    positions = xp.reshape(positions, (nf, nall, 3))
    centers = xp.reshape(positions[:, :nloc, :], (-1, 3))
    if selected and width > limit:
        raise ValueError(f"Expected at most {limit} selected slots, got {width}.")
    width = min(width, limit)
    rows = format_nlist(
        positions,
        rows,
        width,
        rcut,
        extra_nlist_sort=not selected,
        real_atoms=(types >= 0) & (owners >= 0) & (owners < nloc),
        owners=owners,
        box=box,
    )
    rows = xp.reshape(rows, (nf * nloc, width))
    valid = rows >= 0
    if selected and width:
        columns = xp.arange(width, dtype=xp.int64, device=rows.device)
        stop = xp.max(xp.where(valid, columns + 1, 0), axis=1)
        valid = columns < stop[:, None]
    dst, slot = xp.nonzero(valid)
    image = xp_take_rows(xp.reshape(rows, (-1,)), dst * width + slot)
    # A hole carries its center's position at every precision. An unrelated
    # atom can be a nonfinite placeholder even in a row with valid neighbors.
    occupied = image >= 0
    lookup, src, occupied = _mapped_images(
        owners, nloc, dst, xp.where(occupied, image, dst % nloc), occupied
    )
    source = xp_take_rows(xp.reshape(positions, (-1, 3)), lookup)
    return ImageEdges(centers, dst, src, source), occupied


def prepare_graph_fields(
    atomic: "BaseAtomicModel",
    graph: NeighborGraph,
    types: Array,
    index: Array,
    coord: Array,
    box: Array | None,
    aparam: Array | None,
    spin: Array | None,
    *,
    interactions: bool = True,
    exchange: "FrameExchange | None" = None,
) -> tuple[Array | None, Array | None, dict[str, Any] | None]:
    """Align atom parameters, spins and additional interactions with the graph.

    The input arrays use the original rectangular layout. The graph types and
    node indices retain the real atoms in frame order after any compaction.
    Embeddings depend only on the local features.
    """
    xp = array_api_compat.array_namespace(coord)
    nsites = math.prod(coord.shape) // 3

    def nodes(value: Array, width: int) -> Array:
        flat = xp.reshape(value, (nsites, width))
        if index.shape[0] == nsites:
            return flat
        return xp.take(flat, index, axis=0)

    topologies = None
    if interactions and atomic.required_topologies():
        positions = nodes(coord, 3)
        if exchange is None:
            topologies = atomic.build_topologies(
                positions, graph.n_node, box, atype=types, node_mask=types >= 0
            )
        else:
            if box is not None or graph.n_node.shape[0] != 1:
                raise ValueError("Distributed long-range sums require one open frame")
            pairs = DomainPairs(positions, exchange, atomic.pair_excl)
            topologies = {ALL_PAIRS: pairs}
    return (
        nodes(aparam, atomic.get_dim_aparam()) if aparam is not None else None,
        nodes(spin, 3) if spin is not None else None,
        topologies,
    )


def restore_model_output(
    result: Mapping[str, Array | None],
    fields: Mapping[str, OutputVariableDef],
    node_index: Array,
    nf: int,
    nloc: int,
    *,
    extra_nodes: tuple[str, ...] = (),
    grid: Array | None = None,
) -> dict[str, Array | None]:
    """Restore node fields to their input columns, filling padding with zeros.

    A single-atom batch can have the same number of nodes and frames.
    The output definition distinguishes their axes independently of sizes.
    With a grid, the first nloc columns contain the atoms and the remaining
    columns contain the queries. Each field selects its own output columns.
    """
    xp = array_api_compat.array_namespace(node_index)
    width = nloc
    if grid is not None:
        width += grid.shape[1] if grid.ndim == 3 else grid.shape[1] // 3
    size = nf * width
    compact = node_index.shape[0] != size
    restored = dict(result)
    for key, value in result.items():
        field = fields.get(key)
        if value is None or (
            key not in extra_nodes and (field is None or not field.atomic)
        ):
            continue
        if compact:
            value = expand_node_values(value, node_index, size)
        value = xp.reshape(value, (nf, width, *value.shape[1:]))
        if grid is not None:
            query = field is not None and field.query
            value = value[:, nloc:, ...] if query else value[:, :nloc, ...]
        restored[key] = value
    return restored
