# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame-to-graph maps for reference prediction and atomic calibration."""

from collections.abc import (
    Callable,
    Mapping,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
    build_external_graph,
    build_neighbor_graph,
    build_neighbor_graph_ase,
    compact_nodes,
    expand_node_values,
    pack_molecules,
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

if TYPE_CHECKING:
    from .base_atomic_model import (
        BaseAtomicModel,
    )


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
    if grid is None:
        return coord, box, None
    if aparam is not None:
        raise ValueError("Grid queries do not accept atomic parameters.")
    xp = array_api_compat.array_namespace(coord, grid)
    if xp.isdtype(coord.dtype, "integral"):
        coord = xp.astype(coord, xp.float64)
    if box is not None:
        box = xp.astype(box, coord.dtype, copy=False)
    return coord, box, xp.astype(grid, coord.dtype, copy=False)


def build_ranked_graph(
    atomic: "BaseAtomicModel",
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    neighbor_list: NeighborList | None = None,
    preserve_holes: bool | None = None,
    n_sources: int | None = None,
    method: str = "auto",
    with_csr: bool = False,
    external_search: Callable[..., NeighborGraph] = build_external_graph,
) -> NeighborGraph:
    """Select mixed rows before exclusions, type quotas and child cutoffs.

    The model sets the endpoint precision and decides whether excluded
    positions retain their rank. External providers can supply candidate
    images directly on the execution device.
    """
    xp = array_api_compat.array_namespace(coord)
    precision = atomic.ranked_edge_precision()
    edge_dtype = get_xp_precision(xp, precision) if precision is not None else None
    sort_neighbors = atomic.need_sorted_nlist_for_lower()
    if neighbor_list is not None:
        if n_sources is not None:
            raise ValueError("External neighbor lists cannot supply query points.")
        return external_search(
            coord,
            atype,
            box,
            atomic.get_rcut(),
            atomic.get_sel(),
            neighbor_list=neighbor_list,
            pair_excl=atomic.pair_excl,
            edge_dtype=edge_dtype,
            coord_dtype=coord.dtype,
            sort_neighbors=sort_neighbors,
            mixed_types=atomic.mixed_types(),
        )
    return build_bounded_graph(
        coord,
        atype,
        box,
        atomic.get_rcut(),
        atomic.get_nsel(),
        method=method,
        with_csr=with_csr,
        edge_dtype=edge_dtype,
        pair_excl=atomic.pair_excl,
        preserve_holes=not sort_neighbors if preserve_holes is None else preserve_holes,
        n_sources=n_sources,
    )


def build_batch_graph(
    atomic: "BaseAtomicModel",
    coord: Array,
    atype: Array,
    box: Array | None,
    *,
    method: str | None = None,
    neighbor_list: NeighborList | None = None,
    preserve_holes: bool | None = None,
    n_sources: int | None = None,
) -> tuple[NeighborGraph, Array, Array]:
    """Build a graph, flat types and their indices in the rectangular input.

    Full neighborhoods use the requested search or an all-pairs search by
    default. Bounded neighborhoods retain the original columns because vacant
    slots can depend on the type at the first column. A molecular component
    instead reads that information from the token mask of its packed graph.

    Parameters
    ----------
    atomic
        Atomic model defining the cutoff, selection and pair exclusions.
    coord, atype
        Coordinates with shape (nf, nloc, 3) or (nf, 3 * nloc) and types
        with shape (nf, nloc). Negative types mark padding.
    box
        Periodic cells or None for nonperiodic frames.
    method
        Explicit full-cutoff search, either "dense" or "ase".
    neighbor_list
        External source of bounded neighbor rows.
    preserve_holes
        Whether excluded neighbors keep their rank. By default a model that
        sorts the surviving neighbors removes holes.
    n_sources
        Number of atom columns preceding any query points.
    """
    xp = array_api_compat.array_namespace(atype)
    flat = xp.reshape(atype, (-1,))
    if method is not None or atomic.requires_full_neighbor_list():
        if neighbor_list is not None:
            atomic.check_bounded_neighbors()
            raise ValueError(
                "neighbor_list cannot be combined with a full neighbor graph."
            )
        if not (atomic.mixed_types() and atomic.uses_graph_lower()):
            raise NotImplementedError(
                "A full neighbor graph requires every component to support "
                "a mixed-type neighborhood without selection limits."
            )
        if method in (None, "dense"):
            graph = build_neighbor_graph(
                coord,
                atype,
                box,
                atomic.get_rcut(),
                pair_excl=atomic.pair_excl,
                n_sources=n_sources,
            )
        elif method == "ase":
            if n_sources is not None:
                raise ValueError("ASE neighbor searches cannot supply query points.")
            graph = build_neighbor_graph_ase(
                coord, atype, box, atomic.get_rcut(), pair_excl=atomic.pair_excl
            )
        else:
            raise ValueError(
                f"Unknown neighbor_graph_method {method!r}. Expected 'dense' or 'ase'."
            )
        graph, index = compact_nodes(graph, flat >= 0)
        return graph, xp.take(flat, index, axis=0), index

    molecule = None
    if atomic.requires_complete_frames():
        molecule, types, index = pack_molecules(
            coord,
            atype,
            box,
            min_frame_size=atomic.min_frame_size(),
            max_frame_size=atomic.max_frame_size(),
        )
        assert index is not None
        if not atomic.uses_neighbor_slots:
            return molecule, types, index
        box = None
    graph = build_ranked_graph(
        atomic,
        coord,
        atype,
        box,
        neighbor_list=neighbor_list,
        preserve_holes=preserve_holes,
        n_sources=n_sources,
    )
    if molecule is not None:
        if index.shape[0] != flat.shape[0]:
            graph, _ = compact_nodes(graph, flat >= 0)
        graph.coord = molecule.coord
        graph.token_mask = molecule.token_mask
        return graph, types, index
    index = xp.arange(
        flat.shape[0], dtype=xp.int64, device=array_api_compat.device(flat)
    )
    return graph, flat, index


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
    embedding_output: str | None = None,
) -> tuple[Array | None, Array | None, dict[str, Any] | None]:
    """Align atom parameters, spins and additional interactions with the graph.

    The input arrays use the original rectangular layout. The graph types and
    node indices retain the real atoms in frame order after any compaction.
    Embeddings depend only on the local features.
    """
    xp = array_api_compat.array_namespace(coord)
    nsites = array_api_compat.size(coord) // 3

    def nodes(value: Array, width: int) -> Array:
        flat = xp.reshape(value, (nsites, width))
        if index.shape[0] == nsites:
            return flat
        return xp.take(flat, index, axis=0)

    topologies = None
    if embedding_output is None and atomic.required_topologies():
        topologies = atomic.build_topologies(
            nodes(coord, 3),
            graph.n_node,
            box,
            atype=types,
            node_mask=types >= 0,
        )
    return (
        nodes(aparam, atomic.get_dim_aparam()) if aparam is not None else None,
        nodes(spin, 3) if spin is not None else None,
        topologies,
    )


def restore_model_output(
    result: Mapping[str, Array],
    fields: dict[str, OutputVariableDef],
    node_index: Array,
    nf: int,
    nloc: int,
    *,
    extra_nodes: tuple[str, ...] = (),
    grid: Array | None = None,
) -> dict[str, Array]:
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
