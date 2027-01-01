# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selection and dispatch of full-cutoff neighbor searches."""

from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.conditions.inputs import (
    matches_atom_layout,
)
from deepmd.dpmodel.neighbor.local.graph import (
    ImageEdges,
    compact_nodes,
)
from deepmd.dpmodel.neighbor.local.selection import (
    ranked_image_graph,
)
from deepmd.execution.geometry.candidates import (
    build_external_graph,
)
from deepmd.execution.search import cell_list as cell_graph_builder
from deepmd.execution.search import nvalchemi_availability as nv_runtime
from deepmd.execution.search import nvalchemi_ragged as ragged
from deepmd.execution.search import vesin as vesin_search
from deepmd.execution.search.ase import (
    build_neighbor_graph_ase,
)
from deepmd.execution.search.dense import (
    DefaultNeighborList,
    build_bounded_graph,
    build_neighbor_graph,
)
from deepmd.execution.search.nvalchemi_matrix import (
    NvNeighborList,
    build_neighbor_graph_nv,
)
from deepmd.execution.search.vesin import (
    VesinNeighborList,
    build_neighbor_graph_vesin,
)
from deepmd.tensors.array_api import (
    xp_type_indices,
)

if TYPE_CHECKING:
    import numpy as np

    from deepmd.atomistic.neighbors import (
        NeighborList,
    )
    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.execution.search.vesin import (
        VesinNeighborSearch,
    )

log = logging.getLogger(__name__)
_warned_auto_no_nv = False


def requested_graph_method(model: object, method: str | None) -> str | None:
    """Prefer a call-specific search over the model's configured strategy."""
    return (
        method if method is not None else getattr(model, "neighbor_graph_method", None)
    )


def resolve_graph_builder(
    requested: str,
    device: torch.device,
    nf: int | None = None,
) -> str:
    """Validate an inference search, deferring automatic selection until batching.

    Explicit cell lists always search on the host. Device-resident searches
    use the model device and must be available before a session can use them.
    """
    if requested == "auto":
        if nf is None:
            return "auto"
        if type(nf) is not int or nf < 1:
            raise ValueError(f"nf must be a positive int, got {nf!r}")
        if device.type == "cpu" and cell_graph_builder.is_cell_search_available():
            return "cell"
        # Vesin processes one frame per call. NVALCHEMI batches CUDA frames.
        if nf == 1 and vesin_search.is_vesin_torch_available(device):
            return "vesin"
        return _batched_graph_builder(device, training=False)
    if requested == "cell":
        cell_graph_builder.require_cell_search()
    elif requested == "vesin":
        vesin_search.require_vesin_available(device)
    elif requested == "nv":
        nv_runtime.require_nv_available(device, "neighbor_graph_method='nv'")
    elif requested not in ("dense", "ase"):
        raise ValueError(
            f"Unknown neighbor_graph_method {requested!r}; "
            "expected 'auto', 'dense', 'ase', 'cell', 'vesin', or 'nv'."
        )
    return requested


def resolve_neighbor_graph_method(requested: str, device: torch.device) -> str:
    """Resolve the training policy once per device before constructing batches."""
    if requested == "auto":
        return _batched_graph_builder(device, training=True)
    if requested == "dense":
        return "dense"
    if requested != "nv":
        raise ValueError(
            f"unknown training neighbor_graph_method {requested!r}; "
            "use 'auto', 'dense', or 'nv'"
        )
    if device.type != "cuda":
        raise ValueError(
            "neighbor_graph_method='nv' requires a CUDA training device, "
            f"got {device!s}"
        )
    nv_runtime.require_nv_available(device, "neighbor_graph_method='nv'")
    return "nv"


def _batched_graph_builder(device: torch.device, *, training: bool) -> str:
    """Choose a batched device search and report an unavailable CUDA backend."""
    global _warned_auto_no_nv
    if device.type != "cuda":
        return "dense"
    if nv_runtime.is_nv_available(device):
        return "nv"
    # Training resolves once per rank. Inference can create multiple sessions
    # and resolve each independently for single and multi-frame batches.
    if training or not _warned_auto_no_nv:
        log.warning(
            "Falling back from neighbor_graph_method='auto' to the dense graph builder: %s",
            nv_runtime.nv_unavailable_reason(device),
        )
        if not training:
            _warned_auto_no_nv = True
    return "dense"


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
    width = 0
    if nf:
        # Read the bounds and validity with the width needed for allocation.
        minimum, maximum = torch.aminmax(counts)
        width, smallest, total, real = torch.stack(
            (maximum, minimum, counts.sum(), (atype >= 0).all())
        ).tolist()
        if smallest < 0:
            raise ValueError("Ragged batches require nonnegative frame counts.")
        if not real:
            raise ValueError("Ragged batches accept real atoms only (atype >= 0).")
    else:
        total = 0
    if width > natoms or total != natoms:
        raise ValueError(f"Ragged batch counts do not sum to {natoms} atoms.")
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

    The detached single-frame NV search wraps the rectangular coordinates
    before selecting real atoms to preserve cutoff ties.
    """
    if method == "nv" and ragged.supports_flat_nv_search(coord, atype, box, rcut):
        mask = atype >= 0
        index = torch.nonzero(mask.reshape(-1)).flatten()
        types = select_nodes(atype.reshape(-1), index)
        if len(atype) == 1 and index.numel():
            graph = ragged.build_single_frame_graph_nv(
                coord, types, index, box, rcut, pair_excl, with_csr=with_csr
            )
        else:
            graph = ragged.try_build_flat_neighbor_graph_nv(
                select_nodes(coord.reshape(atype.numel(), 3), index),
                types,
                mask.sum(dim=1),
                box,
                rcut,
                pair_excl,
                with_csr=with_csr,
            )
        if graph is not None:
            return graph, types, index

    graph = build_neighbor_graph_for_method(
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
    graph = build_neighbor_graph_for_method(
        method, padded_coord, padded_atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return compact_nodes(graph, padded_atype.reshape(-1) >= 0)[0]


def build_neighbor_graph_for_method(
    method: str,
    coord: np.ndarray | torch.Tensor,
    atype: np.ndarray | torch.Tensor,
    box: np.ndarray | torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Build a full neighborhood on the input device.

    Dense and ASE searches also accept NumPy arrays. Cell, Vesin and
    NVALCHEMI searches take tensors.
    """
    if method == "vesin":
        return build_neighbor_graph_vesin(
            coord,
            atype,
            box,
            rcut,
            with_csr=with_csr,
            canonicalize=canonicalize,
            pair_excl=pair_excl,
            search=search,
        )
    if method == "dense":
        build = build_neighbor_graph
    elif method == "ase":
        build = build_neighbor_graph_ase
    elif method == "cell":
        build = cell_graph_builder.build_neighbor_graph_cell
    elif method == "nv":
        build = build_neighbor_graph_nv
    else:
        raise ValueError(
            f"unknown neighbor_graph_method {method!r}; use 'dense', 'ase', "
            "'cell', 'vesin', or 'nv'"
        )
    return build(
        coord,
        atype,
        box,
        rcut,
        with_csr=with_csr,
        canonicalize=canonicalize,
        pair_excl=pair_excl,
    )


def build_ranked_graph(
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExclusions | None,
    edge_dtype: torch.dtype | None,
    coord_dtype: torch.dtype,
    sort_neighbors: bool,
    mixed_types: bool = True,
    neighbor_list: NeighborList | ImageEdges | None = None,
    method: str = "dense",
    with_csr: bool = False,
) -> NeighborGraph:
    """Select the bounded neighborhood and bind its differentiable geometry.

    ASE supplies preselected images. Device searches receive tensors in
    input precision. The mixed limit precedes model exclusions. Inference
    providers with separate species budgets assign them before the model's
    own cutoff check. Direct strategies supply mixed candidates.
    """
    nf, nloc = atype.shape
    coords = coords.reshape(nf, nloc, 3)
    # A user strategy may override a built-in search. Its supplied rows,
    # including exclusions and explicit holes, define the candidate order.
    if neighbor_list is None and method in ("auto", "vesin", "nv"):
        method = resolve_graph_builder(method, coords.device, nf=nf)
        if method == "vesin":
            neighbor_list = VesinNeighborList()
        elif method == "nv":
            neighbor_list = NvNeighborList()
    if neighbor_list is None or type(neighbor_list) is DefaultNeighborList:
        return build_bounded_graph(
            coords,
            atype,
            box,
            rcut,
            sum(sel),
            method=method if neighbor_list is None and method != "cell" else "auto",
            edge_dtype=edge_dtype,
            coord_dtype=coord_dtype,
            pair_excl=pair_excl,
            preserve_holes=not sort_neighbors,
            with_csr=with_csr,
        )
    if type(neighbor_list) not in (NvNeighborList, VesinNeighborList):
        return build_external_graph(
            coords,
            atype,
            box,
            rcut,
            sel,
            neighbor_list=neighbor_list,
            pair_excl=pair_excl,
            edge_dtype=edge_dtype,
            coord_dtype=coord_dtype,
            sort_neighbors=sort_neighbors,
            mixed_types=mixed_types,
            with_csr=with_csr,
        )
    edges = neighbor_list.ranked_edges(coords, atype, box, rcut, sum(sel))
    return ranked_image_graph(
        edges,
        atype,
        rcut,
        sel,
        pair_excl=pair_excl,
        edge_dtype=edge_dtype,
        coord_dtype=coord_dtype,
        sort_neighbors=sort_neighbors,
        mixed_types=mixed_types,
        with_csr=with_csr,
    )
