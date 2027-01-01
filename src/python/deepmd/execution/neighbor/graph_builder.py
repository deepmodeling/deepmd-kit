# SPDX-License-Identifier: LGPL-3.0-or-later
"""Selection and dispatch of full-cutoff neighbor searches."""

from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.dpmodel.array_api import (
    xp_type_indices,
)
from deepmd.dpmodel.conditions import (
    matches_atom_layout,
)
from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    build_neighbor_graph,
    build_neighbor_graph_ase,
    canonicalize_neighbor_graph,
    compact_nodes,
    neighbor_graph_from_ijs,
)
from deepmd.execution.neighbor import (
    canonical_graph,
    cell_graph_builder,
)
from deepmd.execution.neighbor.nvalchemi import (
    ragged,
)
from deepmd.execution.neighbor.nvalchemi import runtime as nv_runtime
from deepmd.execution.neighbor.nvalchemi.graph import (
    build_neighbor_graph_nv,
)
from deepmd.execution.neighbor.vesin import search as vesin_search
from deepmd.execution.neighbor.vesin.graph import (
    build_canonical_graph_vesin,
    build_neighbor_graph_vesin,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )
    from deepmd.execution.neighbor.vesin.search import (
        VesinNeighborSearch,
    )

log = logging.getLogger(__name__)
_warned_auto_no_nv = False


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


def inference_search_device(method: str, device: torch.device) -> torch.device | None:
    """Return the tensor search device or None for a NumPy host search."""
    if method in ("dense", "ase"):
        return None
    return torch.device("cpu") if method == "cell" else device


def guarantees_reciprocal_edges(method: str, pair_excl: PairExclusions | None) -> bool:
    """Check whether every retained pair has both image directions.

    Dense ghost subtraction can round one member of a pair across the cutoff
    in a skew cell. Filtered searches also require explicit validation.
    """
    return pair_excl is None and method in ("cell", "ase", "vesin", "nv")


def build_inference_graph(
    method: str,
    coord: np.ndarray | torch.Tensor,
    atype: np.ndarray | torch.Tensor,
    box: np.ndarray | torch.Tensor | None,
    rcut: float,
    pair_excl: PairExclusions | None,
    *,
    automatic: bool,
    canonical: bool,
    with_source_csr: bool,
    edge_dtype: torch.dtype,
    has_padding: bool,
    search: VesinNeighborSearch,
) -> NeighborGraph | CanonicalGraph:
    """Search complete frames without renumbering the rectangular node axis.

    The host supplies padding information to avoid a device reduction.
    Only unfiltered device searches can supply compact rows directly.
    """
    nf, width = atype.shape
    if (nf == 0 or width == 0) and not canonical:
        # No endpoint exists for a masked storage slot in an empty graph.
        empty = np.empty(0, dtype=np.int64)
        return neighbor_graph_from_ijs(
            empty,
            empty,
            empty.reshape(0, 3),
            np.empty((nf, 0, 3), dtype=np.float64),
            None,
            empty,
            np.zeros(nf, dtype=np.int64),
            layout=GraphLayout(min_edges=0),
            canonicalize=True,
        )
    if pair_excl is None and isinstance(coord, torch.Tensor):
        if method == "cell" and nf == 1 and not has_padding:
            return cell_graph_builder.build_neighbor_graph_fused(
                coord.reshape(-1, 3),
                atype.reshape(-1),
                box.reshape(3, 3) if box is not None else None,
                rcut,
                edge_dtype=edge_dtype,
            )
        # Small compact frames can fill destination rows directly. Vesin
        # handles wider frames and cells outside the native image bounds.
        native_first = (
            automatic
            and canonical
            and method == "vesin"
            and coord.is_cuda
            and nf == 1
            and ragged.within_native_frame_limit(width, periodic=box is not None)
        )
        # Compacting a padded frame would change the offsets of later frames.
        if (method == "nv" or native_first) and not has_padding:
            positions = coord.reshape(-1, 3)
            types = atype.reshape(-1)
            counts = types.new_full((nf,), width)
            if canonical:
                graph = ragged.build_canonical_graph_nv(
                    positions,
                    types,
                    counts,
                    box,
                    rcut,
                    with_source_csr=with_source_csr,
                    allow_matrix=method == "nv",
                )
            else:
                graph = ragged.try_build_flat_neighbor_graph_nv(
                    positions, types, counts, box, rcut, None, with_csr=True
                )
            if graph is not None:
                return graph
        if method == "vesin" and canonical:
            return build_canonical_graph_vesin(
                coord,
                box.reshape(nf, 3, 3) if box is not None else None,
                rcut,
                search,
                node_mask=atype >= 0 if has_padding else None,
                with_source_csr=with_source_csr,
            )
    return build_neighbor_graph_for_method(
        method, coord, atype, box, rcut, pair_excl, canonicalize=True, search=search
    )


def canonical_graph_for_inference(
    graph: NeighborGraph,
    method: str,
    node_count: int,
    *,
    pair_excl: PairExclusions | None,
    requires_reciprocal: bool,
) -> CanonicalGraph:
    """Pack a single-domain search result after transfer to the model device."""
    if not graph.destination_sorted:
        graph = canonicalize_neighbor_graph(graph, node_count)
    result = canonical_graph.canonical_graph_from_neighbor_graph(graph)
    if requires_reciprocal and not guarantees_reciprocal_edges(method, pair_excl):
        canonical_graph.validate_reciprocal_canonical_graph(result)
    return result
