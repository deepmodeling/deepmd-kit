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

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
    build_neighbor_graph_ase,
    compact_nodes,
)
from deepmd.execution.neighbor import (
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
    build_neighbor_graph_vesin,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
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
    coord: torch.Tensor, atype: torch.Tensor, n_node: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Widen ragged frames for a rectangular candidate search."""
    nf = int(n_node.shape[0])
    width = int(n_node.max()) if nf else 0
    # Position of each flat node in the padded batch, built without a pass over
    # the frames: its frame times the width, plus its rank within that frame.
    frame = torch.repeat_interleave(
        torch.arange(nf, dtype=n_node.dtype, device=n_node.device),
        n_node,
        output_size=coord.shape[0],
    )
    offset = torch.cumsum(n_node, 0) - n_node
    # The node total is the leading axis of the flat coordinates, so it is read
    # from the shape rather than from ``n_node.sum()``: summing on the device
    # and reading the result back synchronizes the stream once per step.
    slot = (
        torch.arange(coord.shape[0], dtype=n_node.dtype, device=n_node.device)
        - offset[frame]
    )
    padded_index = frame * width + slot

    padded_coord = coord.new_zeros((nf * width, 3))
    # A negative type excludes padding from the geometric search.
    padded_atype = atype.new_full((nf * width,), -1)
    padded_coord[padded_index] = coord
    padded_atype[padded_index] = atype
    padded_coord = padded_coord.reshape(nf, width, 3)
    padded_atype = padded_atype.reshape(nf, width)

    return padded_coord, padded_atype


def _build_ragged_neighbor_graph_padded(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None,
    *,
    with_csr: bool = False,
) -> NeighborGraph:
    """Widen a flat ragged batch to a rectangular shape, search, and compact back."""
    padded_coord, padded_atype = pad_frames(coord, atype, n_node)
    graph = build_neighbor_graph_for_method(
        method, padded_coord, padded_atype, box, rcut, pair_excl, with_csr=with_csr
    )
    return compact_nodes(graph, padded_atype.reshape(-1) >= 0)[0]


def build_ragged_neighbor_graph(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    n_node: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None,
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
        Local atom types with shape ``(N,)``.
    n_node : torch.Tensor
        Atoms per frame with shape ``(nf,)``.
    box : torch.Tensor or None
        Simulation cell with shape ``(nf, 3, 3)``, or ``None`` for non-periodic.
    rcut : float
        Cutoff radius.
    pair_excl : PairExcludeMask or None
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
    return _build_ragged_neighbor_graph_padded(
        method, coord, atype, n_node, box, rcut, pair_excl, with_csr=with_csr
    )


def build_neighbor_graph_for_method(
    method: str,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    pair_excl: PairExcludeMask | None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Build a carry-all graph with the selected neighbor search."""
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
