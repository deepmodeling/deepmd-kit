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

from deepmd.execution.search import cell_list as cell_graph_builder
from deepmd.execution.search import nvalchemi_availability as nv_runtime
from deepmd.execution.search import vesin as vesin_search
from deepmd.execution.search.ase import (
    build_neighbor_graph_ase,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.execution.search.nvalchemi_matrix import (
    build_neighbor_graph_nv,
)
from deepmd.execution.search.vesin import (
    build_neighbor_graph_vesin,
)

if TYPE_CHECKING:
    import numpy as np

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
    if method in ("vesin", "cell", "nv") and not isinstance(coord, torch.Tensor):
        raise ValueError(f"Search method {method!r} requires Torch tensors.")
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


def allow_cell_bins(method: str) -> bool:
    """Resolve a bounded search without changing the model's slot contract."""
    if method == "auto":
        return True
    if method == "dense":
        return False
    raise ValueError(f"Unsupported graph search {method!r}. Expected auto or dense.")
