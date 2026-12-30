# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distance-ranked neighbor graphs for local PyTorch models."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    build_bounded_graph,
    build_external_graph,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
    finalize_ranked_graph,
    ranked_image_graph,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.execution.neighbor.nvalchemi.bounded import (
    NvNeighborList,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
    require_nv_available,
)
from deepmd.execution.neighbor.vesin.bounded import (
    VesinNeighborList,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
    is_vesin_torch_available,
    require_vesin_available,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )


class AdaptiveNeighborList(NeighborList):
    """Prefer persistent Vesin searches for one frame and NVALCHEMI for batches.

    Either library can serve both cases when the other is unavailable.
    Inputs on other devices use the native bounded search.
    """

    def __init__(
        self, skin: float = 0.0, *, search: VesinNeighborSearch | None = None
    ) -> None:
        self._vesin = VesinNeighborList(skin=skin, search=search)
        self._nv = NvNeighborList()
        self._native = DefaultNeighborList()

    def build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
        *,
        pair_excl: PairExcludeMask | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Build extended image coordinates and the selected rows."""
        return self.resolve(coord, atype).build(
            coord, atype, box, rcut, sel, pair_excl=pair_excl
        )

    def resolve(
        self, coord: Any, atype: Any
    ) -> VesinNeighborList | NvNeighborList | DefaultNeighborList:
        """Select the persistent search for this batch on its input device."""
        device = getattr(coord, "device", None)
        if not isinstance(device, torch.device):
            # NumPy inputs can use the Vesin host adapter. Toolkit-Ops takes
            # tensors directly and never owns an array conversion.
            return self._vesin if is_vesin_torch_available() else self._native
        vesin_available = is_vesin_torch_available(device)
        if atype.shape[0] == 1 and vesin_available:
            return self._vesin
        if is_nv_available(device):
            return self._nv
        if vesin_available:
            return self._vesin
        return self._native


def validate_nlist_backend(method: str) -> None:
    """Check the bounded search name before applying model-specific rules."""
    supported = ("auto", "native", "vesin", "nv")
    if method not in supported:
        choices = ", ".join(map(repr, supported))
        raise ValueError(f"Unknown nlist_backend {method!r}. Choose one of {choices}.")


def make_neighbor_list(
    method: str,
    device: torch.device,
    skin: float = 0.0,
    *,
    search: VesinNeighborSearch | None = None,
) -> NeighborList | None:
    """Choose a bounded neighbor strategy. None selects native row construction."""
    validate_nlist_backend(method)
    if method == "auto":
        if is_vesin_torch_available(device) or is_nv_available(device):
            return AdaptiveNeighborList(skin=skin, search=search)
        return None
    if method == "vesin":
        require_vesin_available(device)
        return VesinNeighborList(skin=skin, search=search)
    if method == "nv":
        require_nv_available(device)
        return NvNeighborList()
    return None


def build_ranked_graph(
    coords: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    sel: list[int],
    *,
    pair_excl: PairExcludeMask | None,
    edge_dtype: torch.dtype | None,
    coord_dtype: torch.dtype,
    sort_neighbors: bool,
    mixed_types: bool = True,
    neighbor_list: NeighborList | ImageEdges | None = None,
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
    if type(neighbor_list) is AdaptiveNeighborList:
        neighbor_list = neighbor_list.resolve(coords, atype)
    if neighbor_list is None or type(neighbor_list) is DefaultNeighborList:
        graph = build_bounded_graph(
            coords,
            atype,
            box,
            rcut,
            sum(sel),
            method="dense" if neighbor_list is None else "auto",
            edge_dtype=edge_dtype,
            coord_dtype=coord_dtype,
            preserve_holes=not sort_neighbors,
        )
        return finalize_ranked_graph(
            graph, atype, pair_excl, sort_neighbors=sort_neighbors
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
        )
    has_pair_excl = pair_excl is not None and bool(pair_excl.get_exclude_types())
    edges = neighbor_list.ranked_edges(
        coords,
        atype,
        box,
        rcut,
        sel,
        mixed_types=mixed_types,
        require_order=sort_neighbors or has_pair_excl,
    )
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
    )
