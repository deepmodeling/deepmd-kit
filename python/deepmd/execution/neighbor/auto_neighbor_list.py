# SPDX-License-Identifier: LGPL-3.0-or-later
"""Batch-aware selection of persistent torch neighbor-list strategies."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.neighbor.default import (
    DefaultNeighborList,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.execution.neighbor.nv_nlist import (
    NvNeighborList,
    is_nv_available,
    require_nv_available,
)
from deepmd.execution.neighbor.vesin_neighbor_list import (
    VesinNeighborList,
    is_vesin_torch_available,
    require_vesin_available,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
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


def make_neighbor_list(
    method: str,
    device: torch.device,
    skin: float = 0.0,
    *,
    search: VesinNeighborSearch | None = None,
) -> NeighborList | None:
    """Choose a bounded neighbor strategy. None selects native row construction."""
    if method == "native":
        return None
    if method == "auto":
        if is_vesin_torch_available(device) or is_nv_available(device):
            return AdaptiveNeighborList(skin=skin, search=search)
        return None
    if method == "vesin":
        require_vesin_available(device)
        return VesinNeighborList(skin=skin, search=search)
    if method == "nv":
        require_nv_available(device, "NV neighbor search")
        return NvNeighborList()
    raise ValueError(
        f"Unknown neighbor backend {method!r}; expected 'auto', 'native', 'vesin', or 'nv'."
    )
