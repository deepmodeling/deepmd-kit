# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent geometric neighbor searches shared by inference input schemas."""

from __future__ import (
    annotations,
)

from functools import (
    lru_cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from packaging.version import (
    Version,
)

from deepmd.atomistic.cell import (
    normalize_coord,
)
from deepmd.atomistic.neighbors import (
    NeighborList,
)
from deepmd.execution.geometry.candidates import (
    ImageCandidates,
    build_neighbor_graph_from_frames,
    frame_pairs,
    image_search_radius,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    resolve_device,
)

if TYPE_CHECKING:
    from vesin_torch import NeighborList as VesinCalculator

    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.graph import (
        GraphLayout,
        ImageEdges,
        NeighborGraph,
    )


# Only an explicit device index is stable across torch.cuda.device scopes.
_resolve_indexed_device = lru_cache(resolve_device)


def require_vesin_available(device: torch.device | str) -> type[VesinCalculator]:
    """Load the binding, following the current device for bare CUDA requests."""
    if isinstance(device, torch.device) and device.index is not None:
        device = _resolve_indexed_device(device)
    else:
        device = resolve_device(device)
    if device.type != "cpu" and not is_nvidia(device):
        raise ValueError(
            f"Vesin requires CPU or NVIDIA CUDA tensors, got {device} "
            "without NVIDIA CUDA support in PyTorch."
        )
    try:
        from vesin_torch import (
            NeighborList,
            __version__,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        raise ImportError(
            f"Vesin neighbor search on {device} requires vesin[torch]>=0.7 "
            f"compatible with the installed PyTorch. Could not load vesin_torch ({err})."
        ) from err
    if Version(__version__) < Version("0.7"):
        raise ImportError(
            "Vesin neighbor search requires vesin[torch]>=0.7 for CUDA stream "
            f"support and coincident atoms, found vesin-torch {__version__}."
        )
    return NeighborList


def is_vesin_torch_available(device: torch.device | str = "cpu") -> bool:
    """Check whether automatic selection can use Vesin on the target device."""
    try:
        require_vesin_available(device)
    except (ImportError, RuntimeError, ValueError):
        return False
    return True


class VesinNeighborSearch:
    """Reuse a Vesin calculator per frame while returning independent arrays."""

    def __init__(self, *, sorted: bool = False) -> None:
        self.sorted = sorted
        self._key: tuple[float, torch.device] | None = None
        self._frames: dict[int, VesinCalculator] = {}

    def clear(self) -> None:
        """Release the calculators and their workspaces."""
        self._frames.clear()
        self._key = None

    def compute(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        rcut: float,
        *,
        frame: int = 0,
        return_vectors: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return neighbor indices and image shifts or displacement vectors.

        Parameters
        ----------
        positions : torch.Tensor
            Coordinates in angstrom with shape (N, 3). The search detaches
            these coordinates and runs on their device.
        cell : torch.Tensor or None
            Cell vectors in angstrom with shape (3, 3), with the same dtype
            and device as ``positions``. None selects non-periodic boundaries.
        rcut : float
            Neighbor cutoff radius in angstrom.
        frame : int, optional
            Non-negative cache slot, by default 0. Each frame in a batch uses
            a distinct slot, reused for its successive configurations.
        return_vectors : bool, optional
            Return neighbor-minus-center vectors in angstrom instead of
            lattice shifts. These vectors are detached from the coordinates
            and are intended for inference with explicit force outputs.

        Returns
        -------
        ii : torch.Tensor
            Local center indices with shape (E,), int64.
        jj : torch.Tensor
            Local neighbor indices with shape (E,), int64.
        geometry : torch.Tensor
            Integer lattice shifts with shape (E, 3), int64, or displacement
            vectors with the dtype of ``positions`` when ``return_vectors``
            is True. Outputs reside on the device of ``positions``.
        """
        device = positions.device
        if cell is not None and cell.device != device:
            raise ValueError(
                f"Vesin requires a cell on the coordinate device {device}, got {cell.device}."
            )
        key = (float(rcut), device)
        if self._key != key:
            self._neighbor_list = require_vesin_available(device)
            self._frames.clear()
            self._key = key
        calculator = self._frames.get(frame)
        if calculator is None:
            calculator = self._neighbor_list(
                cutoff=rcut, full_list=True, sorted=self.sorted
            )
            self._frames[frame] = calculator
        box = (
            cell
            if cell is not None
            else torch.zeros((3, 3), dtype=positions.dtype, device=device)
        )
        points = positions.detach()
        periodic = torch.full((3,), cell is not None, dtype=torch.bool, device=device)
        quantities = "ijD" if return_vectors else "ijS"
        try:
            ii, jj, geometry = calculator.compute(
                points, box.detach(), periodic, quantities=quantities, copy=True
            )
        except RuntimeError as error:
            # An empty CUDA search can leave the output pointers null. A
            # fixed-capacity search supplies storage even for zero pairs and
            # reports the actual count independently of its output capacity.
            if device.type != "cuda" or str(error) != (
                "The specified pointer resides on host memory and is not "
                "registered with any CUDA device."
            ):
                raise
            probe = self._neighbor_list(cutoff=rcut, full_list=True, fixed_n_pairs=1)
            ii, jj, geometry, count = probe.compute(
                points, box.detach(), periodic, quantities=quantities + "n"
            )
            if int(count) != 0:
                raise
            ii, jj, geometry = ii[:0], jj[:0], geometry[:0]
        if not return_vectors:
            geometry = geometry.to(torch.int64)
        return ii, jj, geometry


def _wrapped_coordinates(coord: torch.Tensor, box: torch.Tensor | None) -> torch.Tensor:
    # Vesin represents lattice shifts with bounded integer indices. Use
    # the same wrapped endpoints for search and differentiable reconstruction.
    if box is None or not coord.numel():
        return coord
    cells = box.reshape(-1, 3, 3)
    wrapped = normalize_coord(coord.reshape(cells.shape[0], -1, 3), cells)
    return wrapped.reshape_as(coord)


def build_neighbor_graph_vesin(
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    layout: GraphLayout | None = None,
    *,
    with_csr: bool = False,
    canonicalize: bool = False,
    pair_excl: PairExclusions | None = None,
    compact: bool = False,
    search: VesinNeighborSearch | None = None,
) -> NeighborGraph:
    """Use ``vesin_torch`` to find all local pairs and their images within the cutoff.

    Parameters
    ----------
    coord : torch.Tensor
        Coordinates with shape (nf, nloc, 3) or (nf, nloc * 3).
    atype : torch.Tensor
        Atom types with shape ``(nf, nloc)``.
    box : torch.Tensor or None
        Simulation cells with shape ``(nf, 3, 3)``.
    rcut : float
        Cutoff radius.
    layout : GraphLayout or None
        Edge-axis length policy.
    with_csr : bool
        Whether to construct destination/source CSR views.
    canonicalize : bool
        Whether to reorder every edge field into destination-major form. Implies
        ``with_csr=True``.
    pair_excl
        Optional :class:`~deepmd.dpmodel.neighbor.local.exclusions.PairExclusions`
        applied after the search. By default all geometrically valid edges
        are retained.
    compact
        With a nonempty exclusion list, remove masked edges from storage
        if True. If False, retain the slots and mark excluded pairs inactive.
    search
        Optional persistent workspace shared across evaluations.

    Returns
    -------
    graph
        The full neighborhood of the local atoms.
    """
    require_vesin_available(coord.device)
    if search is None:
        search = VesinNeighborSearch(
            sorted=(with_csr or canonicalize) and coord.device.type == "cpu"
        )

    def search_frame(
        frame: int, positions: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return search.compute(positions, cell, rcut, frame=frame)

    return build_neighbor_graph_from_frames(
        _wrapped_coordinates(coord, box),
        atype,
        box,
        layout,
        search_frame,
        destination_sorted=search.sorted,
        pair_excl=pair_excl,
        compact=compact,
        with_csr=with_csr,
        canonicalize=canonicalize,
    )


def vesin_pairs(
    coord: torch.Tensor,
    box: torch.Tensor | None,
    rcut: float,
    search: VesinNeighborSearch,
    node_mask: torch.Tensor | None,
    *,
    return_vectors: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lift the physical endpoints into the flattened rectangular atom axis."""

    def compute(
        frame: int, points: torch.Tensor, cell: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return search.compute(
            points, cell, rcut, frame=frame, return_vectors=return_vectors
        )

    return frame_pairs(coord, box, node_mask, compute, return_vectors=return_vectors)


class VesinNeighborList(NeighborList):
    """Search on the input tensor's device or on the CPU for NumPy inputs.

    Return extended coordinates, atom types, neighbor indices and the local
    atom mapping in the input array namespace.
    """

    def __init__(self, *, search: VesinNeighborSearch | None = None) -> None:
        self._search = search or VesinNeighborSearch()

    def _build(
        self,
        coord: Any,
        atype: Any,
        box: Any,
        rcut: float,
        sel: list[int],
    ) -> tuple[Any, Any, Any, Any]:
        """Return distance-ranked image rows before pair exclusions."""
        is_numpy = not isinstance(coord, torch.Tensor)
        # Bind the input device during conversion. Otherwise a CUDA default
        # device triggers CUDA initialization even for NumPy inputs.
        device = torch.device("cpu") if is_numpy else coord.device
        with torch.device(device):
            coord_t = torch.as_tensor(coord)
            atype_t = torch.as_tensor(atype).to(torch.int64)
            box_t = None if box is None else torch.as_tensor(box, dtype=coord_t.dtype)

        limit = sum(sel)
        candidates = self._candidates(coord_t, atype_t, box_t, rcut, limit)
        result = candidates.extended(atype_t, rcut, limit)
        return tuple(t.detach().numpy() for t in result) if is_numpy else result

    def ranked_edges(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        limit: int,
    ) -> ImageEdges:
        """Select real Vesin images in canonical distance-shift-owner order."""
        return self._candidates(coords, atype, box, rcut, limit).ranked_edges(
            rcut, limit
        )

    def _candidates(
        self,
        coords: torch.Tensor,
        atype: torch.Tensor,
        box: torch.Tensor | None,
        rcut: float,
        limit: int,
    ) -> ImageCandidates:
        """Search wrapped atom positions and preserve the physical source indices."""
        nf, nloc = atype.shape
        coords = coords.reshape(nf, nloc, 3)
        if box is not None:
            box = box.to(coords).reshape(nf, 3, 3)
            if nf and nloc:
                coords = normalize_coord(coords, box)
        if not limit or not atype.numel():
            empty = atype.new_empty(0, dtype=torch.int64)
            return ImageCandidates(coords, box, empty, empty, None, empty, True, 0)

        radius = image_search_radius(rcut, coords.dtype, box)
        dst, src, shifts = vesin_pairs(
            coords, box, radius, self._search, atype >= 0, return_vectors=False
        )
        return ImageCandidates(
            coords,
            box,
            dst,
            src,
            shifts if box is not None else None,
            torch.bincount(dst, minlength=nf * nloc),
            destination_sorted=self._search.sorted,
        )
