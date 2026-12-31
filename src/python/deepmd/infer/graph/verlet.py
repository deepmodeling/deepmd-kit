# SPDX-License-Identifier: LGPL-3.0-or-later
"""Strain-aware Verlet candidates for single-frame graph inference."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.neighbor.canonical_graph import (
    SOURCE_CSR_PLACEHOLDER_SIZE,
    CanonicalGraph,
    canonical_index_dtype,
)
from deepmd.execution.neighbor.nvalchemi.ragged import (
    has_ragged_kernels,
    search_verlet_pairs,
    within_native_frame_limit,
)
from deepmd.execution.neighbor.nvalchemi.runtime import (
    is_nv_available,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
    is_vesin_torch_available,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.cxx_op import (
    has_op,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExclusions,
    )


class VerletCache:
    """Keep image shifts and both CSR orderings until a pair can enter the cutoff.

    The host supplies unwrapped coordinates and row lattice vectors. Each
    shell fixes an image of every atom at construction. Subsequent frames
    follow these same images through motion and cell deformation.
    """

    def __init__(
        self,
        rcut: float,
        skin: float,
        device: torch.device,
        pair_excl: PairExclusions | None = None,
        *,
        method: str = "vesin",
    ) -> None:
        self.method = method
        self.pair_excl = pair_excl
        self.rcut = rcut
        self.skin = skin
        self.device = device
        self.clear()

    def clear(self) -> None:
        """Forget the candidate shell and the geometry used for its motion bound."""
        self._filtered_types: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        self._winding: np.ndarray | None = None
        self.inverse: np.ndarray | None = None
        self.reference_cell: np.ndarray | None = None
        self._misses = 0
        self.release_pairs()

    def release_pairs(self) -> None:
        """Release candidate storage while retaining the motion reference."""
        self.pairs: VerletPairs | None = None

    @staticmethod
    def supports(method: str, device: torch.device) -> bool:
        """Require an image-producing search and a geometry implementation."""
        if device.type == "cpu":
            return method == "vesin" and is_vesin_torch_available(device)
        if not is_nvidia(device) or not has_op(
            "verlet_displacements", device, allow_composite=False
        ):
            return False
        if method == "nv":
            return has_ragged_kernels() and is_nv_available(device)
        if method == "vesin":
            return is_vesin_torch_available(device)
        # The cell builder drops near-zero pairs before they can enter the
        # shell and includes the cutoff itself. Both bounds differ here.
        return method == "ase"

    def _reuse_positions(
        self, positions: np.ndarray, cell: np.ndarray | None
    ) -> np.ndarray | None:
        """Return positions relative to the shell if no omitted pair can enter."""
        ref = self.reference
        h = self.reference_cell
        if ref is None or ref.shape != positions.shape or (h is None) != (cell is None):
            return None
        allowance = self.skin
        if h is not None and cell is not None and cell is not h:
            # Every image displacement transforms by the same matrix F.
            # Its new length is at least sigma times its original length.
            transform = self.inverse @ cell
            sigma = np.linalg.svd(transform, compute_uv=False)[-1]
            allowance = sigma * (self.rcut + self.skin) - self.rcut
            if allowance <= 0:
                return None
            ref = ref @ transform
        if self._winding is not None and cell is not None:
            positions = positions - self._winding @ cell
        delta = positions - ref
        if 4 * np.einsum("ij,ij->i", delta, delta).max(initial=0) <= allowance**2:
            return positions
        return None

    def update(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None,
        cell_version: object | None,
        with_source_csr: bool,
        types: np.ndarray | None = None,
        *,
        reads_positions: bool = False,
    ) -> VerletPairs | None:
        """Stage a reusable frame, declining unrelated single-point requests."""
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if cell is not None:
            cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
            # Both matrices are 3 x 3 doubles. Reuse the independent snapshot
            # and its inverse across neighbor rebuilds at a fixed lattice.
            ref = self.reference_cell
            if ref is not None and ref.tobytes() == cell.tobytes():
                cell = ref
                cell_version = ref
        local = self._reuse_positions(positions, cell)
        self._misses = 0 if local is not None else self._misses + 1
        if self._misses >= 3:
            # Only the reference survives until adjacent frames are close again.
            self.release_pairs()
            self._remember(positions, cell)
            return None
        pairs = self.pairs
        if (
            pairs is None
            or pairs.positions.shape != positions.shape
            or (pairs.cell is None) != (cell is None)
        ):
            pairs = VerletPairs(self.device, len(positions), self.rcut, self.method)
            local = None
        # Type-dependent exclusions apply to the entire candidate shell.
        if self.pair_excl is not None:
            assert types is not None
            if not np.array_equal(types, self._filtered_types):
                self._filtered_types = types.copy()
                local = None
        rebuild = local is None
        if local is None:
            # Interrupted searches must not leave a reusable shell.
            self.release_pairs()
            local = self._remember(positions, cell)
        frame = positions if reads_positions and self._winding is not None else None
        pairs.upload(local, cell, cell_version, frame)
        if rebuild and not pairs.rebuild(
            self.skin, self.pair_excl, self._filtered_types
        ):
            return None
        if with_source_csr and pairs.source_order is None:
            pairs.order_sources()
        self.pairs = pairs
        return pairs

    def _remember(self, positions: np.ndarray, cell: np.ndarray | None) -> np.ndarray:
        if cell is not self.reference_cell:
            self.inverse = None if cell is None else np.linalg.inv(cell)
            self.reference_cell = None if cell is None else cell.copy()
        # Keep a fixed representative in the reference cell. Subtracting
        # extended endpoints before removing whole lattice translations
        # can erase a small separation at the cutoff.
        self._winding = None
        if cell is not None:
            winding = np.floor(positions @ self.inverse)
            if winding.any():
                self._winding = winding
                self.reference = positions - winding @ cell
                return self.reference
        self.reference = positions.copy()
        return self.reference


class VerletPairs:
    """Hold one device layout across successive candidate searches."""

    def __init__(
        self, device: torch.device, nodes: int, rcut: float, method: str
    ) -> None:
        self.method = method
        self._native = is_nvidia(device)
        self.device = device
        self.rcut = rcut
        self.search = VesinNeighborSearch() if method == "vesin" else None
        self._allocate_positions(nodes, 1)
        self.n_node = self.n_local = torch.tensor(
            [nodes], device=device, dtype=torch.int64
        )
        self.cell: torch.Tensor | None = None
        self._cell_version: object | None = None
        self.source_order: torch.Tensor | None = None
        self.capacity = 0

    def _allocate_positions(self, nodes: int, planes: int) -> None:
        self._host = torch.empty(
            (planes, nodes, 3),
            dtype=torch.float64,
            device="cpu",
            pin_memory=self.device.type == "cuda",
        )
        self._host_positions = self._host.numpy()
        self._coordinates = torch.empty_like(self._host, device=self.device)
        self.positions = self._coordinates[0]
        self.frame_positions = self._coordinates[-1]
        self.generation = object()

    def upload(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None,
        cell_version: object | None,
        frame: np.ndarray | None,
    ) -> None:
        """Transfer the shell and physical frame at stable addresses."""
        # A long-range atomic virial uses the original Cartesian centers.
        # Allocate a separate plane only when a shell translates some atoms.
        # Retain both addresses for replay even after the atoms return.
        if frame is not None and len(self._host_positions) == 1:
            self._allocate_positions(len(positions), 2)
        self._host_positions[0] = positions
        if len(self._host_positions) == 2:
            self._host_positions[1] = positions if frame is None else frame
        self._coordinates.copy_(self._host, non_blocking=True)
        if cell is None:
            return
        if self.cell is None or (
            (cell_version is None or cell_version is not self._cell_version)
            and not np.array_equal(cell, self._last_cell)
        ):
            if self.cell is None:
                self.cell = torch.empty((3, 3), device=self.device, dtype=torch.float64)
                self._box = torch.empty(
                    (3, 3),
                    dtype=torch.float64,
                    device="cpu",
                    pin_memory=self.device.type == "cuda",
                )
                self._last_cell = self._box.numpy()
            np.copyto(self._last_cell, cell)
            self.cell.copy_(self._box, non_blocking=True)
        self._cell_version = cell_version

    def _search(
        self, radius: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Keep the image shifts returned by the candidate search.

        ASE always searches its own images. On NVIDIA GPUs, small systems try
        the native image search before Vesin. Only the nv method may use the
        Toolkit-Ops matrix.
        """
        box = self.cell
        if self.method == "ase":
            from deepmd.dpmodel.neighbor.graph.ase_builder import (
                ase_search_ijs,
            )

            arrays = ase_search_ijs(
                self._host_positions[0],
                self._last_cell if box is not None else None,
                radius,
            )
            dst, src, shifts = (
                torch.as_tensor(a, dtype=torch.int64, device=self.device)
                for a in arrays
            )
            return dst, src, shifts, None

        use_nv = self.method == "nv"
        if self._native and (
            use_nv
            or within_native_frame_limit(len(self.positions), periodic=box is not None)
        ):
            result = search_verlet_pairs(
                self.positions, self.n_node, box, radius, allow_matrix=use_nv
            )
            if use_nv or result is not None:
                return result
        assert self.search is not None
        dst, src, shifts = self.search.compute(self.positions, box, radius, copy=False)
        return dst, src, shifts, None

    def rebuild(
        self, skin: float, pair_excl: PairExclusions | None, types: np.ndarray | None
    ) -> bool:
        """Refresh destination-sorted candidates without retaining borrowed rows."""
        result = self._search(self.rcut + skin)
        if result is None:
            return False
        dst, src, shifts, rows = result
        if pair_excl is not None:
            atype = torch.as_tensor(types, dtype=torch.int64, device=self.device)
            keep = pair_excl.edge_keep_mask(torch.stack((src, dst)), atype)
            select = torch.nonzero(keep, as_tuple=True)[0]
            dst, src, shifts = (a.index_select(0, select) for a in (dst, src, shifts))
            rows = None
        self.edges = len(src)
        required = max(2, self.edges)
        if not required <= self.capacity <= 2 * required:
            # The producer updates contents in place across nearby rebuilds.
            # Only an address or extent change invalidates a captured layout.
            self.capacity = max(2, self.edges + self.edges // 32)
            self.center = dst.new_zeros(self.capacity)
            self.source = src.new_zeros(self.capacity)
            self.shifts = shifts.new_zeros((self.capacity, 3))
            self.boundaries = torch.arange(
                len(self.positions) + 1, device=self.device, dtype=torch.int64
            )
            self.destination_ptr = torch.empty_like(self.boundaries)
            self.source_order = None
            self.dummy = self.destination_ptr.new_zeros(SOURCE_CSR_PLACEHOLDER_SIZE)
            self.reverse_slots = torch.arange(
                self.capacity - 1, -1, -1, device=self.device, dtype=torch.int64
            )
            self.generation = object()
        n = self.edges
        if rows is None:
            order = torch.argsort(dst, stable=True)
            torch.index_select(dst, 0, order, out=self.center[:n])
            torch.index_select(src, 0, order, out=self.source[:n])
            torch.index_select(shifts, 0, order, out=self.shifts[:n])
            torch.searchsorted(
                self.center[:n], self.boundaries, out=self.destination_ptr
            )
        else:
            self.center[:n].copy_(dst)
            self.source[:n].copy_(src)
            self.shifts[:n].copy_(shifts)
            self.destination_ptr.copy_(rows)
        if self.source_order is not None:
            self.order_sources()
        return True

    def order_sources(self) -> None:
        """Map source-sorted slots to the destination-major candidate array."""
        if self.source_order is None:
            self.source_order = torch.empty_like(self.source)
            self.source_ptr = torch.empty_like(self.boundaries)
            self.generation = object()
        n = self.edges
        perm = self.source_order
        perm[:n].copy_(torch.argsort(self.source[:n], stable=True))
        # Unused lanes must still form a bijection in the source ordering.
        torch.arange(
            n, self.capacity, device=self.device, dtype=perm.dtype, out=perm[n:]
        )
        torch.searchsorted(
            self.source.index_select(0, perm[:n]), self.boundaries, out=self.source_ptr
        )

    def _compact_rows(
        self, live: torch.Tensor, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A live edge owns its exclusive live rank. A discarded edge owns
        # its reverse dead rank. The two disjoint ranges cover every slot.
        prefix = torch.nn.functional.pad(live.cumsum(0), (1, 0))
        slots = torch.where(live, prefix[:-1], self.reverse_slots + prefix[:-1])
        return slots, prefix.index_select(0, rows)

    def _geometry(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self._native:
            return torch.ops.deepmd.verlet_displacements(
                self.positions,
                self.cell,
                self.center,
                self.source,
                self.shifts,
                self.destination_ptr,
                self.rcut,
                dtype,
            )
        vectors = self.positions.index_select(0, self.source)
        vectors -= self.positions.index_select(0, self.center)
        if self.cell is not None:
            vectors += self.shifts.double() @ self.cell
        # Vesin excludes a pair exactly at the cutoff.
        live = vectors.square().sum(1) < self.rcut**2
        live &= self.reverse_slots >= self.capacity - self.destination_ptr[-1]
        return vectors.to(dtype), live

    def initial_edge_count(self) -> int:
        """Size the model prefix once when the candidate storage changes."""
        return int(self._geometry(torch.float32)[1].sum())

    def compact(
        self,
        with_source_csr: bool,
        *,
        canonical: bool = True,
        dtype: torch.dtype = torch.float32,
        capacity: int | None = None,
        count_out: torch.Tensor | None = None,
    ) -> CanonicalGraph | NeighborGraph:
        """Build either graph ABI from the same live ranks, without a host count read.

        A shortened edge axis requires an overflow counter. Empty rows make
        the speculative evaluation safe until the caller retries at a larger extent.
        """
        vectors, live = self._geometry(dtype)
        slots, dst = self._compact_rows(live, self.destination_ptr)
        size = self.capacity if capacity is None else capacity
        src, order = self.dummy, self.dummy
        if with_source_csr:
            perm = self.source_order
            assert perm is not None
            places, src = self._compact_rows(
                live.index_select(0, perm), self.source_ptr
            )
            order = torch.empty_like(perm)
            order.index_copy_(0, places, slots.index_select(0, perm))
        if size < self.capacity:
            assert count_out is not None
            count_out.copy_(dst[-1], non_blocking=True)
            overflow = dst[-1] > size
            dst.masked_fill_(overflow, 0)
            if with_source_csr:
                src.masked_fill_(overflow, 0)

        edges = torch.empty_like(vectors)
        edges.index_copy_(0, slots, vectors)
        if canonical:
            index = canonical_index_dtype(len(self.positions))
            words = torch.int32 if index == torch.uint32 else index
            source = torch.empty(self.capacity, dtype=words, device=self.device)
            source.index_copy_(0, slots, self.source.to(words))
            if size < self.capacity and with_source_csr:
                # The compact ABI only reads the physical prefix of the permutation.
                order = order[:size].clamp_max(size - 1)
            return CanonicalGraph(
                self.n_node,
                self.n_local,
                source[:size].view(index),
                edges[:size],
                dst,
                src,
                order,
            )

        # The graph ABI carries explicit endpoints and a complete permutation,
        # including every guard in the inactive suffix.
        ordinal = torch.arange(size, dtype=torch.int64, device=self.device)
        active = ordinal < dst[-1:]
        endpoints = torch.empty(
            (2, self.capacity), dtype=torch.int64, device=self.device
        )
        endpoints[0].index_copy_(0, slots, self.source)
        endpoints[1].index_copy_(0, slots, self.center)
        if with_source_csr:
            order = torch.where(active, order[:size], ordinal)
        else:
            order, src = ordinal, torch.zeros_like(dst)
        return NeighborGraph(
            n_node=self.n_node,
            n_local=self.n_local,
            # A single sentinel would serialize scatter-adds of all masked
            # contributions on the same node. Self edges distribute this work.
            edge_index=torch.where(
                active, endpoints[:, :size], ordinal % len(self.positions)
            ),
            edge_vec=torch.where(active[:, None], edges[:size], 0.0),
            edge_mask=active,
            destination_order=ordinal,
            destination_row_ptr=dst,
            source_order=order,
            source_row_ptr=src,
            destination_sorted=True,
        )
