# SPDX-License-Identifier: LGPL-3.0-or-later
"""Packed full neighbor matrices as a source of graph inputs."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.execution.neighbor.canonical_graph import (
    SOURCE_CSR_PLACEHOLDER_SIZE,
    CanonicalGraph,
    canonical_index_bytes,
    canonical_index_dtype,
)

if TYPE_CHECKING:
    import numpy as np

    from deepmd.execution.runtime.communication import (
        Domain,
    )
    from deepmd.infer.graph.replay import (
        GraphSession,
    )


@dataclass(frozen=True, kw_only=True)
class GraphBatch:
    """A packed batch with global neighbor indices and row lattice vectors."""

    positions: torch.Tensor
    types: torch.Tensor
    batch_idx: torch.Tensor
    ptr: torch.Tensor
    matrix: torch.Tensor
    counts: torch.Tensor
    shifts: torch.Tensor | None
    cell: torch.Tensor | None
    pbc: torch.Tensor | None
    charge_spin: np.ndarray | None
    fparam: torch.Tensor | None
    aparam: torch.Tensor | None
    moments: torch.Tensor | None = None
    # Packed single systems and regrouped frames rebuild their matrices per call.
    transient_neighbors: bool = False
    active_outputs: tuple[str, ...]
    domain: Domain | None = None
    # Slices of a partially filled batch are transient. Validation follows
    # the persistent cell and periodicity buffers that own those rows.
    lattice_storage: tuple[torch.Tensor, torch.Tensor | None] | None = None

    def empty_domain(self) -> GraphBatch:
        """Keep one masked endpoint so a vacant rank joins every feature exchange."""
        types = self.types.new_full((1,), -1)
        return replace(
            self,
            positions=self.positions.new_zeros((1, 3)),
            types=types,
            batch_idx=self.batch_idx.new_zeros(1),
            ptr=torch.arange(2, dtype=self.ptr.dtype, device=self.ptr.device),
            matrix=self.matrix.new_empty((1, 0)),
            counts=self.counts.new_zeros(1),
            shifts=None,
            aparam=self.aparam.new_zeros((1, self.aparam.shape[1]))
            if self.aparam is not None
            else None,
            moments=self.moments.new_zeros((1, 3))
            if self.moments is not None
            else None,
            transient_neighbors=True,
        )

    @property
    def frames(self) -> int:
        return self.ptr.numel() - 1


class MatrixGraph:
    """Stage mutable matrix fields at fixed addresses for a graph submission."""

    def __init__(
        self,
        batch: GraphBatch,
        cutoff: float,
        keep: torch.Tensor | None,
        session: GraphSession | None = None,
    ) -> None:
        def stage(
            name: str, value: torch.Tensor, dtype: torch.dtype, *, borrow: bool = False
        ) -> torch.Tensor:
            if session is None:
                return value.to(dtype).contiguous()
            return session.upload(name, value, dtype=dtype, borrow=borrow)

        domain = batch.domain
        n_local = None if domain is None else domain.n_local
        if session is None:
            self.types = batch.types
            self.n_node = batch.ptr.diff().long()
            self.n_local = (
                self.n_node
                if n_local is None
                else self.n_node.new_full(self.n_node.shape, n_local)
            )
        else:
            self.types, self.n_node, self.n_local = session.stage_device_batch(
                batch.types, batch.ptr, n_local
            )
        counts = stage("counts", batch.counts, batch.counts.dtype)
        if n_local is not None:
            # Halo sites are valid sources. Only owned sites are centers.
            if session is None:
                counts = counts.clone()
            counts[n_local:].zero_()
        self.positions = stage("positions", batch.positions, torch.float64)
        cell = (
            stage("cell", batch.cell, torch.float64) if batch.cell is not None else None
        )
        # Borrow persistent neighbor buffers: both scale with the number
        # of slots rather than the number of atoms.
        borrow = not batch.transient_neighbors
        matrix = stage("matrix", batch.matrix, torch.int32, borrow=borrow)
        shifts = (
            stage("shifts", batch.shifts, torch.int32, borrow=borrow)
            if cell is not None and batch.shifts is not None
            else None
        )
        pbc = (
            stage("pbc", batch.pbc, torch.bool)
            if cell is not None and batch.pbc is not None
            else None
        )
        self.args = (
            self.positions,
            stage("batch_idx", batch.batch_idx, torch.int32),
            matrix,
            counts,
            shifts,
            cell,
            pbc,
            self.types,
            stage("keep", keep, torch.bool, borrow=True) if keep is not None else None,
            cutoff,
        )
        self.capacity = max(2, matrix.numel())
        self.generation = tuple(
            (t.data_ptr(), t.shape) if t is not None else None
            for t in (self.n_node, *self.args[:-1])
        )
        if domain is not None:
            self.generation += (self.n_local.data_ptr(),)

    def initial_edge_count(self) -> int:
        return self.capacity

    def compact(
        self,
        with_source_csr: bool,
        *,
        canonical: bool,
        dtype: torch.dtype,
        capacity: int,
        count_out: torch.Tensor | None = None,
    ) -> CanonicalGraph | NeighborGraph:
        """Pack both CSR orders and the guard suffix in the graph ABI."""
        n = len(self.types)
        device = self.types.device
        row = self.types.new_empty(n + 1)
        total = self.types.new_empty(())
        vectors = torch.empty((capacity, 3), device=device, dtype=dtype)
        src_row = torch.empty_like(row) if with_source_csr else None
        order = self.types.new_empty(capacity) if with_source_csr else None
        if canonical:
            source = torch.empty(
                capacity, dtype=canonical_index_dtype(n), device=device
            )
            mask = dst = None
        else:
            endpoints = self.types.new_empty((2, capacity))
            source, dst = endpoints.unbind()
            mask = torch.empty(capacity, dtype=torch.bool, device=device)
        torch.ops.deepmd.nv_matrix_to_canonical_into(
            *self.args,
            row,
            canonical_index_bytes(source) if canonical else source,
            vectors,
            total,
            dst,
            mask,
            src_row,
            order,
        )
        if capacity < self.capacity:
            assert count_out is not None
            count_out.copy_(total, non_blocking=True)
        if canonical:
            if not with_source_csr:
                src_row = order = self.types.new_zeros(SOURCE_CSR_PLACEHOLDER_SIZE)
            return CanonicalGraph(
                self.n_node, self.n_local, source, vectors, row, src_row, order
            )
        ordinal = torch.arange(capacity, dtype=torch.int64, device=device)
        return NeighborGraph(
            n_node=self.n_node,
            n_local=self.n_local,
            edge_index=endpoints,
            edge_vec=vectors,
            edge_mask=mask,
            destination_order=ordinal,
            destination_row_ptr=row,
            source_order=order if with_source_csr else ordinal,
            source_row_ptr=src_row if with_source_csr else torch.zeros_like(row),
            destination_sorted=True,
        )
