# SPDX-License-Identifier: LGPL-3.0-or-later
"""Translate occupied MATRIX rows and periodic images into candidate rows."""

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

from deepmd.atomistic.cell import (
    cell_volume,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


OUTPUT_FIELDS = {
    "energy": "energy",
    "magnetic_forces": "force_mag",
    "magnetic_mask": "force_mag",
    "forces": "force",
    "stress": "virial",
}


def check_view(
    name: str,
    value: torch.Tensor,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    """Check borrowed rows before conversion or communication."""
    if value.shape != shape or value.dtype not in dtypes or value.device != device:
        raise ValueError(
            f"Expected {name} with shape {shape} and dtype in {dtypes} on {device}, "
            f"got {tuple(value.shape)} with dtype {value.dtype} on {value.device}."
        )


def _complete_cell(cell: torch.Tensor, pbc: torch.Tensor) -> torch.Tensor:
    """Complete open directions for imaging, without changing periodic translations.

    The candidate evaluator wraps all three coordinates in an invertible
    basis. With open-axis shifts zeroed, the orthogonal complement cancels
    from every separation. Stress always uses the original physical volume.
    """
    order = pbc.long().argsort(dim=1, descending=True, stable=True)
    indices = order[..., None].expand_as(cell)
    basis = cell.gather(1, indices)
    q, _ = torch.linalg.qr(basis.transpose(1, 2))
    complement = torch.empty_like(cell).scatter_(1, indices, q.transpose(1, 2))
    completed = torch.where(pbc[..., None], cell, complement)
    singular = cell_volume(cell) == 0
    return torch.where(singular[:, None, None], completed, cell)


@dataclass(frozen=True, kw_only=True)
class BatchViews:
    """Live node and system rows, with absolute source indices in the matrix.

    Independent systems are packed in frame order. An execution group
    uses one boundary condition and optionally pads its atom axis. The
    slot indices preserve the original node order on output.
    """

    positions: torch.Tensor
    types: torch.Tensor
    batch_idx: torch.Tensor
    ptr: torch.Tensor
    matrix: torch.Tensor
    counts: torch.Tensor
    shifts: torch.Tensor | None
    cell: torch.Tensor | None
    pbc: torch.Tensor | None
    charge_spin: torch.Tensor | None
    fparam: torch.Tensor | None
    aparam: torch.Tensor | None
    moments: torch.Tensor | None
    active_outputs: tuple[str, ...]
    slots: torch.Tensor | None = None
    width: int = 0
    edge_count: int | None = None

    @property
    def frames(self) -> int:
        return self.ptr.numel() - 1

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(OUTPUT_FIELDS[key] for key in self.active_outputs))

    @property
    def conditions(self) -> dict[str, torch.Tensor]:
        fields = {
            "fparam": self.fparam,
            "aparam": self.aparam,
            "charge_spin": self.charge_spin,
            "spin": self.moments,
        }
        return {key: value for key, value in fields.items() if value is not None}

    def row_checks(self, owned: int | None = None) -> tuple[torch.Tensor, ...]:
        """Check frame ranges, row lengths, source indices and element mapping."""
        n = len(self.positions)
        device = self.ptr.device
        ptr = self.ptr.long()
        idx = self.batch_idx.long().clamp(0, self.frames - 1)
        nodes = torch.arange(n, dtype=torch.int64, device=device)
        valid = (
            (ptr[0] == 0)
            & (ptr[-1] == n)
            & (ptr.diff() >= 0).all()
            & (
                (self.batch_idx == idx) & (nodes >= ptr[idx]) & (nodes < ptr[idx + 1])
            ).all()
        )
        idx = idx[:owned]
        matrix = self.matrix[:owned]
        counts = self.counts[:owned]
        width = matrix.shape[1]
        columns = torch.arange(width, dtype=torch.int64, device=device)
        used = columns < counts[:, None]
        inside = (matrix >= ptr[idx, None]) & (matrix < ptr[idx + 1, None])
        counts_ok = ((counts >= 0) & (counts <= width)).all()
        return valid, counts_ok, (~used | inside).all(), (self.types >= 0).all()

    def _layout(self, partial_pbc: bool) -> tuple[list[int], list[int], list[int]]:
        """Collect boundary decisions and validation status in one device read."""
        ptr = self.ptr.long()
        if self.pbc is None:
            axes = ptr.new_full((self.frames,), 0 if self.cell is None else 3)
        else:
            axes = self.pbc.sum(1)
        checks = list(self.row_checks())
        if self.cell is not None:
            volumes = cell_volume(self.cell.double()).reshape(-1)
            required = axes > 0 if "stress" in self.active_outputs else axes == 3
            checks.append((~required | (torch.isfinite(volumes) & (volumes > 0))).all())
        # Carry group edge counts across the same read boundary as the
        # frame sizes. A static compaction then needs no device count read.
        ends = torch.cat((ptr.new_zeros(1), self.counts.cumsum(0)))
        edges = ends[ptr.clamp(0, len(self.positions))]
        status = torch.cat((ptr, edges, axes, torch.stack(checks))).tolist()
        start = self.frames + 1
        messages = (
            "batch_idx must agree with the occupied batch_ptr rows",
            "num_neighbors must lie within the MATRIX capacity",
            "Each occupied neighbor_matrix entry must refer to the same frame",
            "An atomic number is outside atomic_number_to_type or the model type map",
            "Periodic frames require a finite, nonzero cell volume",
        )
        for index, ok in enumerate(status[2 * start + self.frames :]):
            if not ok:
                raise ValueError(messages[index])
        boundaries = status[2 * start : 2 * start + self.frames]
        if any(boundaries):
            if self.cell is None:
                raise ValueError("Periodic frames require a cell")
            if self.shifts is None and self.matrix.numel():
                raise ValueError(
                    "Periodic rows require matching neighbor_matrix_shifts"
                )
            if not partial_pbc and any(size in (1, 2) for size in boundaries):
                raise ValueError(
                    "Long-range interactions require fully periodic or open frames"
                )
        return status[:start], status[start : 2 * start], boundaries

    def groups(self, *, partial_pbc: bool) -> Iterator[tuple[BatchViews, bool]]:
        """Group adjacent compatible frames without reordering atoms or systems."""
        ptr, edges, boundaries = self._layout(partial_pbc)
        first = 0
        while first < self.frames:
            periodic = bool(boundaries[first])
            end = first + 1
            width = ptr[end] - ptr[first]
            while end < self.frames and bool(boundaries[end]) == periodic:
                width = max(width, ptr[end + 1] - ptr[end])
                end += 1
            rows = (
                self
                if end - first == self.frames
                else self._slice(slice(first, end), slice(ptr[first], ptr[end]))
            )
            if any(size in (1, 2) for size in boundaries[first:end]):
                rows = replace(rows, cell=_complete_cell(rows.cell, rows.pbc))
            if width * rows.frames != len(rows.positions):
                idx = rows.batch_idx.long()
                slots = (
                    torch.arange(len(idx), dtype=torch.int64, device=idx.device)
                    + width * idx
                    - rows.ptr[idx]
                )
                rows = replace(rows, slots=slots, width=width)
            yield replace(rows, edge_count=edges[end] - edges[first]), periodic
            first = end

    def _slice(self, frames: slice, nodes: slice) -> BatchViews:
        return replace(
            self,
            positions=self.positions[nodes],
            types=self.types[nodes],
            batch_idx=self.batch_idx[nodes] - frames.start,
            ptr=self.ptr[frames.start : frames.stop + 1] - nodes.start,
            counts=self.counts[nodes],
            matrix=self.matrix[nodes] - nodes.start,
            shifts=None if self.shifts is None else self.shifts[nodes],
            cell=None if self.cell is None else self.cell[frames],
            pbc=None if self.pbc is None else self.pbc[frames],
            fparam=None if self.fparam is None else self.fparam[frames],
            charge_spin=None if self.charge_spin is None else self.charge_spin[frames],
            aparam=None if self.aparam is None else self.aparam[nodes],
            moments=None if self.moments is None else self.moments[nodes],
        )

    def _pad(self, values: torch.Tensor, fill: int = 0) -> torch.Tensor:
        """Insert vacant slots only for a ragged group."""
        if self.slots is None:
            return values
        shape = (self.frames * self.width, *values.shape[1:])
        return values.new_full(shape, fill).index_copy_(0, self.slots, values)

    def live(self, values: torch.Tensor) -> torch.Tensor:
        """Flatten a padded frame and site axis back to the host's node axis."""
        rows = values.flatten(0, 1)
        return rows if self.slots is None else rows.index_select(0, self.slots)

    def inputs(
        self,
        dtypes: tuple[torch.dtype, torch.dtype | None],
        *,
        owned: int | None = None,
    ) -> tuple[AtomicFrames, dict[str, torch.Tensor]]:
        """Construct a padded frame axis and directed CSR rows for all centers.

        Halo sources remain available when only the first owned rows
        supply centers. Invalid columns contribute neither sources nor shifts.
        """
        precision, cell_dtype = dtypes
        periodic = cell_dtype is not None
        types = self._pad(self.types, -1).reshape(self.frames, -1)
        conditions = self.conditions
        for name in ("spin", "aparam"):
            if name in conditions:
                value = self._pad(conditions[name])
                conditions[name] = value.reshape(*types.shape, value.shape[-1])
        frames = AtomicFrames(
            positions=self._pad(self.positions).reshape(*types.shape, 3).to(precision),
            atom_types=types,
            cell=self.cell.to(cell_dtype) if periodic else None,
            pbc=periodic,
            conditions=conditions,
        )

        counts = self.counts[:owned]
        columns = torch.arange(
            self.matrix.shape[1], dtype=torch.int64, device=types.device
        )
        occupied = columns < counts[:, None]
        if self.edge_count is None:
            row, col = occupied.nonzero(as_tuple=True)
        else:
            row, col = torch.nonzero_static(occupied, size=self.edge_count).unbind(1)
        source = self.matrix[row, col].long()
        if self.slots is not None:
            source = self.slots[source]
        if periodic and self.shifts is not None:
            shifts = self.shifts[row, col].long()
            if self.pbc is not None:
                axes = self.pbc[self.batch_idx[row].long()]
                shifts = torch.where(axes, shifts, 0)
        else:
            shifts = source.new_zeros((len(row), 3))
        offsets = torch.cat((source.new_zeros(1), self._pad(counts).cumsum(0)))
        return frames, {"source": source, "offsets": offsets, "image_shifts": shifts}
