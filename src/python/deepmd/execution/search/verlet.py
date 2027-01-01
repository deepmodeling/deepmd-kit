# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verlet candidate coverage for successive whole-frame predictions."""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.execution.runtime.torch_version import (
    torch,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )

type Rows = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class _Shell:
    positions: np.ndarray
    types: np.ndarray
    cell: np.ndarray | None
    rows: Rows
    margin: float
    stream: torch.cuda.Stream | None

    def covers(
        self,
        positions: np.ndarray,
        types: np.ndarray,
        cell: np.ndarray | None,
        expansion: float,
        stream: torch.cuda.Stream | None,
    ) -> bool:
        """Check displacement from construction, including both endpoints."""
        if (
            stream != self.stream
            or positions.shape != self.positions.shape
            or positions.dtype != self.positions.dtype
        ):
            return False
        if not np.array_equal(types, self.types):
            return False
        if (self.cell is None) != (cell is None):
            return False
        if cell is not None and not np.array_equal(self.cell, cell):
            return False
        # The shell contains pairs of physical centers. Each current virtual
        # partner can be closer to a neighbor by its displacement magnitude.
        allowance = self.margin - expansion
        if allowance <= 0:
            return False
        # Fixed lattice shifts cancel from the relative displacement.
        # A coordinate wrap may conservatively trigger another search.
        delta = np.subtract(positions, self.positions, dtype=np.float64)
        distance2 = np.einsum("...i,...i->...", delta, delta)
        return bool(4 * distance2.max(initial=0) < allowance * allowance)


@dataclass(slots=True)
class Verlet:
    """Retain a single candidate shell. Interactions use the current geometry."""

    cutoff: float
    skin: float
    _shell: _Shell | None = None

    @torch.no_grad()
    def candidates(
        self,
        frames: AtomicFrames,
        host: AtomicFrames | None,
        site_offsets: Callable[[AtomicFrames], torch.Tensor] | None,
    ) -> Rows:
        """Reuse only with matching rows, cell, stream and sufficient coverage.

        The host coordinates are rounded to the precision used by the search.
        Device-only GPU calls rebuild without copying the geometry to the host.
        Displaced sites require one scalar maximum to set the search radius.
        """
        from deepmd.execution.geometry.candidates import (
            build_candidates,
        )

        expansion = 0.0
        if site_offsets is not None:
            offsets = site_offsets(frames)
            if offsets.numel():
                expansion = 2 * float(
                    torch.linalg.vector_norm(offsets.double(), dim=-1).amax()
                )
                if not math.isfinite(expansion):
                    raise ValueError(
                        "Neighbor search requires finite virtual displacements"
                    )
        device = frames.positions.device
        if host is None and device.type != "cpu":
            return build_candidates(frames, self.cutoff + expansion)
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if host is None:
            positions = frames.positions.detach().numpy()
            types = frames.atom_types.numpy()
            cell = frames.cell.detach().numpy() if frames.pbc else None
        else:
            dtype = (
                np.float64 if frames.positions.dtype == torch.float64 else np.float32
            )
            positions = np.asarray(host.positions, dtype=dtype)
            types = host.atom_types
            cell = host.cell if frames.pbc else None
        if cell is not None:
            cell = np.asarray(cell, dtype=positions.dtype)
        positions = positions.reshape(frames.nframes, -1, 3)
        shell = self._shell
        if shell is not None and shell.covers(
            positions, types, cell, expansion, stream
        ):
            return shell.rows
        # Drop an incompatible shell before allocating a replacement. A smaller
        # retry must be able to reclaim the failed batch's candidate storage.
        self._shell = None
        del shell
        margin = self.skin + expansion
        rows = build_candidates(frames, self.cutoff + margin)
        self._shell = _Shell(
            positions.copy(),
            types.copy(),
            None if cell is None else cell.copy(),
            rows,
            margin,
            stream,
        )
        return rows
