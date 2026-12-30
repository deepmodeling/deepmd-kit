# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor contract between nvalchemi and graph inference."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    import numpy as np
    import torch


@dataclass(frozen=True)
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
    active_outputs: frozenset[str] = field(kw_only=True)

    @property
    def frames(self) -> int:
        return self.ptr.numel() - 1


@dataclass(frozen=True)
class Predictions:
    """Physical predictions in eV and angstrom before stress conversion."""

    energy: torch.Tensor | None
    forces: torch.Tensor | None
    virial: torch.Tensor | None = None
    magnetic_forces: torch.Tensor | None = None
    magnetic_mask: torch.Tensor | None = None
