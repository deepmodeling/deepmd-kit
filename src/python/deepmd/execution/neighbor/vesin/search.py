# SPDX-License-Identifier: LGPL-3.0-or-later
"""Persistent geometric neighbor searches shared by inference input schemas."""

from __future__ import (
    annotations,
)

import math
from functools import (
    lru_cache,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.execution.runtime.device import (
    is_nvidia,
    resolve_device,
)

if TYPE_CHECKING:
    from vesin_torch import (
        NeighborList,
    )


@lru_cache
def _vesin_ready(device: torch.device) -> bool:
    """Check the installed Torch binding and the live target once per device."""
    try:
        resolve_device(device)
        from vesin_torch import NeighborList  # noqa: F401
    except (ImportError, OSError, RuntimeError, ValueError):
        return False
    return True


def is_vesin_torch_available(device: torch.device | str = "cpu") -> bool:
    """Return whether the Vesin binding can run on the requested device."""
    # An unindexed CUDA request follows the current device, which may change
    # between evaluations. Cache readiness only for concrete targets.
    if isinstance(device, torch.device) and (
        device.type == "cpu" or device.index is not None
    ):
        target = device
    else:
        try:
            target = resolve_device(device)
        except (RuntimeError, ValueError):
            return False
    return (target.type == "cpu" or is_nvidia(target)) and _vesin_ready(target)


def require_vesin_available(device: torch.device) -> None:
    """Check a forced search before allocating candidate storage."""
    if is_vesin_torch_available(device):
        return
    if device.type != "cpu" and not is_nvidia(device):
        raise ValueError(
            f"Vesin requires CPU or NVIDIA CUDA tensors, got {device} "
            "without NVIDIA CUDA support in PyTorch."
        )
    resolve_device(device)
    raise ImportError(
        f"Vesin neighbor search on {device} requires vesin[torch]>=0.6 "
        "compatible with the installed PyTorch."
    )


class VesinNeighborSearch:
    """Reuse Vesin search storage and optional Verlet candidates.

    Each frame owns a calculator. Vesin refreshes displacements and filters
    candidates at the requested cutoff on every call, and rebuilds candidates
    when motion exceeds half the skin or the cell or point count changes.
    A periodic CUDA search uses the host cell supplied at upload. A caller
    with device geometry alone receives a fresh exact-cutoff search. The
    default copy keeps indices valid for earlier autograd graphs.

    Parameters
    ----------
    skin : float, default: 0.0
        Extra candidate-search radius in angstrom. Zero disables Verlet caching.
    sorted : bool, default: False
        Whether pairs are returned in ascending center-index order.
    """

    def __init__(self, skin: float = 0.0, *, sorted: bool = False) -> None:
        if not math.isfinite(skin) or skin < 0:
            raise ValueError(
                f"neighbor_skin must be finite and non-negative, got {skin}"
            )
        self.skin = float(skin)
        self.sorted = sorted
        self.clear()

    def clear(self) -> None:
        """Release search storage and the associated host and device lattice."""
        self._key: tuple[float, torch.device, float] | None = None
        self._frames: dict[int, tuple[NeighborList, torch.Tensor | None]] = {}
        self._host: torch.Tensor | None = None
        self._device: torch.Tensor | None = None

    def upload_cells(
        self,
        cells: np.ndarray | None,
        device: torch.device,
        dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor | None:
        """Retain a host mirror for invalidation without a CUDA scalar read."""
        if cells is None:
            return None
        host = torch.as_tensor(np.ascontiguousarray(cells), device="cpu", dtype=dtype)
        if not self.skin or device.type == "cpu":
            return host.to(device)
        if (
            self._device is None
            or self._device.device != device
            or self._device.dtype != dtype
            or not torch.equal(host, self._host)
        ):
            self._host = host.clone()
            self._device = self._host.to(device)
        return self._device

    def compute(
        self,
        positions: torch.Tensor,
        cell: torch.Tensor | None,
        rcut: float,
        *,
        frame: int = 0,
        return_vectors: bool = False,
        copy: bool = True,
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
        copy : bool, optional
            False borrows the pair arrays until the next search.

        Returns
        -------
        ii : torch.Tensor
            Local center indices with shape (E,), int64.
        jj : torch.Tensor
            Local neighbor indices with shape (E,), int64.
        geometry : torch.Tensor
            Integer lattice shifts with shape (E, 3), int64, or displacement
            vectors with the dtype of ``positions`` when ``return_vectors``
            is True. Outputs reside on the device of ``positions``. Only copies
            retain their values across subsequent searches.
        """
        device = positions.device
        if cell is not None and cell.device != device:
            raise ValueError(
                f"Vesin requires a cell on the coordinate device {device}, got {cell.device}."
            )
        # Storage identity associates a device view with the uploaded host
        # cell. Independently supplied CUDA cells have no such guarantee.
        skin = self.skin
        current = cell
        if skin and cell is not None and device.type == "cuda":
            current = None
            if self._device is not None and frame < self._device.numel() // 9:
                if cell.is_set_to(self._device.view(-1, 3, 3)[frame]):
                    current = self._host.view(-1, 3, 3)[frame]
            if current is None:
                skin = 0.0
        key = (float(rcut), device, skin)
        if self._key != key:
            if device.type != "cpu" and not is_nvidia(device):
                raise ValueError(
                    f"Vesin requires CPU or NVIDIA CUDA tensors, got {device}."
                )
            self._frames.clear()
            self._key = key
        from vesin_torch import (
            NeighborList,
        )

        calculator, previous_cell = self._frames.get(frame, (None, None))
        if calculator is None or (
            skin > 0
            and (
                (current is None) != (previous_cell is None)
                or (current is not None and not torch.equal(current, previous_cell))
            )
        ):
            calculator = NeighborList(
                cutoff=float(rcut),
                full_list=True,
                sorted=self.sorted,
                skin=skin,
            )
            # An independent snapshot detects in-place updates to the input.
            previous_cell = (
                current.detach().clone() if skin and current is not None else None
            )
            self._frames[frame] = calculator, previous_cell
        box = (
            cell
            if cell is not None
            else torch.zeros((3, 3), dtype=positions.dtype, device=device)
        )
        with torch.device(device):
            try:
                ii, jj, geometry = calculator.compute(
                    points=positions.detach(),
                    box=box.detach(),
                    periodic=cell is not None,
                    quantities="ijD" if return_vectors else "ijS",
                    copy=copy,
                )
            except RuntimeError as error:
                # An empty CUDA Verlet cache can expose a null pair buffer that
                # PyTorch cannot wrap. An uncached search supplies valid empty
                # tensors; nonempty results and unrelated errors still fail.
                if (
                    device.type != "cuda"
                    or skin == 0
                    or str(error)
                    != "The specified pointer resides on host memory and is not "
                    "registered with any CUDA device."
                ):
                    raise
                ii, jj, geometry = NeighborList(
                    cutoff=float(rcut), full_list=True
                ).compute(
                    points=positions.detach(),
                    box=box.detach(),
                    periodic=cell is not None,
                    quantities="ijD" if return_vectors else "ijS",
                )
                if ii.numel() != 0:
                    raise
        if not return_vectors:
            geometry = geometry.to(torch.int64)
        return ii.to(torch.int64), jj.to(torch.int64), geometry.reshape(-1, 3)
