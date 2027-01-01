# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic geometry and sums inside whole-frame tensor programs."""

from __future__ import (
    annotations,
)

import math
from contextlib import (
    ExitStack,
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import numpy as np
import torch

from deepmd.atomistic.cell import (
    cell_volume,
    normalize_coord,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_BLOCK,
    K_GRID,
    KGrid,
    MeshPlan,
    enumerate_k_grid_bounds,
    fft_axis_sizes,
    minimum_mesh_size,
    mode_limits,
    within_cutoff,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )


class _MeshGeometry:
    """Find equal FFT dimensions without removing any continuous cell dependency."""

    def __init__(self, spacing: float, device: torch.device) -> None:
        self.spacing = spacing
        self.sizes = torch.tensor(fft_axis_sizes(), dtype=torch.int64, device=device)

    def __call__(self, box: torch.Tensor, coord: torch.Tensor) -> MeshPlan:
        cell = box.reshape(-1, 3, 3).double()
        minimum = minimum_mesh_size(cell, self.spacing)
        sizes = self.sizes[torch.searchsorted(self.sizes, minimum)]
        dimensions, labels = torch.unique(sizes, dim=0, return_inverse=True)
        torch._check(dimensions.shape[0] > 0)
        volume = cell_volume(cell)
        return MeshPlan(
            cell.to(coord.dtype),
            volume.to(coord.dtype),
            coord,
            torch.zeros_like(cell, dtype=coord.dtype),
            torch.ones_like(volume, dtype=torch.bool),
            labels,
            dimensions,
        )


def _multiply_add(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return x * y + z


class _LatticeArithmetic(NamedTuple):
    """Bind the rounding of the host's three-column solver and projections."""

    panel: Callable
    forward: Callable
    backward: Callable
    product: Callable
    paired: bool


def _host_arithmetic() -> _LatticeArithmetic:
    """Identify contractions before exporting the integer selection.

    With a = 1/2 + 2^-28 and c = round(a²), only a fused operation
    retains a² - c = 2^-56. Inverting a unit triangle exposes this
    residual in its corner. The final pivot of the two-column panel
    is 1/8 - (a² - c). A shared grid contracts the first and third
    lanes together when 1 - 1 + 2^-54 rounds to zero.
    """
    from torch._inductor.inductor_prims import (
        fma,
    )

    a = 0.5 + 2.0**-28
    c = a * a
    lower = np.array([[1.0, 0, 0], [a, 1, 0], [c, a, 1]])
    panel = np.array([[1.0, 0, 1], [0, 1, a], [-c, a, 0.125]])
    schur, forward, backward = np.linalg.inv(np.stack((panel, lower, lower.T)))
    factors = np.array([[1.0, a, 0], [0, 1, 0], [0, 0, 1]])
    product = factors @ panel.T
    terms = np.array([[[1.0, -1.0, 2.0**-54]]])
    paired = np.einsum("jm,fdm->fjd", np.ones((1, 3), dtype=np.float64), terms)
    return _LatticeArithmetic(
        fma if schur[2, 2] != 8.0 else _multiply_add,
        fma if forward[2, 0] != 0.0 else _multiply_add,
        fma if backward[0, 2] != 0.0 else _multiply_add,
        fma if product[0, 2] != 0.0 else _multiply_add,
        bool(paired[0, 0, 0] == 0.0),
    )


def _inverse_lattice(
    cell: torch.Tensor, arithmetic: _LatticeArithmetic
) -> torch.Tensor:
    """Solve three unit right-hand sides by partial-pivoted LU in float64.

    A single rounding difference in the inverse can admit a pair of
    modes. Solve the first two columns as one panel and use its Schur
    complement for the last diagonal. Fused multiply-adds preserve the
    rounding of the panel update and triangular solves in the compiled
    calculation.
    """
    rows = torch.arange(3, dtype=torch.int64, device=cell.device)
    pivot = cell[:, :, 0].abs().argmax(dim=1, keepdim=True)
    order = torch.where(rows == pivot, 0, torch.where(rows == 0, pivot, rows))
    a, b, c = cell.gather(1, order[:, :, None].expand(-1, -1, 3)).unbind(1)
    x, y, z = (order[:, :, None] == rows).double().unbind(1)
    inv_a = a[:, :1].reciprocal()
    l10 = b[:, :1] * inv_a
    l20 = c[:, :1] * inv_a
    u11 = b[:, 1:2] - l10 * a[:, 1:2]
    t21 = c[:, 1:2] - l20 * a[:, 1:2]
    swap = t21.abs() > u11.abs()

    def pivot_rows(
        first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.where(swap, second, first), torch.where(swap, first, second)

    l10, l20 = pivot_rows(l10, l20)
    u11, t21 = pivot_rows(u11, t21)
    u12, t22 = pivot_rows(b[:, 2:], c[:, 2:])
    y, z = pivot_rows(y, z)
    inv_b = u11.reciprocal()
    l21 = t21 * inv_b
    u12 = u12 - l10 * a[:, 2:]
    u22 = t22 - arithmetic.panel(l21, u12, l20 * a[:, 2:])

    # Forward and backward substitution on the permuted identity.
    y = y - l10 * x
    z = arithmetic.forward(-l21, y, z - l20 * x) * u22.reciprocal()
    y = (y - u12 * z) * inv_b
    x = arithmetic.backward(-a[:, 1:2], y, x - a[:, 2:] * z) * inv_a
    return torch.stack((x, y, z), dim=1)


def _wave_vectors(
    cell: torch.Tensor, modes: torch.Tensor, arithmetic: _LatticeArithmetic
) -> torch.Tensor:
    """Contract the shared grid in two lanes and per-frame grids in order."""
    a, b, c = (2.0 * math.pi * _inverse_lattice(cell, arithmetic)).unbind(-1)
    i, j, k = modes.double().unbind(-1)
    first = i[..., None] * a[:, None, :]
    if modes.ndim == 2:
        if arithmetic.paired:
            return first + k[..., None] * c[:, None, :] + j[..., None] * b[:, None, :]
        return first + j[..., None] * b[:, None, :] + k[..., None] * c[:, None, :]
    second = arithmetic.product(j[..., None], b[:, None, :], first)
    return arithmetic.product(k[..., None], c[:, None, :], second)


class _WaveGeometry:
    """Select explicit lattice modes on full frames with fixed atom slots."""

    def __init__(
        self, k_max: float, bounds: np.ndarray | None, device: torch.device
    ) -> None:
        self.k_max = k_max
        self.arithmetic = _host_arithmetic()
        self.modes = (
            None
            if bounds is None
            else torch.tensor(
                enumerate_k_grid_bounds(bounds), dtype=torch.int64, device=device
            )
        )

    def _ragged_grid(self, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Each frame enumerates its own integer box. Combining per-axis
        # extrema from differently oriented cells can multiply three
        # unrelated large dimensions.
        bounds = mode_limits(cell, self.k_max).ceil().long()
        sizes = bounds * 2 + 1
        total = (sizes.prod(-1) - 1)[:, None]
        width = total.amax().item()
        torch._constrain_as_size(width, min=2)
        row = torch.arange(width, dtype=torch.int64, device=cell.device)
        # A lexicographic grid has the zero mode exactly at its center.
        valid = row < total
        index = torch.where(valid, row + (row >= total // 2).long(), 0)
        y, z = sizes[:, 1:2], sizes[:, 2:3]
        modes = torch.stack((index // (y * z), (index // z) % y, index % z), dim=-1)
        vectors = _wave_vectors(cell, modes - bounds[:, None], self.arithmetic)

        # Pack only retained modes before forming the much larger phase
        # arrays. A nonzero guard vector keeps the transform finite even
        # when the cutoff sphere of a frame is empty.
        active = within_cutoff(vectors, self.k_max) & valid
        counts = active.sum(-1)
        # A single packed matrix avoids many small CPU products. CUDA
        # lowering requires a known inner block size to infer the layout
        # of batched matrix products with a data-dependent mode count.
        if cell.is_cuda:
            blocks = ((counts.amax() + K_BLOCK - 1) // K_BLOCK).clamp_min(2).item()
            torch._constrain_as_size(blocks, min=2)
            size = K_BLOCK
        else:
            blocks = 1
            size = counts.amax().clamp_min(2).item()
            torch._constrain_as_size(size, min=2)
        column = torch.arange(blocks * size, dtype=torch.int64, device=cell.device)
        keep = column < counts[:, None]
        starts = counts.cumsum(0) - counts
        slots = torch.where(keep, column + starts[:, None] + 1, 0)
        retained = torch.nonzero(active.flatten()).flatten()
        rows = torch.cat((retained.new_zeros(1), retained))
        selected = vectors.reshape(-1, 3)[rows[slots]]
        shape = (cell.shape[0], blocks, size)
        return selected.reshape(*shape, 3), keep.reshape(shape)

    def __call__(self, box: torch.Tensor, coord: torch.Tensor) -> KGrid:
        cell = box.reshape(-1, 3, 3).double()
        if self.modes is None:
            vectors, active = self._ragged_grid(cell)
        else:
            vectors = _wave_vectors(cell, self.modes, self.arithmetic)
            active = within_cutoff(vectors, self.k_max)[:, None]
            vectors = vectors[:, None]
        # Padded sites retain their row and carry zero charge.
        rows = torch.arange(coord.shape[0], dtype=torch.int64, device=coord.device)
        return KGrid(
            vectors.to(coord.dtype),
            active,
            rows.reshape(cell.shape[0], -1),
            cell_volume(cell).to(coord.dtype),
            normalize_coord(coord.reshape(cell.shape[0], -1, 3), cell).reshape_as(
                coord
            ),
            torch.zeros_like(cell, dtype=coord.dtype),
        )


@contextmanager
def bind_boundary(evaluate: Evaluator, *, periodic: bool) -> Iterator[None]:
    """Bind an isolated calculation to its actual boundary before tracing.

    The open program needs only the pair sum. The periodic program reads
    the live cell and does not construct a placeholder list of open pairs.
    """
    from deepmd.dpmodel.long_range.latent_charge import (
        LatentChargeLongRange,
    )
    from deepmd.execution.kernels.readout.pme import (
        MeshEnergy,
    )

    model = evaluate.model
    if not isinstance(model, torch.nn.Module):
        yield
        return

    # Selected operations are keyed by live layer identity. Specialize only
    # the long-range terms of the isolated model, restoring inherited methods
    # as well as instance attributes before verifying the next boundary.
    def specialize(term: LatentChargeLongRange, name: str, value: object) -> None:
        if name in vars(term):
            restore.callback(setattr, term, name, vars(term)[name])
        else:
            restore.callback(delattr, term, name)
        setattr(term, name, value)

    device = evaluate.target.device
    with ExitStack() as restore:
        for term in model.modules():
            if not isinstance(term, LatentChargeLongRange) or not term.periodic:
                continue
            if not periodic:
                specialize(term, "periodic", False)
                continue
            if term.k_grid_mode == "pme":
                geometry = _MeshGeometry(term.mesh_spacing(), device)
                energy = MeshEnergy(
                    term.kernel, term.charge_net.dim_out, term.pme_order
                )
                specialize(term, "reciprocal_energy", energy)
            else:
                params = term.topology_params()[K_GRID]
                geometry = _WaveGeometry(params["k_max"], params.get("bounds"), device)
            specialize(term, "periodic_geometry", geometry)
        yield
