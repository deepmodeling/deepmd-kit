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

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.cell import (
    cell_volume,
    check_periodic_cells,
    inverse_cell,
    normalize_coord,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_BLOCK,
    K_GRID,
    GroupedMesh,
    KGrid,
    MeshGrid,
    MeshGroup,
    MeshPlan,
    UniformMesh,
    check_fixed_grid,
    fft_axis_sizes,
    k_grid_bounds_of_cells,
    mesh_dims_of_cells,
    mesh_modes,
    minimum_mesh_size,
    mode_limits,
    validate_k_grid_bounds,
    within_cutoff,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_take_rows,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.execution.binding.evaluator import (
        Evaluator,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def _cells(box: Array) -> Array:
    """The cells with shape ``(nf, 3, 3)``, from a ``(nf, 9)`` or ``(nf, 3, 3)`` array."""
    xp = array_api_compat.array_namespace(box)
    return xp.reshape(box, (box.shape[0], 3, 3))


def _zero_strain(box: Array) -> Array:
    xp = array_api_compat.array_namespace(box)
    return xp.zeros(
        (box.shape[0], 3, 3), dtype=box.dtype, device=array_api_compat.device(box)
    )


def enumerate_k_grid_bounds(bounds: Array | list[int]) -> np.ndarray:
    r"""Enumerate the integer wave-number indices within per-axis bounds.

    The grid holds every :math:`\mathbf{n} \neq \mathbf{0}` with
    :math:`|n_d| \le n_d^{max}`, in lexicographic order with the first axis
    outermost. The zero vector is left out: the transform of a Coulomb-like
    kernel is singular there, and the tin-foil convention drops that mode.

    Parameters
    ----------
    bounds
        The per-axis bounds :math:`n_d^{max}` with shape ``(3,)``.

    Returns
    -------
    np.ndarray
        The integer indices with shape ``(nk, 3)``, int64.

    Raises
    ------
    ValueError
        If the bounds are not three non-negative integers.
    """
    return _enumerate_grid(validate_k_grid_bounds(bounds))


def _enumerate_grid(bounds: np.ndarray) -> np.ndarray:
    grids = np.meshgrid(
        *[np.arange(-n, n + 1, dtype=np.int64) for n in bounds], indexing="ij"
    )
    n_grid = np.stack(grids, axis=-1).reshape(-1, 3)
    return n_grid[np.any(n_grid != 0, axis=-1)]


# The kernel transform is singular at zero. Padding uses a nonzero
# lattice index with zero spectral weight.
_GUARD_MODE = (1, 0, 0)
# Padding keeps the block and nonempty slot axes independently dynamic.
_MIN_ENTRIES = 2


def _k_blocks(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Lay the integer lattice indices out in blocks, padded with guard points.

    Returns the indices with shape ``(nf, nb, K_BLOCK, 3)`` and their
    mask with shape ``(nf, nb, K_BLOCK)``.
    """
    longest = max([row.shape[0] for row in rows], default=0)
    blocks = max(-(-longest // K_BLOCK), _MIN_ENTRIES)
    modes = np.tile(
        np.asarray(_GUARD_MODE, dtype=np.float64), (len(rows), blocks * K_BLOCK, 1)
    )
    mask = np.zeros((len(rows), blocks * K_BLOCK), dtype=bool)
    for f, row in enumerate(rows):
        modes[f, : row.shape[0]] = row
        mask[f, : row.shape[0]] = True
    return (
        modes.reshape(len(rows), blocks, K_BLOCK, 3),
        mask.reshape(len(rows), blocks, K_BLOCK),
    )


def _frame_slots(n_node: Array) -> np.ndarray:
    """The nodes of every frame, one row each, padded with ``-1`` to the longest frame."""
    counts = np.asarray(to_numpy_array(n_node), dtype=np.int64).reshape(-1)
    width = max(int(counts.max(initial=0)), _MIN_ENTRIES)
    first = np.cumsum(counts) - counts
    column = np.arange(width, dtype=np.int64)[None, :]
    return np.where(column < counts[:, None], first[:, None] + column, -1)


def _phase_positions(
    coord: Array, slot: np.ndarray, cell: Array, inverse: Array
) -> Array:
    """Remove whole lattice translations before rounding the phase product.

    A translation by an integer combination of the cell vectors contributes
    an integer multiple of 2π to each phase. The image follows the cell under
    deformation. Slots enumerate nodes in frame order, excluding capacity
    beyond the last frame.
    """
    xp = array_api_compat.array_namespace(coord)
    valid = slot >= 0
    count = int(np.count_nonzero(valid))
    if count == 0:
        return coord
    if count == slot.size:
        points = xp.reshape(coord[:count], (*slot.shape, 3))
    else:
        frame = xp.asarray(np.nonzero(valid)[0], device=array_api_compat.device(coord))
        cell = xp_take_rows(cell, frame)
        inverse = xp_take_rows(inverse, frame)
        points = coord[:count, None, :]
    wrapped = normalize_coord(points, cell, inverse=inverse)
    positions = xp.reshape(wrapped, (count, 3))
    if count < coord.shape[0]:
        positions = xp.concat((positions, coord[count:]), axis=0)
    return positions


def _k_grid(
    box: Array, modes: np.ndarray, mask: np.ndarray, slot: np.ndarray, coord: Array
) -> KGrid:
    xp = array_api_compat.array_namespace(box)
    device = array_api_compat.device(box)
    # Only the integer selection is discrete. Both the reciprocal lattice
    # and the volume must follow a deformation of the supplied cell.
    cell = xp.astype(box, xp.float64, copy=False)
    inverse = inverse_cell(cell)
    basis = 2.0 * math.pi * inverse
    vec = xp.matmul(
        xp.asarray(modes, device=device), xp.matrix_transpose(basis)[:, None]
    )
    # Padded slots gather node zero, which requires a nonempty node axis.
    if coord.shape[0] == 0:
        slot = slot[:, :0]
    return KGrid(
        vec=xp.astype(vec, box.dtype, copy=False),
        mask=xp.asarray(mask, device=device),
        slot=xp.asarray(slot, device=device),
        volume=xp.astype(cell_volume(box), box.dtype),
        coord=_phase_positions(coord, slot, cell, inverse),
        strain=_zero_strain(box),
    )


def build_k_grid(box: Array, k_max: float, coord: Array, n_node: Array) -> KGrid:
    r"""Enumerate the reciprocal lattice points of the periodic frames.

    With the lattice vectors as the rows of the cell :math:`B`, the wave
    numbers of a frame are :math:`\mathbf{k} = 2\pi B^{-1}\mathbf{n}` over
    integer :math:`\mathbf{n}` with :math:`0 < |\mathbf{k}| \le k_{max}`, so
    that :math:`\mathbf{a}_d \cdot \mathbf{k} = 2\pi n_d`. Their count is data
    dependent, so the enumeration runs eagerly. The points of every frame
    follow the lexicographic order of their integer indices, and the rows of
    the frames end in masked guard points up to the blocks of the longest
    row.

    Parameters
    ----------
    box
        Simulation cells with shape ``(nf, 3, 3)`` or ``(nf, 9)``; rows are
        the lattice vectors.
    k_max
        The wave-number cutoff, in Å⁻¹.
    coord
        Node positions with shape ``(N, 3)``.
    n_node
        Per-frame node counts with shape ``(nf,)``; the frames occupy
        contiguous spans of the node axis.

    Returns
    -------
    KGrid
        The reciprocal lattice points of every frame, one row each.
    """
    box = _cells(box)
    cells = check_periodic_cells(box)
    bounds = k_grid_bounds_of_cells(cells, k_max)
    rows = []
    for f, cell in enumerate(cells):
        modes = enumerate_k_grid_bounds(bounds[f])
        basis = 2.0 * math.pi * np.linalg.inv(cell)
        vectors = modes.astype(np.float64) @ basis.T
        rows.append(modes[within_cutoff(vectors, k_max)])
    modes, mask = _k_blocks(rows)
    return _k_grid(box, modes, mask, _frame_slots(n_node), coord)


def build_fixed_k_grid(
    box: Array, bounds: Array, k_max: float, coord: Array, n_node: Array
) -> KGrid:
    r"""Evaluate a fixed integer k grid on the cells of the periodic frames.

    Every frame shares the integer indices within ``bounds`` (see
    :func:`enumerate_k_grid_bounds`), so the blocks of a row have the static
    count of the grid. The wave numbers of a frame are :math:`\mathbf{k} =
    2\pi B^{-1}\mathbf{n}`, and the points beyond the cutoff
    :math:`|\mathbf{k}| \le k_{max}` and the guard points that complete the
    last block are masked out.

    The sum is restricted to the fixed grid. Warn when the projection of
    the cutoff sphere onto a lattice axis reaches the next omitted index.
    For skew cells this bound can be conservative. Forces and virials
    remain the derivatives of the energy on the fixed grid.

    Parameters
    ----------
    box
        Simulation cells with shape ``(nf, 3, 3)`` or ``(nf, 9)``; rows are
        the lattice vectors.
    bounds
        The per-axis bounds :math:`n_d^{max}` of the shared integer grid with
        shape ``(3,)``.
    k_max
        The wave-number cutoff, in Å⁻¹.
    coord
        Node positions with shape ``(N, 3)``.
    n_node
        Per-frame node counts with shape ``(nf,)``; the frames occupy
        contiguous spans of the node axis.

    Returns
    -------
    KGrid
        The wave numbers of every frame over the shared grid, one row each.
    """
    box = _cells(box)
    cells = check_periodic_cells(box)
    bounds = check_fixed_grid(cells, bounds, k_max)
    n_grid = _enumerate_grid(bounds)
    modes, mask = _k_blocks([n_grid] * len(cells))
    active = mask.reshape(len(cells), mask.shape[1] * K_BLOCK)
    # The shared grid contracts the lattice axis in two lanes. A matrix
    # product can round the last bit differently on the cutoff sphere.
    basis = 2.0 * math.pi * np.linalg.inv(cells)
    vectors = np.einsum("jm,fdm->fjd", n_grid.astype(np.float64), basis)
    active[:, : len(n_grid)] = within_cutoff(vectors, k_max)
    return _k_grid(box, modes, mask, _frame_slots(n_node), coord)


def empty_k_grid(nf: int, coord: Array) -> KGrid:
    """The k grid of a batch without periodic frames: guard points and no nodes."""
    xp = array_api_compat.array_namespace(coord)
    device = array_api_compat.device(coord)
    eye = xp.tile(xp.eye(3, dtype=coord.dtype, device=device)[None, ...], (nf, 1, 1))
    modes, mask = _k_blocks([np.zeros((0, 3), dtype=np.float64)] * nf)
    return _k_grid(
        eye, modes, mask, np.full((nf, _MIN_ENTRIES), -1, dtype=np.int64), coord
    )


def _mesh_geometry(box: Array, coord: Array, mask: Array) -> tuple[Array, ...]:
    """Compute volumes before applying the coordinate precision to geometry."""
    xp = array_api_compat.array_namespace(coord)
    volume = xp.astype(cell_volume(box), coord.dtype, copy=False)
    box = xp.astype(box, coord.dtype, copy=False)
    return box, volume, coord, _zero_strain(box), mask


def mesh_grid_of_dims(
    box: Array, coord: Array, dims: tuple[int, int, int], mask: Array
) -> UniformMesh:
    """Pack cells, node positions and a mesh of the given dimensions.

    Parameters
    ----------
    box
        Simulation cells with shape ``(nf, 3, 3)``; rows are the lattice
        vectors.
    coord
        Node positions with shape ``(N, 3)``.
    dims
        The even mesh dimensions.
    mask
        Periodic (1) vs non-periodic (0) frames with shape ``(nf,)``.

    Returns
    -------
    MeshGrid
        The cells, the mesh and the geometry of the frames.
    """
    xp = array_api_compat.array_namespace(box)
    device = array_api_compat.device(box)
    return UniformMesh(
        *_mesh_geometry(box, coord, mask),
        *(mesh_modes(xp, n, xp.float64, device) for n in dims),
    )


def build_mesh_grid(
    box: Array,
    spacing: float,
    coord: Array,
    n_node: Array,
    *,
    packed: bool = False,
    channels: int = 1,
    full_fft: bool = False,
) -> MeshGrid:
    """Pack geometry in frame order and batch only compatible meshes.

    The original cells determine the mesh dimensions and volumes. The
    geometry follows the coordinates. FFT indices remain exact in float64.

    Parameters
    ----------
    box
        Simulation cells with shape ``(nf, 3, 3)`` or ``(nf, 9)``; rows are
        the lattice vectors.
    spacing
        The largest mesh spacing, in Å (see :func:`mesh_dims_of_cells`).
    coord
        Node positions with shape ``(N, 3)``.
    n_node
        Per-frame counts with shape (nf,) on the frame-major node axis.
    packed
        Supply the group layout as tensors for a dynamic FFT loop.
    channels
        Number of sources per frame in the FFT batch.
    full_fft
        Whether both halves of the complex spectrum are stored.
    """
    xp = array_api_compat.array_namespace(box)
    box = xp.astype(_cells(box), xp.float64, copy=False)
    dims = mesh_dims_of_cells(
        check_periodic_cells(box),
        spacing,
        channels=channels,
        full_fft=packed or full_fft,
    )
    device = array_api_compat.device(coord)
    if array_api_compat.device(box) != device:
        box = array_api_compat.to_device(box, device)
    mask = xp.ones((box.shape[0],), dtype=xp.bool, device=device)
    if packed:
        return mesh_plan(box, coord, mask, dims)
    if not dims or dims.count(dims[0]) == len(dims):
        return mesh_grid_of_dims(box, coord, dims[0] if dims else (2, 2, 2), mask)

    # Only mixed meshes need the spans of the physical frames. Resolve
    # all node indices together before entering the differentiable sum.
    counts = np.asarray(to_numpy_array(n_node), dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    by_size: dict[tuple[int, int, int], list[int]] = {}
    for frame, size in enumerate(dims):
        by_size.setdefault(size, []).append(frame)
    groups = []
    for size, frames in sorted(by_size.items()):
        nodes = np.concatenate(
            [np.arange(offsets[f], offsets[f + 1], dtype=np.int64) for f in frames]
        )
        frame_id = np.repeat(np.arange(len(frames), dtype=np.int64), counts[frames])
        groups.append(
            MeshGroup(
                xp.asarray(frames, device=device, dtype=xp.int64),
                xp.asarray(nodes, device=device, dtype=xp.int64),
                xp.asarray(frame_id, device=device, dtype=xp.int64),
                *(mesh_modes(xp, n, xp.float64, device) for n in size),
            )
        )
    return GroupedMesh(*_mesh_geometry(box, coord, mask), tuple(groups))


def mesh_plan(
    box: Array,
    coord: Array,
    mask: Array,
    dimensions: tuple[tuple[int, int, int], ...],
) -> MeshPlan:
    """Pack group membership and dimensions in a fixed number of tensor slots."""
    xp = array_api_compat.array_namespace(coord)
    device = array_api_compat.device(coord)
    indices = {size: i for i, size in enumerate(dict.fromkeys(dimensions))}
    return MeshPlan(
        *_mesh_geometry(box, coord, mask),
        xp.asarray([indices[d] for d in dimensions], dtype=xp.int64, device=device),
        xp.reshape(xp.asarray(tuple(indices), dtype=xp.int64, device=device), (-1, 3)),
    )


def empty_mesh_grid(nf: int, coord: Array, *, packed: bool = False) -> MeshGrid:
    """The mesh grid of a batch without periodic frames: every frame masked."""
    xp = array_api_compat.array_namespace(coord)
    device = array_api_compat.device(coord)
    box = xp.tile(xp.eye(3, dtype=coord.dtype, device=device)[None, ...], (nf, 1, 1))
    mask = xp.zeros((nf,), dtype=xp.bool, device=device)
    if packed:
        return mesh_plan(box, coord, mask, ((2, 2, 2),) * nf)
    return mesh_grid_of_dims(box, coord, (2, 2, 2), mask)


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
