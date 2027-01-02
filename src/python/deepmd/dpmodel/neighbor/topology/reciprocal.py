# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reciprocal-space topologies for periodic interactions.

K_GRID stores each frame's wave vectors in padded blocks with a validity
mask. PME_MESH stores cells and groups their real-space meshes by size.
Both carry node positions and an initial zero strain. The negative
energy gradients with respect to positions and strain give the forces and
virial, respectively. For nonperiodic batches a masked topology allows the
same module to evaluate its free-space pair interaction.
"""

from __future__ import (
    annotations,
)

import math
import warnings
from dataclasses import (
    dataclass,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    NamedTuple,
)

import array_api_compat
import numpy as np

from deepmd.atomistic.cell import (
    cell_volume,
    check_periodic_cells,
    inverse_cell,
    normalize_coord,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.tensors.array_api import (
        Array,
    )

K_GRID = "k_grid"
"""Name of the topology holding the reciprocal lattice points of periodic frames."""

PME_MESH = "pme_mesh"
"""Name of the topology carrying the cells and the mesh of periodic frames."""


@dataclass
class KGrid:
    r"""Reciprocal lattice points of the periodic frames of a batch, frame by frame.

    Row ``f`` of :attr:`vec` holds the wave numbers :math:`\mathbf{k} = 2\pi
    B_f^{-1}\mathbf{n}` of frame ``f``, for integer :math:`\mathbf{n}`, built
    eagerly outside any compiled region, in blocks of :data:`K_BLOCK` points
    padded with masked guard points to the blocks of the longest row; row
    ``f`` of :attr:`slot` holds the nodes of frame ``f``, padded with ``-1``.
    A frame thus pairs its own wave numbers with its own nodes alone, at a
    cost of the frame count times the padded wave-number count and the
    padded node count, and every sum over the wave numbers of a frame runs
    over the points of a block first. The block, point and slot axes are
    independent dynamic dimensions with at least two entries each, except
    that the slot axis is empty when the node axis is empty.

    The energy is evaluated on the strained geometry of :attr:`strain`:
    positions by ``S = I + strain``, wave numbers by :math:`S^{-T}` and volumes
    by :math:`\det S`, so that the gradient with respect to the strain is the
    negative virial; the phases :math:`\mathbf{k} \cdot \mathbf{r}` do not
    change under the strain. The strain is zero, and the evaluation takes it
    to first order, which fixes the energy and that gradient. The graph lower
    makes :attr:`coord` and :attr:`strain` autograd leaves at its inputs.
    """

    vec: Array
    """(nf, nb, kb, 3) float  the wave numbers of every frame in blocks, in Å⁻¹."""
    mask: Array
    """(nf, nb, kb) bool  real (1) vs guard (0) points."""
    slot: Array
    """(nf, ns) int64  the nodes of every frame, ``-1`` past its last node."""
    volume: Array
    """(nf,) float  the cell volumes, in Å³."""
    coord: Array
    """(N, 3) float  node positions in their periodic cells, in Å."""
    strain: Array
    """(nf, 3, 3) float  zero strain of every frame."""

    PERIODIC: ClassVar[bool] = True
    GEOMETRY: ClassVar[tuple[str, ...]] = ("vec", "volume", "coord", "strain")
    """Fields in the precision of the geometry."""
    LEAVES: ClassVar[tuple[str, ...]] = ("coord", "strain")
    """Fields an autograd backend makes leaves of the energy."""
    AXES: ClassVar[dict[str, dict[int, str]]] = {
        "vec": {0: "frame", 1: "entry", 2: "k_point"},
        "mask": {0: "frame", 1: "entry", 2: "k_point"},
        "slot": {0: "frame", 1: "slot"},
        "volume": {0: "frame"},
        "coord": {0: "node"},
        "strain": {0: "frame"},
    }
    """Dynamic axes of every field: the frame, block, point, slot and node axes."""


@dataclass
class MeshGrid:
    r"""Cells and mesh of the periodic frames of a batch.

    The mesh dimensions depend on each frame's lattice vectors. Frames
    with identical dimensions share FFTs. The geometry remains in input
    order, including the strain of each frame and the positions of its
    nodes. A batch without a cell has identity cells, a minimal mesh and
    an all-false :attr:`mask`.

    The geometry contract is that of :class:`KGrid`: the energy is evaluated
    with the positions strained by ``S = I + strain`` and the cells by
    :math:`B S^{\mathsf{T}}`, the lattice vectors being the rows of
    :math:`B`, so that the fractional coordinates are invariant and the
    gradient with respect to the strain is the negative virial. The volumes
    of the unstrained cells are computed eagerly, and the evaluation scales
    them by :math:`\det S`, to first order in the strain.
    """

    box: Array
    """(nf, 3, 3) float  simulation cells; rows are the lattice vectors, in Å."""
    volume: Array
    """(nf,) float  the cell volumes, in Å³."""
    coord: Array
    """(N, 3) float  node positions, in Å."""
    strain: Array
    """(nf, 3, 3) float  zero strain of every frame."""
    mask: Array
    """(nf,) bool  periodic (1) vs non-periodic (0) frames."""

    PERIODIC: ClassVar[bool] = True
    GEOMETRY: ClassVar[tuple[str, ...]] = ("box", "volume", "coord", "strain")
    LEAVES: ClassVar[tuple[str, ...]] = ("coord", "strain")
    AXES: ClassVar[dict[str, dict[int, str]]] = {
        "box": {0: "frame"},
        "volume": {0: "frame"},
        "coord": {0: "node"},
        "strain": {0: "frame"},
        "mask": {0: "frame"},
    }

    def needs_geometry_gradients(self) -> bool:
        """Request both geometry leaves when a group can contain spectral modes.

        Only a known, uniformly minimal grid can omit their pullback.
        A tensor program must also support nonminimal grids at runtime.
        """
        return True


@dataclass
class MeshPlan(MeshGrid):
    """Fixed tensor signature for a dynamic number of FFT groups."""

    labels: Array
    """Group indices with shape (nf,)."""
    dimensions: Array
    """Even FFT dimensions with shape (ngroups, 3)."""

    AXES: ClassVar[dict[str, dict[int, str]]] = {
        **MeshGrid.AXES,
        "labels": {0: "frame"},
        "dimensions": {0: "mesh_group"},
    }


@dataclass
class UniformMesh(MeshGrid):
    """Geometry for one batched FFT with dynamic sizes given by the mode axes."""

    mode_1: Array
    """(n1,) float  mode indices of the first mesh axis, in FFT order."""
    mode_2: Array
    """(n2,) float  mode indices of the second mesh axis, in FFT order."""
    mode_3: Array
    """(n3,) float  mode indices of the third mesh axis, in FFT order."""

    GEOMETRY: ClassVar[tuple[str, ...]] = (
        *MeshGrid.GEOMETRY,
        "mode_1",
        "mode_2",
        "mode_3",
    )
    AXES: ClassVar[dict[str, dict[int, str]]] = {
        **MeshGrid.AXES,
        "mode_1": {0: "mesh_1"},
        "mode_2": {0: "mesh_2"},
        "mode_3": {0: "mesh_3"},
    }

    def needs_geometry_gradients(self) -> bool:
        """Whether any mode survives removal of the zero and Nyquist planes."""
        return self.regime() != "contact"

    def regime(
        self, *, full_fft: bool = False
    ) -> Literal["contact", "full_fft", "spectral"]:
        """Select the PME operator from the mesh dimensions alone.

        On a two-point last axis the half spectrum has full width and an
        empty interior. A full FFT avoids specializing the adjoint to that
        empty slice. Frozen graphs request it for every spectral mesh so
        the last axis remains dynamic.
        """
        return _mesh_regime(self.mode_1, self.mode_2, self.mode_3, full_fft)


def _mesh_regime(
    first: Array, second: Array, last: Array, full_fft: bool
) -> Literal["contact", "full_fft", "spectral"]:
    if first.shape[0] + second.shape[0] + last.shape[0] == 6:
        return "contact"
    if full_fft or last.shape[0] == 2:
        return "full_fft"
    return "spectral"


class MeshGroup(NamedTuple):
    """Batch rows, group-local node membership and the three FFT axes."""

    frames: Array
    nodes: Array
    frame_id: Array
    mode_1: Array
    mode_2: Array
    mode_3: Array

    def regime(self) -> str:
        return _mesh_regime(self.mode_1, self.mode_2, self.mode_3, False)

    def select(self, mesh: MeshGrid) -> UniformMesh:
        """Gather the active geometry after the position and strain leaves are bound."""
        xp = array_api_compat.array_namespace(mesh.box)
        return UniformMesh(
            xp.take(mesh.box, self.frames, axis=0),
            xp.take(mesh.volume, self.frames, axis=0),
            xp.take(mesh.coord, self.nodes, axis=0),
            xp.take(mesh.strain, self.frames, axis=0),
            xp.take(mesh.mask, self.frames, axis=0),
            self.mode_1,
            self.mode_2,
            self.mode_3,
        )


@dataclass
class GroupedMesh(MeshGrid):
    """Independent FFT grids with a shared physical frame and node layout."""

    groups: tuple[MeshGroup, ...]


K_BLOCK = 128
"""Wave numbers per block of a row of a :class:`KGrid`."""


# Lattice indices become consecutive float64 values before contraction.
_MAX_EXACT_INDEX = 1 << 53
_WAVE_CAPACITY = np.iinfo(np.int64).max // (3 * 8)
_SPECTRUM_CAPACITY = np.iinfo(np.int64).max // 16


def k_grid_bounds_of_cells(
    box: Array, k_max: float, *, batched: bool = False
) -> np.ndarray:
    r"""Per-axis integer wave-number bounds the cells need at ``k_max``.

    A wave number :math:`\mathbf{k} = 2\pi B^{-1}\mathbf{n}` with
    :math:`|\mathbf{k}| \le k_{max}` has :math:`|n_d| \le k_{max} |a_d| / 2\pi`
    along every lattice vector :math:`\mathbf{a}_d` (Cauchy-Schwarz), so the
    bound of every frame is the ceiling of the right-hand side.

    Parameters
    ----------
    box
        Simulation cells with shape ``(nf, 3, 3)`` or ``(nf, 9)``; rows are
        the lattice vectors.
    k_max
        The wave-number cutoff, in Å⁻¹.
    batched
        Whether enumeration pads every frame to the largest integer box.

    Returns
    -------
    np.ndarray
        The per-frame, per-axis integer bounds with shape ``(nf, 3)``.
    """
    cell = np.asarray(to_numpy_array(box), dtype=np.float64).reshape(-1, 3, 3)
    limits = np.ceil(mode_limits(cell, k_max))
    frames = len(cell) if batched else 1
    for frame, row in enumerate(limits.tolist()):
        if not all(0 <= n <= _MAX_EXACT_INDEX for n in row):
            raise ValueError(
                f"Reciprocal grid in frame {frame} exceeds the exact float64 "
                f"index range with bounds {row}"
            )
        _check_wave_table([int(n) for n in row], frames, frame)
    return limits.astype(np.int64)


def _check_wave_table(bounds: list[int], frames: int, frame: int) -> None:
    # Each row stores three int64 indices. Form the product in Python
    # integers before converting bounds to a fixed-width array.
    if frames * math.prod(2 * n + 1 for n in bounds) > _WAVE_CAPACITY:
        raise ValueError(
            f"Reciprocal grid in frame {frame} exceeds the int64 address "
            f"range with bounds {bounds} across {frames} frame(s)"
        )


def mode_limits(cells: Array, k_max: float) -> Array:
    """Bound continuous lattice indices by projection onto each cell vector."""
    xp = array_api_compat.array_namespace(cells)
    x, y, z = xp.unstack(cells, axis=-1)
    return xp.sqrt(x * x + y * y + z * z) * k_max / (2.0 * math.pi)


def validate_k_grid_bounds(bounds: Array | list[int], *, frames: int = 1) -> np.ndarray:
    """Check integer bounds and the table they actually enumerate."""
    values = bounds if isinstance(bounds, (list, tuple)) else to_numpy_array(bounds)
    if np.shape(values) != (3,) or not all(
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= value <= _MAX_EXACT_INDEX
        for value in values
    ):
        raise ValueError(
            "`k_grid_bounds` must be three non-negative integers in the exact "
            f"float64 range, got {values}"
        )
    _check_wave_table([int(n) for n in values], frames, 0)
    return np.asarray(values, dtype=np.int64)


def check_fixed_grid(box: Array, bounds: Array, k_max: float) -> np.ndarray:
    """Warn about missing planes without sizing a hypothetical ragged table."""
    cells = np.asarray(to_numpy_array(box), dtype=np.float64).reshape(-1, 3, 3)
    fixed = validate_k_grid_bounds(bounds, frames=len(cells))
    limits = mode_limits(cells, k_max)
    beyond = np.any(np.floor(limits) > fixed[None, :], axis=1)
    if np.any(beyond):
        f = int(np.argmax(beyond))
        required = [math.ceil(x) if math.isfinite(x) else x for x in limits[f]]
        warnings.warn(
            f"The k-space sum for frame {f} may be truncated by the fixed "
            f"grid {fixed.tolist()}. Increase `k_grid_bounds` to "
            f"{required} to guarantee coverage.",
            stacklevel=3,
        )
    return fixed


def within_cutoff(vectors: Array, k_max: float) -> Array:
    """Test nonzero wave vectors against the closed sphere in float64.

    The integer enumeration omits the origin. Reducing the three squared
    components from left to right preserves the decision at the cutoff.
    """
    xp = array_api_compat.array_namespace(vectors)
    x, y, z = xp.unstack(vectors, axis=-1)
    return x * x + y * y + z * z <= k_max * k_max


@cache
def fft_axis_sizes() -> np.ndarray:
    """List every even 7-smooth axis with exact float64 mode indices.

    Starting with one factor of two and introducing primes in order
    enumerates each size once. The host and tensor program both use a
    lower-bound lookup without factoring a data-dependent number.
    """
    sizes = [2]
    for prime in (2, 3, 5, 7):
        for value in sizes:
            if value <= _MAX_EXACT_INDEX // prime:
                sizes.append(value * prime)
    values = np.asarray(sorted(sizes), dtype=np.int64)
    values.setflags(write=False)
    return values


def minimum_mesh_size(cell: Array, spacing: float) -> Array:
    """Round each lattice-vector length in Å upward using float64 throughout."""
    xp = array_api_compat.array_namespace(cell)
    x, y, z = xp.unstack(xp.astype(cell, xp.float64, copy=False), axis=-1)
    return xp.ceil(xp.sqrt(x * x + y * y + z * z) / spacing)


def mesh_dims_of_cells(
    box: Array, spacing: float, *, channels: int = 1, full_fft: bool = False
) -> tuple[tuple[int, int, int], ...]:
    r"""Select an independent mesh for each cell, in input order.

    Along each lattice vector :math:`\mathbf{a}_d` the mesh holds the
    smallest even FFT-friendly number of points (no prime factor above 7)
    of at least :math:`\lceil |\mathbf{a}_d| / h \rceil`.

    Parameters
    ----------
    box
        Simulation cells with shape (nf, 3, 3) or (nf, 9), in Å.
    spacing
        The largest mesh spacing :math:`h`, in Å.
    channels
        Independent sources transformed together per frame.
    full_fft
        Whether the FFT stores both halves of the spectrum.
    """
    cell = np.asarray(to_numpy_array(box), dtype=np.float64).reshape(-1, 3, 3)
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"Expected positive finite PME spacing, got {spacing}")
    if channels < 1:
        raise ValueError(f"Expected a positive PME channel count, got {channels}")
    sizes = fft_axis_sizes()
    minimum = minimum_mesh_size(cell, spacing)
    index = np.searchsorted(sizes, minimum)
    if np.any(index == len(sizes)):
        frame, axis = np.argwhere(index == len(sizes))[0]
        raise ValueError(
            f"Reciprocal grid in frame {frame} exceeds the exact float64 "
            f"index range on axis {axis} with {minimum[frame, axis]} points"
        )
    dimensions = tuple(tuple(row) for row in sizes[index].tolist())
    # Each group transforms all channels in one complex128 spectrum.
    # The half spectrum also occupies more bytes than the real grid.
    groups: dict[tuple[int, int, int], int] = {}
    for frame, shape in enumerate(dimensions):
        groups[shape] = groups.get(shape, 0) + 1
        x, y, z = shape
        modes = x * y * (z if full_fft else z // 2 + 1)
        if groups[shape] * channels * modes > _SPECTRUM_CAPACITY:
            raise ValueError(
                f"Reciprocal grid in frame {frame} exceeds the int64 address "
                f"range for a complex128 PME spectrum of mesh {shape}, "
                f"{groups[shape]} frame(s) and {channels} channel(s)"
            )
    return dimensions


def mesh_modes(xp: object, n: int, dtype: object, device: object) -> Array:
    """The integer mode indices of an axis of ``n`` points, in FFT order."""
    m = xp.arange(n, dtype=dtype, device=device)
    return xp.where(m > n // 2, m - n, m)


def _cells(box: Array) -> Array:
    """The cells with shape ``(nf, 3, 3)``, from a ``(nf, 9)`` or ``(nf, 3, 3)`` array."""
    xp = array_api_compat.array_namespace(box)
    return xp.reshape(box, (box.shape[0], 3, 3))


def _zero_strain(box: Array) -> Array:
    xp = array_api_compat.array_namespace(box)
    return xp.zeros((box.shape[0], 3, 3), dtype=box.dtype, device=box.device)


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
        points = xp.reshape(coord[:count, :], (*slot.shape, 3))
    else:
        frame = xp.asarray(np.nonzero(valid)[0], device=array_api_compat.device(coord))
        cell = xp_take_rows(cell, frame)
        inverse = xp_take_rows(inverse, frame)
        points = coord[:count, None, :]
    wrapped = normalize_coord(points, cell, inverse=inverse)
    positions = xp.reshape(wrapped, (count, 3))
    if count < coord.shape[0]:
        positions = xp.concat((positions, coord[count:, :]), axis=0)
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
        xp.asarray(modes, device=device), xp.matrix_transpose(basis)[:, None, ...]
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
    device = box.device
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
    device = coord.device
    indices = {size: i for i, size in enumerate(dict.fromkeys(dimensions))}
    return MeshPlan(
        *_mesh_geometry(box, coord, mask),
        xp.asarray([indices[d] for d in dimensions], dtype=xp.int64, device=device),
        xp.reshape(xp.asarray(tuple(indices), dtype=xp.int64, device=device), (-1, 3)),
    )


def empty_mesh_grid(nf: int, coord: Array, *, packed: bool = False) -> MeshGrid:
    """The mesh grid of a batch without periodic frames: every frame masked."""
    xp = array_api_compat.array_namespace(coord)
    device = coord.device
    box = xp.tile(xp.eye(3, dtype=coord.dtype, device=device)[None, ...], (nf, 1, 1))
    mask = xp.zeros((nf,), dtype=xp.bool, device=device)
    if packed:
        return mesh_plan(box, coord, mask, ((2, 2, 2),) * nf)
    return mesh_grid_of_dims(box, coord, (2, 2, 2), mask)
