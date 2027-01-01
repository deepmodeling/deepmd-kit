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

from deepmd.tensors.array_api import (
    to_numpy_array,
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
