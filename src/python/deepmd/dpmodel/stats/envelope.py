# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighborhood envelope mass for DPA4 and DPA4C training."""

from __future__ import (
    annotations,
)

import hashlib
import json
import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)
from deepmd.dpmodel.neighbor.cutoff import (
    C3CutoffEnvelope,
)
from deepmd.dpmodel.neighbor.exclusions import (
    pair_keep_table,
)
from deepmd.dpmodel.precision import (
    numpy_dtype,
)
from deepmd.dpmodel.sharing import (
    merge_statistic,
)
from deepmd.dpmodel.stats.cache import (
    load_required_items,
    save_items,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.files.paths import (
        DPPath,
    )

log = logging.getLogger(__name__)


def _edge_distances(
    coord: np.ndarray,
    atype: np.ndarray,
    box: np.ndarray | None,
    rcut: float,
    allowed: np.ndarray,
) -> np.ndarray:
    """Return the lengths of the neighbor-graph edges of one frame.

    Parameters
    ----------
    coord : np.ndarray
        Atom coordinates with shape (nloc, 3), in Å.
    atype : np.ndarray
        Atom types with shape (nloc,); a negative type marks a padding atom.
    box : np.ndarray or None
        Cell with shape (9,) in Å, or ``None`` for a non-periodic frame.
    rcut : float
        Cutoff radius in Å.
    allowed : np.ndarray
        Boolean matrix with shape (ntypes, ntypes); false for an excluded
        type pair.

    Returns
    -------
    np.ndarray
        Lengths in Å of the edges from every real atom to every real neighbor
        within ``rcut``, periodic images included and the atom itself left
        out, with shape (nedges,).
    """
    from scipy.spatial import (
        cKDTree,
    )

    from deepmd.dpmodel.neighbor.nlist import (
        extend_coord_with_ghosts,
    )
    from deepmd.dpmodel.neighbor.region import (
        normalize_coord,
    )

    real = atype >= 0
    if not real.all():
        coord = coord[real]
        atype = atype[real]
    if box is not None:
        coord = normalize_coord(coord[None], box.reshape(1, 3, 3))[0]
    # The images are ordered by shift length, so the first nloc extended
    # atoms are the local atoms themselves.
    ext_coord, ext_type, _ = extend_coord_with_ghosts(
        coord[None], atype[None], None if box is None else box[None], rcut
    )
    ext_coord = ext_coord.reshape(-1, 3)
    ext_type = ext_type[0]
    pairs = cKDTree(coord).sparse_distance_matrix(
        cKDTree(ext_coord), rcut, output_type="ndarray"
    )
    first, second = pairs["i"], pairs["j"]
    keep = (second != first) & allowed[atype[first], ext_type[second]]
    return pairs["v"][keep]


def mean_envelope_mass(
    sampled: list[dict[str, Any]],
    radii: list[float],
    *,
    exponent: int,
    ntypes: int,
    exclude_types: list[tuple[int, int]],
    atoms_per_system: int = 1024,
) -> tuple[np.ndarray, int]:
    """Mean envelope mass of the sampled neighborhoods at every cutoff.

    The reference mass of atom ``i`` at cutoff ``r_c`` is
    ``m_i = sum_j E(r_ij; r_c)^2``, where ``E`` is the C^3 edge envelope and
    ``r_ij`` is the unclamped distance. The neighbors are those of the neighbor
    graph the descriptor reads: every atom within the largest cutoff, with no
    capacity limit, after the model-level and descriptor-level pair
    exclusions. The mean runs over the real atoms; padding atoms (negative
    type) are skipped.

    Frames are evenly spaced among the nonempty frames of each system.
    The largest real atom count determines the number of whole frames that
    fit in the budget. Every nonempty system contributes at least one frame,
    even when it exceeds the budget. Each sampled real atom has equal weight.

    Parameters
    ----------
    sampled : list[dict[str, Any]]
        Sampled systems carrying ``coord`` with shape (nf, nloc * 3),
        ``atype`` with shape (nf, nloc), an optional ``box`` with shape
        (nf, 9) and optional model-level ``pair_exclude_types``.
    radii : list[float]
        Cutoff radii in Å at which the mass is measured.
    exponent : int
        Exponent of the C^3 edge envelope.
    ntypes : int
        Number of atom types.
    exclude_types : list[tuple[int, int]]
        Descriptor-level excluded type pairs.
    atoms_per_system : int
        Atom budget of the frames read from one sampled system.

    Returns
    -------
    np.ndarray
        Mean envelope mass per atom at every radius, with shape
        (len(radii),), in float64.
    int
        Number of atoms averaged, the weight of the mean when the
        measurements of several datasets are merged.

    Raises
    ------
    ValueError
        If the sample holds no atom, or if the mean mass is not positive (no
        sampled atom has a neighbor inside a cutoff).
    """
    rcut = max(radii)
    envelope = C3CutoffEnvelope(rcut=rcut, exponent=exponent)
    cutoffs, inverse = np.unique(radii, return_inverse=True)
    mass_sum = np.zeros(len(cutoffs), dtype=np.float64)
    atom_count = 0
    for system in sampled:
        atype = to_numpy_array(system["atype"]).astype(np.int64)
        counts = np.count_nonzero(atype >= 0, axis=1)
        nonempty = np.flatnonzero(counts)
        if nonempty.size == 0:
            continue
        limit = max(1, atoms_per_system // counts.max())
        indices = np.linspace(
            0, nonempty.size - 1, min(nonempty.size, limit), dtype=np.float64
        )
        frames = nonempty[indices.round().astype(np.int64)]
        atype = atype[frames]
        nframes, nloc = atype.shape
        coord = to_numpy_array(system["coord"]).astype(np.float64)[frames]
        box = system.get("box")
        box = None if box is None else to_numpy_array(box).astype(np.float64)[frames]
        allowed = pair_keep_table(
            ntypes, [*exclude_types, *system.get("pair_exclude_types", [])]
        )
        # === Step 1. Edge lengths of the training neighbor graph ===
        distance = np.concatenate(
            [
                _edge_distances(
                    coord[frame].reshape(nloc, 3),
                    atype[frame],
                    None if box is None else box[frame],
                    rcut,
                    allowed,
                )
                for frame in range(nframes)
            ]
        )
        # === Step 2. Degree sum over the real atoms ===
        # Every edge ends at a real atom, so the sum of the squared envelopes
        # over the edges is the sum of the degrees over the real atoms.
        atom_count += int(counts[frames].sum())
        for index, radius in enumerate(cutoffs):
            mass_sum[index] += float(np.sum(envelope.call(distance, rcut=radius) ** 2))
    if atom_count == 0:
        raise ValueError(
            "The statistics sample contains no real atoms. "
            "Check the atom types in the sampled frames."
        )
    mass = mass_sum[inverse] / atom_count
    failed = ~_finite_positive(mass)
    if failed.any():
        raise ValueError(
            f"Mean envelope mass must be positive at cutoffs "
            f"{np.asarray(radii)[failed].tolist()} Å, got {mass[failed].tolist()}. "
            "Check neighbor distances and excluded type pairs."
        )
    return mass, atom_count


def _finite_positive(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values) & (values > 0.0)


def _mass_key(
    radii: list[float],
    exponent: int,
    pairs: list[tuple[int, int]],
) -> str:
    key = json.dumps([list(radii), exponent, pairs])
    return f"dpa4_envelope_mass_{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def load_or_measure_envelope_mass(
    merged: Callable[[], list[dict[str, Any]]] | list[dict[str, Any]],
    path: DPPath | None,
    *,
    radii: list[float],
    exponent: int,
    ntypes: int,
    exclude_types: list[tuple[int, int]],
) -> tuple[np.ndarray, int]:
    """Read the mean envelope mass from a statistics file or measure it.

    The record is keyed by the descriptor settings the measurement depends on
    (cutoffs, envelope exponent and descriptor-level exclusions), so a
    statistics file shared by differently configured descriptors never
    returns another descriptor's mass. Model-level pair exclusions act on the
    sampled data, like the data themselves, so a statistics file belongs to
    one data and model configuration, as for the other statistics it holds.

    Parameters
    ----------
    merged : Callable[[], list[dict]] or list[dict]
        Sampled systems (see :func:`mean_envelope_mass`), or a lazy callable
        that returns them; it is called only when no record exists.
    path : DPPath or None
        Statistics file directory, or None to measure without a record.
    radii, exponent, ntypes, exclude_types
        As in :func:`mean_envelope_mass`.

    Returns
    -------
    np.ndarray
        Mean envelope mass at every radius, with shape (len(radii),).
    int
        Number of atoms averaged.
    """
    if path is not None:
        pairs = sorted({(min(i, j), max(i, j)) for i, j in exclude_types})
        key = _mass_key(radii, exponent, pairs)
        # Equivalent exclusion lists share the canonical key. A record
        # keyed by the exact supplied list is valid for that same list.
        original = sorted((i, j) for i, j in exclude_types)
        source = key
        if original != pairs and not (path / key).is_file():
            alternate = _mass_key(radii, exponent, original)
            if (path / alternate).is_file():
                source = alternate
        items = load_required_items(path, [source])
        if items is not None:
            stored = items[source]
            if (
                stored.shape == (1 + len(radii),)
                and stored.dtype.kind in "fiu"
                and _finite_positive(stored).all()
                and float(stored[0]).is_integer()
            ):
                return stored[1:], int(stored[0])
            if path.mode == "r":
                raise ValueError(
                    f"Invalid envelope statistics {path / source}: expected a positive "
                    f"atom count and {len(radii)} finite positive masses."
                )
    mass, count = mean_envelope_mass(
        merged() if callable(merged) else merged,
        radii,
        exponent=exponent,
        ntypes=ntypes,
        exclude_types=exclude_types,
    )
    if path is not None:
        save_items(path, {key: np.concatenate(([count], mass))})
    log.info(
        "Mean envelope mass of %d training atoms at cutoffs %s Å: %s",
        count,
        [float(radius) for radius in radii],
        [round(float(value), 4) for value in mass],
    )
    return mass, count


def checked_envelope_mass(
    mass: np.ndarray,
    density_floor: float,
    *,
    dtype: Any,
    size: int,
) -> np.ndarray:
    """Return the stored mass if it gives a finite positive normalization floor."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        stored = np.asarray(mass, dtype=dtype)
        scale = np.asarray(density_floor, dtype=dtype)
        floor = np.asarray(scale * stored, dtype=dtype)
    if stored.shape != (size,):
        raise ValueError(
            f"Expected envelope_mass with shape ({size},), got {stored.shape}."
        )
    if not np.all(np.isfinite(floor) & (floor > 0)):
        raise ValueError(
            f"density_floor * envelope_mass must be positive and finite in "
            f"{stored.dtype}, got {density_floor} * {stored}."
        )
    return stored


def store_envelope_mass(descriptor: Any, mass: np.ndarray, count: float) -> None:
    """Write a measured mean envelope mass into a descriptor's buffer.

    The buffer is a backend array, so the stored value takes its dtype and
    device; the atom count is kept beside it as the weight of the mean when
    the measurements of several replicas are merged.

    Parameters
    ----------
    descriptor
        DPA4-family descriptor carrying ``envelope_mass`` and
        ``envelope_count``.
    mass
        Mean envelope mass at every radius the descriptor reads, with shape
        ``(len(radii),)``.
    count
        Number of atoms averaged.
    """
    buffer = descriptor.envelope_mass
    mass = checked_envelope_mass(
        mass, descriptor.density_floor, dtype=numpy_dtype(buffer), size=buffer.shape[0]
    )
    xp = array_api_compat.array_namespace(buffer)
    buffer[...] = xp_asarray_nodetach(
        xp, mass, dtype=buffer.dtype, device=array_api_compat.device(buffer)
    )
    descriptor.envelope_count = float(count)


def merge_envelope_mass(descriptor: Any, replica: Any, weight: float | None) -> None:
    """Merge the envelope mass measured by a sharing replica into a descriptor.

    The masses average over the atoms each descriptor measured, the atoms of
    the replica weighted by its sampling probability relative to this
    descriptor, as the shared statistics of other descriptors.

    Parameters
    ----------
    descriptor
        Descriptor that owns the shared parameters and receives the merge.
    replica
        Descriptor whose measurement is merged in.
    weight
        Sampling probability relative to the first sampled task, or
        ``None`` when this replica supplies the first weighted observation.
    """
    total = merge_statistic(descriptor.envelope_count, replica.envelope_count, weight)
    if total == 0.0:
        return
    # The weighted sum can exceed the range of the stored mean.
    mass = merge_statistic(
        descriptor.envelope_count
        * to_numpy_array(descriptor.envelope_mass).astype(np.float64),
        replica.envelope_count
        * to_numpy_array(replica.envelope_mass).astype(np.float64),
        weight,
    )
    store_envelope_mass(descriptor, mass / total, total)
