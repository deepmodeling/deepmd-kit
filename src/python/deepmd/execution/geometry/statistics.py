# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor counts and closest pair distances over bounded batches of frames."""

from __future__ import (
    annotations,
)

import logging
import math
import os
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np
import torch

from deepmd.atomistic.cell import (
    normalize_coord,
    reduce_cells,
    to_face_distance,
    valid_cells,
)
from deepmd.dpmodel.neighbor.local.dense import (
    extend_coord_with_ghosts,
)
from deepmd.dpmodel.neighbor.local.images import (
    image_reach,
)
from deepmd.execution.runtime.batching import (
    AutoBatchSize,
)
from deepmd.tensors.array_api import (
    NativeOP,
    xp_scatter_sum,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    host_tensor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.dpmodel.composition.evaluation.model import (
        BaseModel,
    )
    from deepmd.tensors.array_api import (
        Array,
    )
    from deepmd.train.prepare.neighbors import (
        NeighborStatData,
    )
    from deepmd.train.sampling.npy.stream import (
        DeepmdDataSystem,
    )

log = logging.getLogger(__name__)


#: Maximum pair count materialized per center block in :class:`NeighborStatOP`.
_MAX_STAT_PAIR_ELEMENTS = 2_000_000


def _stat_image_bounds(reduced_cell: Array, rcut: float) -> Array:
    """Bound lattice shifts covering both ``rcut`` and each center's nearest image.

    Every real atom has a periodic self-image at distance ``L = min_k ||b_k||``,
    so its nearest neighbor distance is at most ``L``. For wrapped coordinates
    in ``[0, 1)^3``, a shift with ``|s_k| >= 2`` corresponds to a Voronoi
    fractional coordinate ``|u_k| > 1``. By the Voronoi inequality
    ``2 |v . b_k| <= ||b_k||^2`` and ``|u_m| <= ||v|| / h_m < L / h_m``, this is
    possible only when
    ``(L / h_i) |b_i . b_k| + (L / h_j) |b_j . b_k| > 0.5 ||b_k||^2``.
    Otherwise ``|s_k| <= 1`` suffices on axis ``k`` for the minimum distance.
    """
    xp = array_api_compat.array_namespace(reduced_cell)
    c64 = (
        reduced_cell
        if reduced_cell.dtype == xp.float64
        else xp.astype(reduced_cell, xp.float64)
    )
    heights = to_face_distance(c64)
    b0, b1, b2 = c64[:, 0, :], c64[:, 1, :], c64[:, 2, :]
    n0 = xp.sum(b0 * b0, axis=-1)
    n1 = xp.sum(b1 * b1, axis=-1)
    n2 = xp.sum(b2 * b2, axis=-1)
    g01 = xp.abs(xp.sum(b0 * b1, axis=-1))
    g02 = xp.abs(xp.sum(b0 * b2, axis=-1))
    g12 = xp.abs(xp.sum(b1 * b2, axis=-1))
    shortest = xp.sqrt(xp.minimum(xp.minimum(n0, n1), n2))

    inv_h0 = shortest / heights[:, 0]
    inv_h1 = shortest / heights[:, 1]
    inv_h2 = shortest / heights[:, 2]
    slack = 0.5 * (1.0 - 1e-12)
    needs_extra = xp.stack(
        (
            (inv_h1 * g01 + inv_h2 * g02) > (slack * n0),
            (inv_h0 * g01 + inv_h2 * g12) > (slack * n1),
            (inv_h0 * g02 + inv_h1 * g12) > (slack * n2),
        ),
        axis=-1,
    )
    minimum = xp.where(needs_extra, shortest[:, None] / heights, 1.0)
    return image_reach(xp.maximum(float(rcut) / heights, minimum))


def iter_neighbor_stat_batches(
    data: DeepmdDataSystem | NeighborStatData,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
    """Yield aligned frame batches for neighbor statistics.

    ``DP_NEIGHBOR_STAT_BATCH_SIZE`` limits the number of frames handed to a
    distance calculation (default: 8), independently of training/inference
    batch sizes. It bounds the pair-distance intermediates without changing
    the frames selected by the data source.
    """
    value = os.environ.get("DP_NEIGHBOR_STAT_BATCH_SIZE", "8")
    try:
        batch_size = int(value)
    except ValueError as exc:
        raise ValueError(
            "DP_NEIGHBOR_STAT_BATCH_SIZE must be a positive integer"
        ) from exc
    if batch_size < 1:
        raise ValueError("DP_NEIGHBOR_STAT_BATCH_SIZE must be a positive integer")
    for coord, atype, cell, set_path in data.iter_neighbor_sets():
        for start in range(0, coord.shape[0], batch_size):
            frames = slice(start, start + batch_size)
            positions, types = coord[frames], atype[frames]
            batch_cell = cell[frames] if cell is not None else None
            finite = np.isfinite(positions.reshape(*types.shape, 3)).all(axis=2)
            invalid = (~finite & (types >= 0)).any(axis=1)
            if invalid.any():
                raise ValueError(
                    f"Non-finite atom coordinates in {set_path}, "
                    f"frame {start + invalid.argmax()}."
                )
            if not finite.all():
                positions = positions.copy()
                positions.reshape(*types.shape, 3)[~finite] = 0.0
            if batch_cell is not None:
                valid = valid_cells(batch_cell)
                if not valid.all():
                    frame = int(valid.argmin())
                    reason = (
                        "Singular"
                        if np.isfinite(batch_cell[frame]).all()
                        else "Non-finite"
                    )
                    raise ValueError(
                        f"{reason} cell in {set_path}, frame {start + frame}."
                    )
            yield positions, types, batch_cell, set_path


class NeighborStatOP(NativeOP):
    """Compute per-frame neighbor statistics in the input array namespace.

    Counts include only distances strictly below the cutoff. A bounded
    search can also return candidates at the cutoff itself.

    Parameters
    ----------
    ntypes
        The number of atom types.
    rcut
        The cutoff radius in Å.
    mixed_types : bool
        If True, treat all types as a single type.
    """

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_types: bool,
    ) -> None:
        if not math.isfinite(rcut) or rcut <= 0:
            raise ValueError(f"rcut must be finite and positive in Å, got {rcut}.")
        self.rcut = rcut
        self.ntypes = ntypes
        self.mixed_types = mixed_types

    def call(
        self,
        coord: Array,
        atype: Array,
        cell: Array | None,
    ) -> tuple[Array, Array]:
        """Find the nearest real neighbor and the maximum neighbor counts.

        Parameters
        ----------
        coord
            The coordinates of atoms.
        atype
            The atom types.
        cell
            The cell.

        Returns
        -------
        Array
            The minimum squared distance per center, with shape (nf, nloc).
        Array
            The maximum neighbor count per frame and type, with shape
            (nf, ntypes), or (nf, 1) for mixed types.
        """
        xp = array_api_compat.array_namespace(coord, atype)
        device = array_api_compat.device(coord)
        nframes, nloc = atype.shape
        n_cols = 1 if self.mixed_types else self.ntypes
        if nframes == 0 or nloc == 0:
            return (
                xp.empty((nframes, nloc), dtype=coord.dtype, device=device),
                xp.zeros((nframes, n_cols), dtype=atype.dtype, device=device),
            )

        # === Step 1. Reduce periodic cells and wrap coordinates ===
        local_positions = xp.reshape(coord, (nframes, nloc, 3))
        reduced_cell: Array | None = None
        nbuff = None
        if cell is not None:
            reduced_cell = reduce_cells(cell)
            local_positions = normalize_coord(local_positions, reduced_cell)
            nbuff = _stat_image_bounds(reduced_cell, self.rcut)

        # === Step 2. Extend periodic ghosts and accumulate in center blocks ===
        extend_coord, extend_atype, _ = extend_coord_with_ghosts(
            local_positions, atype, reduced_cell, self.rcut, nbuff=nbuff
        )
        nall = extend_atype.shape[1]
        positions = xp.reshape(extend_coord, (nframes, nall, 3))
        ext_idx = xp.arange(nall, dtype=xp.int64, device=device)
        real_neighbor = extend_atype >= 0
        if n_cols > 1 and not array_api_compat.is_numpy_array(extend_atype):
            species = xp.astype(
                xp.where(real_neighbor, extend_atype, xp.zeros_like(extend_atype)),
                xp.int64,
                copy=False,
            )
        rcut_sq = self.rcut * self.rcut
        block_size = max(
            1, min(nloc, _MAX_STAT_PAIR_ELEMENTS // max(nframes * nall, 1))
        )

        min_rr2_blocks: list[Array] = []
        max_nnei: Array | None = None
        for start in range(0, nloc, block_size):
            stop = min(start + block_size, nloc)
            diff = positions[:, None, :, :] - positions[:, start:stop, None, :]
            # Exclude self-pairs and padded atoms at both ends before reductions.
            center_idx = xp.arange(start, stop, dtype=xp.int64, device=device)
            self_pair = center_idx[:, None] == ext_idx[None, :]
            real_center = atype[:, start:stop] >= 0
            valid_pair = (
                ~self_pair[None, :, :]
                & real_center[:, :, None]
                & real_neighbor[:, None, :]
            )
            rr2 = xp.sum(xp.square(diff), axis=-1)
            rr2 = xp.where(valid_pair, rr2, xp.full_like(rr2, xp.inf))
            min_rr2_blocks.append(xp.min(rr2, axis=-1))

            within_rcut = valid_pair & (rr2 < rcut_sq)
            if n_cols == 1:
                nnei = xp.sum(xp.astype(within_rcut, xp.int64), axis=-1, keepdims=True)
            elif array_api_compat.is_numpy_array(within_rcut):
                # NumPy can count only the selected images. Each flattened
                # center owns one consecutive block of species bins.
                edges = np.flatnonzero(within_rcut)
                frame_size = (stop - start) * nall
                labels = extend_atype[edges // frame_size, edges % nall]
                bins = (edges // nall) * n_cols + labels
                nnei = np.bincount(
                    bins, minlength=nframes * (stop - start) * n_cols
                ).reshape(nframes, stop - start, n_cols)
            else:
                # A fixed-size scatter avoids synchronizing to read the
                # number of selected edges on the device.
                index = xp.broadcast_to(species[:, None, :], within_rcut.shape)
                nnei = xp_scatter_sum(
                    xp.zeros(
                        (nframes, stop - start, n_cols), dtype=xp.int64, device=device
                    ),
                    2,
                    index,
                    xp.astype(within_rcut, xp.int64),
                )
            block_max = xp.max(nnei, axis=1)
            max_nnei = (
                block_max if max_nnei is None else xp.maximum(max_nnei, block_max)
            )

        min_rr2 = (
            min_rr2_blocks[0]
            if len(min_rr2_blocks) == 1
            else xp.concat(min_rr2_blocks, axis=1)
        )
        assert max_nnei is not None
        return min_rr2, max_nnei


def minimum_distances(model: BaseModel, frames: AtomicFrames) -> np.ndarray:
    """Find the closest pair per padded host frame, including periodic self-images.

    Distances are in Å. An isolated site has no finite neighbor. DeepSpin
    placeholders coincide with their owners and are excluded from every pair
    by the descriptor. Active virtual sites participate at their displaced
    positions, including their distances to their own real sites.
    """
    from deepmd.execution.geometry.spin import (
        tabulation_sites,
    )

    positions, types = tabulation_sites(model, frames)
    # The counting radius does not restrict the nearest-image search.
    squared, _ = NeighborStatOP(1, 1e-6, mixed_types=True)(
        positions, types, frames.cell
    )
    return np.sqrt(squared.min(axis=1, initial=np.inf))


class NeighborStatDP:
    """Reduce neighbor counts and distances over the frames supplied by the reader.

    Parameters
    ----------
    ntypes : int
        Number of atom types.
    rcut : float
        Cutoff radius in Å.
    mixed_type : bool, optional
        Count neighbors of all types together.
    """

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_type: bool = False,
    ) -> None:
        self.rcut = rcut
        self.ntypes = ntypes
        self.mixed_type = mixed_type
        self.op = NeighborStatOP(ntypes, rcut, mixed_type)

    @classmethod
    def measure(
        cls,
        data: DeepmdDataSystem | NeighborStatData,
        type_map: list[str] | None,
        rcut: float,
        mixed_type: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Measure the data over all model and data types, including absent species."""
        ntypes = max(len(type_map or []), data.get_ntypes())
        return cls(ntypes, rcut, mixed_type=mixed_type).get_stat(data)

    @classmethod
    def minimum_distance(cls, data: DeepmdDataSystem | NeighborStatData) -> float:
        """Return the closest distance in Å, capped at 10 Å.

        The distance reduction includes all candidates independently of the
        counting radius. A small positive radius supplies periodic images.
        """
        distance, _ = cls.measure(data, None, 1e-6, mixed_type=True)
        return distance

    def _evaluate_batch(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.op(coord, atype, cell)

    def iterator(
        self, data: DeepmdDataSystem | NeighborStatData
    ) -> Iterator[tuple[np.ndarray, float, str]]:
        """Yield the maximum counts, minimum squared distance and path per batch."""
        for coord, atype, cell, set_path in iter_neighbor_stat_batches(data):
            minrr2, max_nnei = self._evaluate_batch(coord, atype, cell)
            yield np.max(max_nnei, axis=0), np.min(minrr2), set_path

    def get_stat(
        self, data: DeepmdDataSystem | NeighborStatData
    ) -> tuple[float, np.ndarray]:
        """Return the minimum distance in Å and maximum neighbor counts.

        The distance is capped at 10 Å, including for an isolated atom.
        Counts are per type unless all types are counted together.
        """
        min_distance_sq = 100.0
        max_nbor_size = np.zeros(1 if self.mixed_type else self.ntypes, dtype=int)
        for counts, distance_sq, path in self.iterator(data):
            if np.isinf(distance_sq):
                log.warning("No valid atom pairs in this batch from %s.", path)
            if distance_sq == 0.0:
                raise RuntimeError(
                    f"Found overlapping atoms in {path}. Check for duplicate positions."
                )
            min_distance_sq = min(min_distance_sq, distance_sq)
            max_nbor_size = np.maximum(counts, max_nbor_size)

        min_nbor_dist = math.sqrt(min_distance_sq)
        log.info(
            "Minimum neighbor distance %.6f Å (capped at 10 Å). "
            "Maximum neighbor counts %s within %.6f Å: %s.",
            min_nbor_dist,
            "across all types" if self.mixed_type else "per type",
            self.rcut,
            max_nbor_size,
        )
        return min_nbor_dist, max_nbor_size


class NeighborStat(NeighborStatDP):
    """Run neighbor statistics on the process device with adaptive batching."""

    def __init__(
        self,
        ntypes: int,
        rcut: float,
        mixed_type: bool = False,
    ) -> None:
        super().__init__(ntypes, rcut, mixed_type)
        self.device = default_device()
        self.auto_batch_size = AutoBatchSize(device=self.device)

    def _evaluate_batch(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.auto_batch_size.execute_all(
            self._execute, coord.shape[0], atype.shape[1], coord, atype, cell
        )

    def _execute(
        self,
        coord: np.ndarray,
        atype: np.ndarray,
        cell: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Execute the operation on the process device."""
        # Lattice reduction and periodic wrapping require float64 geometry to
        # avoid catastrophic cancellation under DP_INTERFACE_PREC=low.
        minrr2, max_nnei = self.op(
            host_tensor(coord, dtype=torch.float64, device=self.device),
            host_tensor(atype, dtype=torch.long, device=self.device),
            (
                host_tensor(cell, dtype=torch.float64, device=self.device)
                if cell is not None
                else None
            ),
        )
        minrr2 = minrr2.detach().cpu().numpy()
        max_nnei = max_nnei.detach().cpu().numpy()
        return minrr2, max_nnei
