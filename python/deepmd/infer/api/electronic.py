# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electron density on a grid and spin populations at atomic sites."""

from typing import (
    Any,
)

import numpy as np

from deepmd.infer.api.evaluator import (
    DeepEval,
)
from deepmd.infer.graph.frames import (
    count_atoms_frames,
    standard_grid,
)

_DEFAULT_GRID_BATCH_SIZE = 4096


class DeepDensity(DeepEval):
    """Charge density at Cartesian grid points.

    See :class:`deepmd.infer.DeepEval` for model formats and loading options.
    """

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        grid: np.ndarray,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        grid_batch_size: int | None = _DEFAULT_GRID_BATCH_SIZE,
        **kwargs: Any,
    ) -> np.ndarray:
        """Evaluate the electron density in the order of the query points.

        Coordinates, cell vectors, species and frame parameters follow
        :meth:`deepmd.infer.DeepEval.predict`. Grid queries do not accept
        atomic parameters.

        Parameters
        ----------
        grid : np.ndarray
            Cartesian points in angstrom with shape (nframes, ngrid, 3).
            For a single frame the shape (ngrid, 3) is also accepted.
        grid_batch_size : int or None, optional
            Maximum number of points per call, default 4096. Set to None
            to evaluate the full grid at once.

        Returns
        -------
        np.ndarray
            Electron density with shape (nframes, ngrid).
        """
        return self.predict(
            coords,
            cells,
            atom_types,
            grid=grid,
            fparam=fparam,
            aparam=aparam,
            mixed_type=mixed_type,
            grid_batch_size=grid_batch_size,
            **kwargs,
        )["density"]

    def predict(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        *,
        grid: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        fparam: np.ndarray | None = None,
        mixed_type: bool = False,
        grid_batch_size: int | None = _DEFAULT_GRID_BATCH_SIZE,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        """Assemble density and any requested point mask in query order."""
        if aparam is not None:
            raise ValueError("Grid queries do not accept atomic parameters.")
        _, nframes = count_atoms_frames(np.asarray(coords), atom_types)
        grid = standard_grid(grid, nframes)
        assert grid is not None
        if grid_batch_size is None:
            grid_batch_size = grid.shape[1]
        if grid_batch_size <= 0:
            raise ValueError("grid_batch_size must be positive or None")

        chunks: dict[str, list[np.ndarray]] = {}
        for start in range(0, grid.shape[1], grid_batch_size):
            points = grid[:, start : start + grid_batch_size]
            result = super().predict(
                coords, cells, atom_types, fparam=fparam, grid=points, **kwargs
            )
            for key, value in result.items():
                chunks.setdefault(key, []).append(value)
        return {
            key: parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
            for key, parts in chunks.items()
        }


class DeepPopulation(DeepEval):
    """Spin-resolved electron populations at atomic sites.

    See :class:`deepmd.infer.DeepEval` for model formats and loading options.
    """

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        **kwargs: Any,
    ) -> tuple[np.ndarray, ...]:
        """Return spin-resolved populations for each atom.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`deepmd.infer.DeepEval.predict`. Populations retain the
        atom axis for either value of ``atomic``.

        Returns
        -------
        atomic_population : np.ndarray
            The only item in the result tuple has shape (nframes, natoms, 2).
            The last axis gives the alpha and beta spin populations in order.
        """
        results = self.predict(
            coords,
            cells,
            atom_types,
            atomic=atomic,
            fparam=fparam,
            aparam=aparam,
            **kwargs,
        )

        return (results["population"],)
