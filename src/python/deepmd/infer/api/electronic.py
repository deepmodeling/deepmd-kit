# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electron density on a grid and spin populations at atomic sites."""

import numpy as np

from deepmd.infer.api.evaluator import (
    DEFAULT_GRID_BATCH_SIZE,
    DeepEval,
)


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
        grid_batch_size: int | None = DEFAULT_GRID_BATCH_SIZE,
        *,
        charge_spin: np.ndarray | None = None,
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
            Maximum points per frame in one block, default 4096. Set to None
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
            grid_batch_size=grid_batch_size,
            charge_spin=charge_spin,
        )["density"]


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
        *,
        charge_spin: np.ndarray | None = None,
        spin: np.ndarray | None = None,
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
            charge_spin=charge_spin,
            spin=spin,
        )

        return (results["population"],)
