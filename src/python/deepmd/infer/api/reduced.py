# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitted quantities with a frame reduction and optional site contributions."""

import numpy as np

from deepmd.infer.api.evaluator import (
    DeepEval,
)


class _Reduced(DeepEval):
    """Read the fitted components on the frame and, optionally, the atom axis."""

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
        """Return the reduced quantity and optional site contributions.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`deepmd.infer.DeepEval.predict`. The fitted head determines
        the component count and how atomic contributions are reduced.

        Returns
        -------
        reduced : np.ndarray
            One vector per frame with shape (nframes, width).
        contributions : np.ndarray
            One vector per site with shape (nframes, natoms, width).
            Returned only when ``atomic=True``.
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
        atom, frame = self._readout
        if atomic:
            return results[frame], results[atom]
        return (results[frame],)


class DeepDOS(_Reduced):
    """Density of states summed over atoms, with one component per energy bin."""

    @property
    def numb_dos(self) -> int:
        """Number of bins in the predicted spectrum."""
        return self.get_numb_dos()


class DeepProperty(_Reduced):
    """Fitted property with a sum or mean over the selected atoms."""

    @property
    def task_dim(self) -> int:
        """Number of components of the fitted property."""
        return self.get_task_dim()
