# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np

from deepmd.infer.api.evaluator import (
    DeepEval,
)


class DeepPot(DeepEval):
    """Potential energy and its physical derivatives.

    See :class:`deepmd.infer.DeepEval` for model formats and loading options.

    Examples
    --------
    >>> from deepmd.infer import DeepPot
    >>> import numpy as np
    >>> dp = DeepPot("model.pt2")
    >>> coord = np.array([[1, 0, 0], [0, 0, 1.5], [1, 0, 3]]).reshape([1, -1])
    >>> cell = np.diag(10 * np.ones(3)).reshape([1, -1])
    >>> atype = [1, 0, 1]
    >>> e, f, v = dp.eval(coord, cell, atype)

    where `e`, `f` and `v` are predicted energy, force and virial of the system, respectively.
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
        hessian: bool = False,
        **kwargs: Any,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the potential energy, forces and virial.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`deepmd.infer.DeepEval.predict`. Magnetic models require
        spin vectors with shape (nframes, natoms, 3).

        Parameters
        ----------
        atomic : bool, optional
            Include the energy and virial contributions of each atom.
        hessian : bool, optional
            Request the coordinate Hessian for this call. A model with a
            declared Hessian includes it for every call.

        Returns
        -------
        energy
            The energy in eV, with shape (nframes, 1).
        force
            The forces in eV/Å, with shape (nframes, natoms, 3).
        virial
            The virial in eV, with shape (nframes, 9).
        atomic_energy
            The atomic energy of the system, in shape (nframes, natoms, 1). Only returned
            when atomic is True.
        atomic_virial
            The atomic virial of the system, in shape (nframes, natoms, 9). Only returned
            when atomic is True.
        force_mag
            Negative energy gradient with respect to the moments, with
            shape (nframes, natoms, 3). Only returned by magnetic models.
        mask_mag
            Active magnetic sites with shape (nframes, natoms, 1).
            Only returned by magnetic models.
        hessian
            The energy Hessian in eV/Å², with shape
            (nframes, 3 * natoms, 3 * natoms). Both axes follow atom order
            with x, y, z per atom. When present, it follows all other outputs.
        """
        prediction = self.predict(
            coords,
            cells,
            atom_types,
            atomic=atomic,
            fparam=fparam,
            aparam=aparam,
            hessian=hessian,
            **kwargs,
        )
        keys = ("energy", "force", "virial")
        if atomic:
            keys += ("atom_energy", "atom_virial")
        if self.has_spin:
            keys += ("force_mag", "mask_mag")
        if hessian or self.has_hessian:
            keys += ("hessian",)
        return tuple(prediction[key] for key in keys)
