# SPDX-License-Identifier: LGPL-3.0-or-later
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
    >>> coords = np.array([[[1.0, 0.0, 0.0], [0.0, 0.0, 1.5], [1.0, 0.0, 3.0]]])
    >>> cells = (10 * np.eye(3)).reshape(1, 9)
    >>> with DeepPot("model.pt2") as dp:
    ...     elements = dp.get_type_map()
    ...     atom_types = [elements.index(symbol) for symbol in ("H", "O", "H")]
    ...     energy, forces, virial = dp.eval(coords, cells, atom_types)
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
        charge_spin: np.ndarray | None = None,
        spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the potential energy, forces and virial.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`deepmd.infer.DeepEval.predict`. Magnetic models require
        spin vectors with shape (nframes, natoms, 3). Use ``predict()``
        to select named outputs or omit the virial.

        Parameters
        ----------
        atomic : bool, optional
            Include the energy and virial contributions of each atom.
            Exported programs without atomic virials reject ``atomic=True``;
            use ``predict(..., output="atom_energy")`` to request per-atom
            energies alone.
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
            Per-atom energies in eV with shape (nframes, natoms, 1)
            when ``atomic=True``.
        atomic_virial
            Per-atom virials in eV with shape (nframes, natoms, 9)
            when ``atomic=True``.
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
            charge_spin=charge_spin,
            spin=spin,
        )
        keys = ("energy", "force", "virial")
        if atomic:
            keys += ("atom_energy", "atom_virial")
        if self.has_spin:
            keys += ("force_mag", "mask_mag")
        if hessian or self.has_hessian:
            keys += ("hessian",)
        return tuple(prediction[key] for key in keys)
