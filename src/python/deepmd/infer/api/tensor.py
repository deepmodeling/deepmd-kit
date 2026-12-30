# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.infer.api.evaluator import (
    DeepEval,
)


class DeepTensor(DeepEval):
    """Atomic and total dipole vectors and polarizability tensors.

    Dipoles have three Cartesian components. Polarizabilities have nine
    components in row-major order.

    See :class:`deepmd.infer.DeepEval` for model formats and loading options.
    """

    def eval(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: list[int] | np.ndarray,
        atomic: bool = True,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        *,
        charge_spin: np.ndarray | None = None,
        spin: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the tensor at each atom or for the entire frame.

        Coordinates, cell vectors, species and conditioning follow
        :meth:`deepmd.infer.DeepEval.predict`.

        Returns
        -------
        np.ndarray
            Atomic tensors with shape (nframes, natoms, nout) by default.
            Set ``atomic=False`` for the total with shape (nframes, nout).
        """
        atom, frame = self._readout
        name = atom if atomic else frame
        return self.predict(
            coords,
            cells,
            atom_types,
            atomic=atomic,
            fparam=fparam,
            aparam=aparam,
            output=name,
            charge_spin=charge_spin,
            spin=spin,
        )[name]

    def eval_full(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        atomic: bool = False,
        fparam: np.ndarray | None = None,
        aparam: np.ndarray | None = None,
        mixed_type: bool = False,
        *,
        charge_spin: np.ndarray | None = None,
        spin: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Return the global tensor and its force and virial components.

        The model must declare both coordinate and cell derivatives.
        Inputs follow :meth:`eval`. Set ``atomic=True`` to include the
        atomic tensor and atomic virial contributions. Use ``predict()``
        to select named outputs or omit the virial.

        Returns
        -------
        tensor : np.ndarray
            Total tensor with shape (nframes, nout).
        force : np.ndarray
            Negative coordinate derivative with shape (nframes, nout, natoms, 3).
        virial : np.ndarray
            Component-wise virial with shape (nframes, nout, 9).
        atom_tensor : np.ndarray
            Atomic tensor with shape (nframes, natoms, nout), if requested.
        atom_virial : np.ndarray
            Atomic virial with shape (nframes, nout, natoms, 9), if requested.
        """
        fields = self.available_outputs
        if "force" not in fields or "virial" not in fields:
            raise NotImplementedError(
                "This tensor model does not provide coordinate and cell derivatives. "
                "Use eval() to obtain the fitted tensor."
            )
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
        keys = (frame, "force", "virial")
        if atomic:
            keys += (atom, "atom_virial")
        return tuple(results[key] for key in keys)
