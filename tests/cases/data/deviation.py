# SPDX-License-Identifier: LGPL-3.0-or-later
"""Population statistics of independent model predictions in metal units."""

import numpy as np


def vector_deviation(values: np.ndarray, *, relative: bool = False) -> np.ndarray:
    """Return the norm of the component standard deviations for each atom."""
    deviation = np.linalg.norm(values.std(axis=0), axis=1)
    if relative:
        deviation /= np.linalg.norm(values.mean(axis=0), axis=1) + 1.0
    return deviation


def deviation_statistics(
    forces: np.ndarray, virials: np.ndarray, *, mode: str = "absolute"
) -> tuple[np.ndarray, np.ndarray]:
    """Return the virial norm, force statistics and the individual force deviations.

    Forces have shape (models, atoms, 3) and total virials have shape (models, 9).
    Virial deviations are normalized by the number of atoms.
    """
    force = vector_deviation(forces, relative=mode == "relative")
    per_atom = virials / forces.shape[1]
    # Frobenius norm of the population standard deviations over all nine
    # components. The relative denominator uses the mean tensor's norm.
    virial = np.linalg.norm(per_atom.std(axis=0))
    if mode == "relative_v":
        virial /= np.linalg.norm(per_atom.mean(axis=0)) + 1.0
    statistics = np.array([virial, force.max(), force.min(), force.mean()])
    return statistics, force
