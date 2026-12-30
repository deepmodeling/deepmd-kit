# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluation of a trained model against labelled data.

The machinery behind ``dp test``: a tester walks one system in chunks,
evaluates each chunk and combines the errors. The reader streams the sampled
frames in order, splitting chunks at changes in label availability.
:func:`build_tester` selects the tester of a model class; the command-line
entry point only discovers the systems and reports the run-level average.
"""

from typing import (
    Any,
)

from deepmd.infer.deep_density import (
    DeepDensity,
)
from deepmd.infer.deep_dipole import (
    DeepDipole,
)
from deepmd.infer.deep_dos import (
    DeepDOS,
)
from deepmd.infer.deep_polar import (
    DeepPolar,
)
from deepmd.infer.deep_population import (
    DeepPopulation,
)
from deepmd.infer.deep_pot import (
    DeepPot,
)
from deepmd.infer.deep_property import (
    DeepProperty,
)
from deepmd.infer.model_test.base import (
    ChunkContext,
    ModelTester,
    save_txt_file,
    test_chunk_atoms,
)
from deepmd.infer.model_test.density import (
    DensityTester,
)
from deepmd.infer.model_test.dos import (
    DosTester,
)
from deepmd.infer.model_test.ener import (
    EnerTester,
    SpinEnerTester,
)
from deepmd.infer.model_test.population import (
    PopulationTester,
)
from deepmd.infer.model_test.property import (
    PropertyTester,
)
from deepmd.infer.model_test.tensor import (
    DipoleTester,
    PolarTester,
    TensorTester,
)

__all__ = [
    "ChunkContext",
    "DensityTester",
    "DipoleTester",
    "DosTester",
    "EnerTester",
    "ModelTester",
    "PolarTester",
    "PopulationTester",
    "PropertyTester",
    "SpinEnerTester",
    "TensorTester",
    "build_tester",
    "save_txt_file",
    "test_chunk_atoms",
]


def build_tester(dp: Any, *, atomic: bool, symm_virial: bool = False) -> ModelTester:
    """Return the tester of the model class under test.

    Parameters
    ----------
    dp : Any
        The evaluator of the model under test.
    atomic : bool
        Whether per-atom quantities are computed.
    symm_virial : bool
        Compare symmetric virials and stresses for energy-type models.

    Returns
    -------
    ModelTester
        A tester able to evaluate one system of that model class.

    Raises
    ------
    RuntimeError
        If no tester covers the model class.
    """
    if isinstance(dp, DeepPot):
        tester = SpinEnerTester if dp.has_spin else EnerTester
        return tester(dp, atomic=atomic, symm_virial=symm_virial)
    if symm_virial:
        raise ValueError("--symm-virial requires an energy or spin-energy model")
    if isinstance(dp, DeepDOS):
        return DosTester(dp, atomic=atomic)
    if isinstance(dp, DeepDensity):
        return DensityTester(dp, atomic=atomic)
    if isinstance(dp, DeepPopulation):
        return PopulationTester(dp, atomic=atomic)
    if isinstance(dp, DeepProperty):
        return PropertyTester(dp, atomic=atomic)
    if isinstance(dp, DeepPolar):
        return PolarTester(dp, atomic=atomic)
    if isinstance(dp, DeepDipole):
        return DipoleTester(dp, atomic=atomic)
    raise RuntimeError(f"Testing is not supported for {type(dp).__name__}.")
