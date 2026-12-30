# SPDX-License-Identifier: LGPL-3.0-or-later
"""Public prediction interfaces for trained and deployed models."""

from deepmd.infer.api.electronic import (
    DeepDensity,
    DeepPopulation,
)
from deepmd.infer.api.energy import (
    DeepPot,
)
from deepmd.infer.api.evaluator import (
    DeepEval,
)
from deepmd.infer.api.reduced import (
    DeepDOS,
    DeepProperty,
)
from deepmd.infer.api.tensor import (
    DeepTensor,
)

DeepEval._evaluators = {
    "ener": DeepPot,
    "dos": DeepDOS,
    "dipole": DeepTensor,
    "polar": DeepTensor,
    "property": DeepProperty,
    "density": DeepDensity,
    "population": DeepPopulation,
}

__all__ = [
    "DeepDOS",
    "DeepDensity",
    "DeepEval",
    "DeepPopulation",
    "DeepPot",
    "DeepProperty",
    "DeepTensor",
]
