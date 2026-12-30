# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select the public evaluator for a fitted physical quantity."""

from deepmd.infer.deep_density import (
    DeepDensity,
)
from deepmd.infer.deep_dipole import (
    DeepDipole,
)
from deepmd.infer.deep_dos import (
    DeepDOS,
)
from deepmd.infer.deep_eval import (
    DeepEval,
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

_EVALUATORS = {
    "ener": DeepPot,
    "dos": DeepDOS,
    "dipole": DeepDipole,
    "polar": DeepPolar,
    "property": DeepProperty,
    "density": DeepDensity,
    "population": DeepPopulation,
}


def evaluator_type(output_kind: str) -> type[DeepEval]:
    """Return the wrapper for the model category, independent of field names."""
    if output_kind not in _EVALUATORS:
        raise RuntimeError(f"Unknown model output kind {output_kind!r}")
    return _EVALUATORS[output_kind]
