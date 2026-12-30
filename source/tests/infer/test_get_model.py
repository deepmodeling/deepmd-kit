# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.infer.deep_eval import (
    DeepEval,
)

from .case import (
    get_cases,
)


def test_portable_model_identity() -> None:
    """Repeated access returns the loaded model with its original metadata."""
    case = get_cases()["se_e2_a"]
    with DeepEval(case.get_model(".dp")) as evaluator:
        model = evaluator.get_model()
        assert evaluator.get_model() is model
        assert model.get_type_map() == case.type_map
        assert model.get_rcut() == case.rcut
