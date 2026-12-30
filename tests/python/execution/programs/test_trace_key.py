# SPDX-License-Identifier: LGPL-3.0-or-later
"""Spin and reference conditions that distinguish traces of shared weights."""

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.programs.tracing import (
    model_structure_key,
)

from ....cases.models.dpa4 import (
    dpa4_model_config,
)
from ....cases.models.vacuum_reference import (
    CONFIG,
)


def test_trace_key_distinguishes_magnetic_types() -> None:
    """Native-spin branches with different magnetic types bake different masks."""
    models = []
    for element in ("O", "O", "H"):
        config = dpa4_model_config()
        config["spin"] = {"scheme": "native", "use_spin": [element]}
        model = get_model(config)
        if models:
            model.get_descriptor().share_params(
                models[0].get_descriptor(), 0, resume=True
            )
            model.get_fitting_net().share_params(
                models[0].get_fitting_net(), 0, resume=True
            )
        models.append(model)
    first, same, other = map(model_structure_key, models)
    assert first == same
    assert first != other


def test_trace_key_distinguishes_reference_conditions() -> None:
    def branch(moment: float = 1.0, multiplicity: int = 3) -> EnergyModel:
        state = {
            "value": -3.0,
            "spin": moment,
            "charge": 0,
            "multiplicity": multiplicity,
        }
        return get_model(
            {
                **CONFIG,
                "fitting_net": {**CONFIG["fitting_net"], "vacuum_ref": True},
                "preset_out_bias": {"energy": {"O": state, "H": 0.5}},
            }
        )

    first = branch()
    key = model_structure_key(first)
    for model, same in (
        (branch(), True),
        (branch(3.0), False),
        (branch(1.0, 1), False),
    ):
        model.atomic_model.descriptor = first.atomic_model.descriptor
        model.atomic_model.fitting_net = first.atomic_model.fitting_net
        assert (model_structure_key(model) == key) == same
