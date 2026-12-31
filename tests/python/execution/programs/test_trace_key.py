# SPDX-License-Identifier: LGPL-3.0-or-later
"""Static operations that distinguish traces of shared weights."""

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.layers.network import (
    NativeLayer,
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
from ....cases.training.config import (
    water_model,
)


def _share_weights(model: EnergyModel, base: EnergyModel) -> None:
    model.get_descriptor().share_params(base.get_descriptor(), 0, resume=True)
    model.get_fitting_net().share_params(base.get_fitting_net(), 0, resume=True)


def test_trace_key_distinguishes_descriptor_operations() -> None:
    """Shared weights can enter distinct environment or activation formulas."""
    base = get_model(water_model())
    key = model_structure_key(base)
    for protection in (0.0, 0.25):
        config = water_model()
        config["descriptor"]["env_protection"] = protection
        model = get_model(config)
        _share_weights(model, base)
        assert (model_structure_key(model) == key) == (protection == 0.0)

    for component in (base.get_descriptor(), base.get_fitting_net()):
        layer = next(m for m in component.modules() if isinstance(m, NativeLayer))
        previous = layer.activation_function
        layer.activation_function = "silu"
        assert model_structure_key(base) != key
        layer.activation_function = previous


def test_trace_key_preserves_hybrid_parameter_positions() -> None:
    """The third block can repeat either of the first two parameter sets."""
    config = water_model()
    config["descriptor"] = {"type": "hybrid", "list": [config["descriptor"]] * 3}
    model = get_model(config)
    first, second, last = model.get_descriptor().iter_leaf_descriptors()
    last.share_params(first, 0, resume=True)
    key = model_structure_key(model)
    last.share_params(second, 0, resume=True)
    assert model_structure_key(model) != key


def test_trace_key_distinguishes_magnetic_types() -> None:
    """Native-spin branches with different magnetic types bake different masks."""
    models = []
    for element in ("O", "O", "H"):
        config = dpa4_model_config()
        config["spin"] = {"scheme": "native", "use_spin": [element]}
        model = get_model(config)
        if models:
            _share_weights(model, models[0])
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
