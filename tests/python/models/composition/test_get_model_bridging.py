# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 model construction with analytical bridging."""

import copy
from unittest.mock import (
    Mock,
)

import numpy as np
import pytest

from deepmd.config.factory import get_model as reference_model
from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.execution.bindings.factory import (
    get_model,
)

from ....cases.models.bridging import (
    ZBL_CONFIG,
)


def _dpa4_standard_config() -> dict:
    config = copy.deepcopy(ZBL_CONFIG)
    del config["type"]
    return config


def test_bridged_dpa4_forwards_preset() -> None:
    """The composition built from a bridged DPA4 config carries the preset."""
    data = _dpa4_standard_config()
    data["preset_out_bias"] = {"energy": {"Ni": 2.0}}
    model = get_model(data)
    assert model.atomic_model.preset_out_bias == {"energy": [[2.0], None]}


def _canonical_config() -> dict:
    """Specify the analytical child independently of the shorthand expansion."""
    base = _dpa4_standard_config()
    return {
        "type": "linear_ener",
        "weights": "sum",
        "type_map": base["type_map"],
        "models": [
            {
                "type": "dpa4",
                "descriptor": base["descriptor"],
                "fitting_net": base["fitting_net"],
            },
            {
                "type": "inner_potential",
                "mode": "ZBL",
                "truncation": 1.05,
                "clamp": 0.7,
            },
        ],
    }


def test_shorthand_matches_explicit_composition() -> None:
    """Both factories preserve all weights and the explicit short-range options."""
    config = _canonical_config()
    config["shared_dict"] = {}
    model = get_model(ZBL_CONFIG)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    learned, analytical = model.atomic_model.models
    assert learned.descriptor.contact_clamp.inner == 0.7
    assert analytical.potential.truncation == 1.05
    np.testing.assert_equal(get_model(config).serialize(), model.serialize())

    config["models"][0]["type"] = "standard"
    shorthand = reference_model(_dpa4_standard_config())
    explicit = reference_model(config)
    np.testing.assert_equal(explicit.serialize(), shorthand.serialize())
    coord = np.array([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]])
    atype = np.array([[0, 1]])
    np.testing.assert_array_equal(
        explicit(coord, atype)["energy"], shorthand(coord, atype)["energy"]
    )


@pytest.mark.parametrize("scheme", ["native:orbit", "native:exchange"])
def test_canonical_native_spin_composition(scheme: str) -> None:
    """A top-level native-spin section wraps the canonical composition."""
    from deepmd.execution.bindings.models import (
        NativeSpinEnergyModel,
    )

    cfg = _canonical_config()
    cfg["spin"] = {"scheme": scheme, "use_spin": [True, False]}
    model = get_model(cfg)
    assert isinstance(model, NativeSpinEnergyModel)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.spin_mode == scheme.split(":")[1]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("lora", {"rank": 2}),
        ("spin", {"scheme": "native", "use_spin": [True, False]}),
    ],
)
def test_rejects_composition_options_on_child(option: str, value: dict) -> None:
    """The composition owns spin and low-rank adaptation settings."""
    cfg = _canonical_config()
    cfg["models"][0][option] = value
    with pytest.raises(NotImplementedError, match=option):
        get_model(cfg)


def test_canonical_child_gets_dpa4_defaults() -> None:
    """A dpa4-family child may omit the descriptor/fitting `type` keys; the
    family builder fills them like a standalone `type: "dpa4"` model.
    """
    cfg = _canonical_config()
    del cfg["models"][0]["descriptor"]["type"]
    del cfg["models"][0]["fitting_net"]["type"]
    model = get_model(cfg)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.contact_clamp is not None


def test_bridge_uses_the_learned_neighborhood() -> None:
    """A full neighborhood and its inner potential need no training survey."""
    from deepmd.config.arguments.model import (
        model_args,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.execution.neighbor.statistics import (
        UpdateSel,
    )

    cfg = model_args().normalize_value(_canonical_config(), trim_pattern="_*")
    cfg["models"][0]["descriptor"]["sel"] = "auto"
    reader = Mock()
    selector = UpdateSel(reader, cfg["type_map"])
    assert BaseModel.update_sel(cfg, selector) == cfg
    reader.assert_not_called()
    assert selector.min_nbor_dist is None


def test_expanded_sugar_with_lora_raises() -> None:
    """The normalized default is valid while a nonempty adaptation must fail."""
    from deepmd.config.arguments.model import (
        model_args,
    )

    cfg = _dpa4_standard_config()
    cfg["type"] = "dpa4"
    cfg = model_args().normalize_value(cfg, trim_pattern="_*")
    assert cfg.get("lora") is None  # normalization default stays buildable
    get_model(copy.deepcopy(cfg))
    cfg["lora"] = {"rank": 2}
    with pytest.raises(NotImplementedError, match="lora"):
        get_model(cfg)


class TestInvalidComposition:
    """The shared model factory rejects inconsistent composition options."""

    def test_three_children(self) -> None:
        cfg = _canonical_config()
        cfg["models"].append({"type": "pairtab", "tab_file": "unused.txt"})
        with pytest.raises(ValueError, match="exactly one learned"):
            get_model(cfg)

    def test_two_inner_children_raise(self) -> None:
        cfg = _canonical_config()
        cfg["models"].append(dict(cfg["models"][1]))
        with pytest.raises(ValueError, match="at most one"):
            get_model(cfg)

    def test_inner_without_learned_sibling_raises(self) -> None:
        cfg = _canonical_config()
        cfg["models"] = [cfg["models"][1]]
        with pytest.raises(ValueError, match="exactly one learned"):
            get_model(cfg)

    def test_portable_fitting_cannot_be_replaced_by_family_defaults(self) -> None:
        cfg = _canonical_config()
        child = cfg["models"][0]
        child["fitting"] = child.pop("fitting_net")
        with pytest.raises(ValueError, match="fitting_net"):
            get_model(cfg)

    def test_mean_weights_with_inner_child_raise(self) -> None:
        """`weights: "mean"` would silently halve both energy terms."""
        cfg = _canonical_config()
        cfg["weights"] = "mean"
        with pytest.raises(ValueError, match="sum"):
            get_model(cfg)

    def test_nested_bridging_flag_on_child_raises(self) -> None:
        """A `bridging_method` flag on a linear child must not be dropped."""
        cfg = _canonical_config()
        cfg["models"] = [cfg["models"][0]]
        cfg["models"][0]["bridging_method"] = "ZBL"
        with pytest.raises(ValueError, match="sub-model"):
            get_model(cfg)

    def test_inner_child_with_descriptor_raises_cleanly(self) -> None:
        """A child carrying both `type: inner_potential` and a descriptor is
        a configuration error, not a KeyError.
        """
        cfg = _canonical_config()
        cfg["models"][1]["descriptor"] = {"type": "dpa4"}
        with pytest.raises(ValueError, match="must not carry"):
            get_model(cfg)

    def test_canonical_rejects_mismatched_learned_type_map(self) -> None:
        """A remapped learned-child type_map builds a model the graph
        route rejects on every forward; fail at construction instead.
        """
        cfg = _canonical_config()
        cfg["models"][0]["type_map"] = list(reversed(cfg["type_map"]))
        with pytest.raises(ValueError, match="type_map"):
            get_model(cfg)

    def test_canonical_conflicting_top_level_option_raises(self) -> None:
        """A learned-owned option set differently at both levels must
        fail loudly instead of one value silently winning.
        """
        cfg = _canonical_config()
        cfg["data_stat_protect"] = 0.123
        cfg["models"][0]["data_stat_protect"] = 0.456
        with pytest.raises(ValueError, match="data_stat_protect"):
            get_model(cfg)

    def test_nonempty_shared_dict_raises(self) -> None:
        cfg = _canonical_config()
        cfg["shared_dict"] = {"my_descriptor": "descriptor"}
        with pytest.raises(NotImplementedError, match="shared_dict"):
            get_model(cfg)

    def test_non_dpa4_learned_sibling_raises_cleanly(self) -> None:
        """Reject unsupported descriptors before injecting the contact clamp."""
        cfg = _canonical_config()
        cfg["models"][0]["descriptor"] = {
            "type": "se_e2_a",
            "rcut_smth": 3.5,
            "rcut": 4.0,
            "sel": [8, 8],
        }
        with pytest.raises(NotImplementedError, match="DPA4/SeZM"):
            get_model(cfg)
