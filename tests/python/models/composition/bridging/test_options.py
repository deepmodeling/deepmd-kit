# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 model construction with analytical bridging."""

import copy
from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.terms.linear import (
    LinearEnergyAtomicModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.bridging import (
    ZBL_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
    nio_model_config,
)
from tests.cases.model_inputs.dpa4c import _config as dpa4c_config


def _dpa4_standard_config() -> dict:
    config = copy.deepcopy(ZBL_CONFIG)
    del config["type"]
    return config


def test_bridged_dpa4_forwards_preset() -> None:
    """The composition built from a bridged DPA4 config carries the preset."""
    data = _dpa4_standard_config()
    data["preset_out_bias"] = {"energy": {"Ni": 2.0}}
    model = build(data)
    assert model.atomic_model.preset_out_bias == {"energy": [[2.0], None]}


def _canonical_config() -> dict:
    """Specify the analytical child independently of the shorthand expansion."""
    base = nio_model_config()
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
    """Shorthand preserves all weights and the explicit short-range options."""
    config = _canonical_config()
    config["shared_dict"] = {}
    model = build(ZBL_CONFIG)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    learned, analytical = model.atomic_model.models
    assert learned.descriptor.contact_clamp.inner == 0.7
    assert analytical.potential.truncation == 1.05
    np.testing.assert_equal(build(config).serialize(), model.serialize())

    config["models"][0]["type"] = "standard"
    shorthand = build(_dpa4_standard_config()).cpu().eval()
    explicit = build(config).cpu().eval()
    np.testing.assert_equal(explicit.serialize(), shorthand.serialize())
    coord = torch.tensor([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1]])
    torch.testing.assert_close(
        forward_graph(explicit, coord, atype),
        forward_graph(shorthand, coord, atype),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("scheme", ["native:orbit", "native:exchange"])
def test_canonical_native_spin_composition(scheme: str) -> None:
    """A top-level native-spin section wraps the canonical composition."""
    from deepmd.dpmodel.composition.evaluation.selection import (
        NativeSpinEnergyModel,
    )

    cfg = _canonical_config()
    cfg["spin"] = {"scheme": scheme, "use_spin": [True, False]}
    model = build(cfg)
    assert isinstance(model, NativeSpinEnergyModel)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.spin_mode == scheme.split(":")[1]


def test_rejects_spin_on_child() -> None:
    """The spin configuration applies to the entire composition."""
    cfg = _canonical_config()
    cfg["models"][0]["spin"] = {"scheme": "native", "use_spin": [True, False]}
    with pytest.raises(NotImplementedError, match="spin"):
        build(cfg)


def test_canonical_child_gets_dpa4_defaults() -> None:
    """A dpa4-family child may omit the descriptor/fitting `type` keys; the
    family builder fills them like a standalone `type: "dpa4"` model.
    """
    cfg = _canonical_config()
    del cfg["models"][0]["descriptor"]["type"]
    del cfg["models"][0]["fitting_net"]["type"]
    model = build(cfg)
    assert isinstance(model.atomic_model, LinearEnergyAtomicModel)
    assert model.atomic_model.models[0].descriptor.contact_clamp is not None


def test_bridge_uses_the_learned_neighborhood() -> None:
    """A full neighborhood and its inner potential need no training survey."""
    from deepmd.dpmodel.composition.evaluation.selection import (
        BaseModel,
    )
    from deepmd.dpmodel.options.model.composition import (
        model_args,
    )
    from deepmd.train.prepare.neighbors import DeviceUpdateSel as UpdateSel

    cfg = model_args().normalize_value(_canonical_config(), trim_pattern="_*")
    cfg["models"][0]["descriptor"]["sel"] = "auto"
    reader = Mock()
    selector = UpdateSel(reader, cfg["type_map"])
    assert BaseModel.resolve_selection(cfg, selector) == cfg
    reader.assert_not_called()
    assert selector.min_nbor_dist is None


class TestInvalidComposition:
    """Model construction rejects inconsistent composition options."""

    def test_three_children(self) -> None:
        cfg = _canonical_config()
        cfg["models"].append({"type": "pairtab", "tab_file": "unused.txt"})
        with pytest.raises(ValueError, match="exactly one learned"):
            build(cfg)

    def test_two_inner_children_raise(self) -> None:
        cfg = _canonical_config()
        cfg["models"].append(dict(cfg["models"][1]))
        with pytest.raises(ValueError, match="at most one"):
            build(cfg)

    def test_inner_without_learned_sibling_raises(self) -> None:
        cfg = _canonical_config()
        cfg["models"] = [cfg["models"][1]]
        with pytest.raises(ValueError, match="exactly one learned"):
            build(cfg)

    def test_portable_fitting_cannot_be_replaced_by_family_defaults(self) -> None:
        cfg = _canonical_config()
        child = cfg["models"][0]
        child["fitting"] = child.pop("fitting_net")
        with pytest.raises(ValueError, match="fitting_net"):
            build(cfg)

    def test_mean_weights_with_inner_child_raise(self) -> None:
        """`weights: "mean"` would silently halve both energy terms."""
        cfg = _canonical_config()
        cfg["weights"] = "mean"
        with pytest.raises(ValueError, match="sum"):
            build(cfg)

    def test_nested_bridging_flag_on_child_raises(self) -> None:
        """A `bridging_method` flag on a linear child must not be dropped."""
        cfg = _canonical_config()
        cfg["models"] = [cfg["models"][0]]
        cfg["models"][0]["bridging_method"] = "ZBL"
        with pytest.raises(ValueError, match="sub-model"):
            build(cfg)

    def test_inner_child_with_descriptor_raises_cleanly(self) -> None:
        """A child carrying both `type: inner_potential` and a descriptor is
        a configuration error, not a KeyError.
        """
        cfg = _canonical_config()
        cfg["models"][1]["descriptor"] = {"type": "dpa4"}
        with pytest.raises(ValueError, match="must not carry"):
            build(cfg)

    def test_canonical_rejects_mismatched_learned_type_map(self) -> None:
        """A remapped learned-child type_map builds a model the graph
        route rejects on every forward; fail at construction instead.
        """
        cfg = _canonical_config()
        cfg["models"][0]["type_map"] = list(reversed(cfg["type_map"]))
        with pytest.raises(ValueError, match="type_map"):
            build(cfg)

    def test_canonical_conflicting_top_level_option_raises(self) -> None:
        """A learned-owned option set differently at both levels must
        fail loudly instead of one value silently winning.
        """
        cfg = _canonical_config()
        cfg["data_stat_protect"] = 0.123
        cfg["models"][0]["data_stat_protect"] = 0.456
        with pytest.raises(ValueError, match="data_stat_protect"):
            build(cfg)

    def test_nonempty_shared_dict_raises(self) -> None:
        cfg = _canonical_config()
        cfg["shared_dict"] = {"my_descriptor": "descriptor"}
        with pytest.raises(NotImplementedError, match="shared_dict"):
            build(cfg)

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
            build(cfg)


@pytest.mark.parametrize("family", ["dpa4", "dpa4c"])
def test_renamed_property_head_bridging(tmp_path: Path, family: str) -> None:
    """Bridging follows the fitting class's output_kind, not its registered name."""
    from deepmd.dpmodel.assembly.tasks import (
        TaskModels,
    )
    from deepmd.dpmodel.fitting.heads.property import (
        PropertyFittingNet as DPPropertyFittingNet,
    )
    from deepmd.dpmodel.fitting.projection.readout import BaseFitting as DPBaseFitting
    from deepmd.train.prepare.finetune import (
        prepare_finetune_layout,
        transfer_finetune_weights,
    )
    from deepmd.train.prepare.inheritance import (
        get_finetune_rules,
        validate_initialization,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

    if family == "dpa4":
        base = copy.deepcopy(ZBL_CONFIG)
    else:
        base = {
            **copy.deepcopy(dpa4c_config()),
            "type_map": ["Ni", "O"],
            "bridging_method": "ZBL",
            "bridging_truncation": 1.05,
            "bridging_clamp": 0.7,
        }
    head = {
        "type": "custom_bandgap",
        "property_name": "gap",
        "neuron": [8],
        "precision": "float64",
        "seed": 11,
    }
    # 0.4 and 1.2 A lie below the Ni-Ni freeze radius (0.7 * 2.2 A) while 1.2 A
    # exceeds the O-O freeze radius (0.7 * 1.26 A) and 2.5 A exceeds both edges.
    coord = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    atype = torch.zeros((3, 2), dtype=torch.int64)

    with patch.dict(DPBaseFitting._plugins, {"custom_bandgap": DPPropertyFittingNet}):
        custom_cfg = {**copy.deepcopy(base), "fitting_net": copy.deepcopy(head)}
        builtin_cfg = {
            **copy.deepcopy(base),
            "fitting_net": {**head, "type": "property"},
        }

        custom = build(copy.deepcopy(custom_cfg)).cpu().eval()
        np.testing.assert_equal(
            custom.serialize(),
            build(copy.deepcopy(builtin_cfg)).cpu().eval().serialize(),
        )

        # Activate zero-initialized residuals so separation changes affect the readout.
        record = jitter_zero_arrays(custom.serialize(), np.random.default_rng(13))
        model = type(custom).deserialize(record).cpu().eval()
        output = forward_graph(model, coord, atype)
        assert "energy" not in output
        gap = output["gap"]
        torch.testing.assert_close(gap[0], gap[1], rtol=1e-12, atol=1e-12)
        assert (gap[1, 0] - gap[2, 0]).abs() > 1e-3

        # Element-row validation and fine-tuning preserve the bridged property layout.
        ckpt_path = tmp_path / f"{family}_gap.pt"
        torch.save(
            {"model": TaskModels(model, copy.deepcopy(custom_cfg)).state_dict()},
            ckpt_path,
        )
        init_source = TrainingSource.load(init_model=str(ckpt_path))
        explicit = {
            k: v
            for k, v in copy.deepcopy(custom_cfg).items()
            if not k.startswith("bridging_")
        }
        explicit["descriptor"]["contact_clamp"] = 0.7
        validate_initialization(init_source, explicit)
        swapped = copy.deepcopy(explicit)
        swapped["descriptor"]["type_map"] = ["O", "Ni"]
        with pytest.raises(ValueError, match=r"descriptor\.type_map"):
            validate_initialization(init_source, swapped)

        ft_source = TrainingSource.load(finetune_model=str(ckpt_path))
        reordered = {**copy.deepcopy(custom_cfg), "type_map": ["O", "Ni"]}
        updated, rules = get_finetune_rules(
            ft_source, reordered, change_model_params=True
        )
        tuned = build(copy.deepcopy(updated)).cpu().eval()
        prepare_finetune_layout(ft_source, tuned, rules["Default"])
        transfer_finetune_weights(ft_source, tuned, updated, rules["Default"])
        torch.testing.assert_close(
            forward_graph(tuned, coord, 1 - atype)["gap"], gap, rtol=1e-12, atol=1e-12
        )
        assert not torch.allclose(forward_graph(tuned, coord, atype)["gap"], gap)


def test_linear_child_vacuum_reference() -> None:
    """A DPA4 term needs both its descriptor and head to use its own preset."""
    child = nio_model_config()
    child["preset_out_bias"] = {"energy": {"Ni": 2.0}}
    fitting = child["fitting_net"]
    fitting["vacuum_ref"] = True
    config = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "models": [
            child,
            {**child, "fitting_net": {**fitting, "type": "ener"}},
            {**child, "descriptor": dpa4c_config()["descriptor"]},
        ],
    }
    terms = build(config).atomic_model.models
    assert [term.fitting_net.vacuum_ref for term in terms] == [True, False, False]

    # Dropping the only assigned element leaves the subtraction active.
    model = build(child).cpu().eval()
    x = torch.zeros((1, 1, 3), dtype=torch.float64)
    oxygen = model.get_type_map().index("O")
    reference = forward_graph(model, x, torch.tensor([[oxygen]]))["energy"]
    bias = model.get_out_bias()[0, oxygen, 0]
    torch.testing.assert_close(reference.squeeze(), bias, rtol=1e-12, atol=1e-12)
    model.change_type_map(["O"])
    restored = type(model).deserialize(model.serialize()).cpu().eval()
    for candidate in (model, restored):
        torch.testing.assert_close(
            forward_graph(candidate, x, torch.tensor([[0]]))["energy"],
            reference,
            rtol=1e-12,
            atol=1e-12,
        )


def test_standard_dpa4_default_ener_in_compositions() -> None:
    """Standard models with a DPA4 descriptor keep ener fitting while type='dpa4' uses dpa4_ener."""
    from deepmd.dpmodel.options.model.composition import (
        model_args,
    )

    fit = {"neuron": [8], "precision": "float64", "seed": 7}
    shorthand = {**_dpa4_standard_config(), "fitting_net": copy.deepcopy(fit)}
    standalone = {k: v for k, v in shorthand.items() if not k.startswith("bridging_")}
    explicit = _canonical_config()
    del explicit["models"][0]["type"]
    explicit["models"][0]["fitting_net"] = copy.deepcopy(fit)
    linear_only = {
        **copy.deepcopy(explicit),
        "models": [copy.deepcopy(explicit["models"][0])],
    }

    assert build(standalone).serialize()["fitting"]["type"] == "ener"
    shorthand_model = build(copy.deepcopy(shorthand)).cpu().eval()
    explicit_model = build(copy.deepcopy(explicit)).cpu().eval()
    assert shorthand_model.serialize()["models"][0]["fitting"]["type"] == "ener"
    assert build(linear_only).serialize()["models"][0]["fitting"]["type"] == "ener"
    np.testing.assert_equal(explicit_model.serialize(), shorthand_model.serialize())
    for cfg in (shorthand, explicit):
        normalized = model_args().normalize_value(copy.deepcopy(cfg), trim_pattern="_*")
        assert build(normalized).serialize()["models"][0]["fitting"]["type"] == "ener"

    coord = torch.tensor([[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]]], dtype=torch.float64)
    atype = torch.tensor([[0, 1]])
    torch.testing.assert_close(
        forward_graph(shorthand_model, coord, atype),
        forward_graph(explicit_model, coord, atype),
        rtol=1e-12,
        atol=1e-12,
    )

    # Explicit type='dpa4' still defaults to dpa4_ener and rejects ener in compositions.
    dpa4_linear = _canonical_config()
    dpa4_linear["models"] = [
        {**dpa4_linear["models"][0], "fitting_net": copy.deepcopy(fit)}
    ]
    assert build(dpa4_linear).serialize()["models"][0]["fitting"]["type"] == "sezm_ener"

    dpa4_ener = {
        **copy.deepcopy(standalone),
        "type": "dpa4",
        "fitting_net": {"type": "ener"},
    }
    inner = _canonical_config()["models"][1]
    for invalid in (
        dpa4_ener,
        {**copy.deepcopy(shorthand), "type": "dpa4", "fitting_net": {"type": "ener"}},
        {**_canonical_config(), "models": [dpa4_ener, inner]},
        {**_canonical_config(), "models": [dpa4_ener]},
    ):
        with pytest.raises(ValueError, match="'dpa4_ener' or 'property'"):
            build(copy.deepcopy(invalid))

    # Non-property, non-energy heads and non-DPA4 property bridges remain rejected.
    with pytest.raises(ValueError, match="energy or property fitting"):
        build(
            {**copy.deepcopy(shorthand), "fitting_net": {"type": "dos", "numb_dos": 2}}
        )
    with pytest.raises(NotImplementedError, match="DPA4/SeZM"):
        build(
            {
                "type_map": ["Ni", "O"],
                "descriptor": {
                    "type": "se_e2_a",
                    "rcut": 4.0,
                    "rcut_smth": 3.5,
                    "sel": [8, 8],
                },
                "fitting_net": {"type": "property", "property_name": "gap"},
                "bridging_method": "ZBL",
            }
        )
