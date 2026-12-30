# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from copy import (
    deepcopy,
)

import pytest

from deepmd.train import (
    inheritance,
)


def _model_config(
    type_map: list[str],
    *,
    descriptor_sel: list[int] | None = None,
    fitting_neuron: list[int] | None = None,
    trainable: bool = True,
) -> dict:
    return {
        "type_map": type_map,
        "descriptor": {
            "type": "se_e2_a",
            "sel": descriptor_sel or [1 for _ in type_map],
            "trainable": trainable,
        },
        "fitting_net": {
            "neuron": fitting_neuron or [4],
            "trainable": trainable,
        },
    }


def _native_spin_model_config(
    type_map: list[str], use_spin: list[bool | int | str]
) -> dict:
    config = _model_config(type_map)
    config["spin"] = {"scheme": "native", "use_spin": use_spin}
    return config


def test_descriptor_normalization_uses_descriptor_type_count():
    assert inheritance._infer_synthetic_type_count({"sel": [16, 24, 32]}) == 3
    assert inheritance._infer_synthetic_type_count({"exclude_types": [[0, 3]]}) == 4


def test_descriptor_normalization_keeps_the_elements_a_descriptor_names(caplog):
    assert inheritance._infer_synthetic_type_map({"sel": [16, 24, 32]}) == [
        "Type0",
        "Type1",
        "Type2",
    ]
    merged = {"type": "dpa4", "moe": {"n_experts": 0, "element": ["O", "H", "C"]}}
    assert inheritance._infer_synthetic_type_map(merged) == ["O", "H", "C"]
    # The implicit defaults of the plain descriptor are no difference.
    with caplog.at_level(logging.WARNING):
        inheritance.warn_configuration_mismatch_during_finetune(
            {"type": "dpa4", "moe": {"n_experts": 0, "element": ["O", "H", "C"]}},
            merged,
        )
    assert not caplog.text
    normalized = inheritance._normalize_descriptor_for_compare(merged)
    assert normalized["moe"]["element"] == ["O", "H", "C"]
    assert "n_blocks" in normalized


def test_descriptor_config_warning_reports_nested_difference(monkeypatch, caplog):
    monkeypatch.setattr(
        inheritance,
        "_normalize_descriptor_for_compare",
        lambda descriptor: descriptor,
    )

    input_descriptor = {
        "type": "dpa3",
        "repflow": {"nlayers": 6, "rcut": 6.0},
        "trainable": False,
    }
    pretrained_descriptor = {
        "type": "dpa3",
        "repflow": {"nlayers": 16, "rcut": 6.0},
        "trainable": True,
    }

    with caplog.at_level(logging.WARNING):
        inheritance.warn_configuration_mismatch_during_finetune(
            input_descriptor,
            pretrained_descriptor,
        )

    assert "repflow.nlayers" in caplog.text
    assert "input=6, pretrained=16" in caplog.text
    assert "trainable" not in caplog.text


def test_descriptor_config_warning_skips_default_only_difference(caplog):
    with caplog.at_level(logging.WARNING):
        inheritance.warn_descriptor_config_differences(
            {"type": "se_e2_a", "sel": [16, 16], "rcut": 6.0},
            {
                "type": "se_e2_a",
                "sel": [16, 16],
                "rcut": 6.0,
                "activation_function": "tanh",
            },
        )

    assert caplog.text == ""


def test_finetune_warnings_distinguish_runtime_options_and_exclusions(caplog):
    pretrained = _model_config(["O", "H"])
    target = _model_config(["H", "O"])
    pretrained["descriptor"] = {
        "type": "dpa4",
        "use_amp": True,
        "seed": 42,
        "exclude_types": [[0, 0]],
    }
    target["descriptor"] = {"type": "dpa4", "use_amp": False, "seed": None}

    with caplog.at_level(logging.WARNING):
        normal, rules = inheritance.FinetuneRuleBuilder(
            pretrained, target, change_model_params=False
        ).build()
        rules["Default"].warn_config_mismatch(normal, pretrained)
        assert "exclude_types: input=[], pretrained=[[1, 1]]" in caplog.text
        assert "seed:" not in caplog.text
        assert "use_amp:" not in caplog.text
        caplog.clear()
        normal["descriptor"]["exclude_types"] = [[1, 1]]
        rules["Default"].warn_config_mismatch(normal, pretrained)
        assert not caplog.text

        copied, rules = inheritance.FinetuneRuleBuilder(
            pretrained, target, change_model_params=True
        ).build()
        rules["Default"].warn_config_mismatch(copied, pretrained)

    assert normal["descriptor"]["use_amp"] is False
    assert normal["descriptor"]["seed"] is None
    assert copied["descriptor"]["use_amp"] is True
    assert copied["descriptor"]["seed"] == 42
    assert copied["descriptor"]["exclude_types"] == [[1, 1]]
    assert "exclude_types" not in caplog.text
    assert "use_amp: False -> True" in caplog.text
    assert "seed: None -> 42" in caplog.text


def test_finetune_hybrid_warning_distinguishes_runtime_and_cutoff(caplog):
    target = {
        "type": "hybrid",
        "list": [{"type": "se_e2_a", "sel": [8, 8], "rcut": 6.0, "seed": None}],
    }
    pretrained = deepcopy(target)
    pretrained["list"][0]["seed"] = 42
    pretrained["list"][0]["exclude_types"] = [[0, 1]]
    target["list"][0]["exclude_types"] = [[1, 0]]

    first = _model_config(["O", "H"])
    source = {"type": "linear_ener", "models": [first, {"descriptor": pretrained}]}
    dest = {"type": "linear_ener", "models": [first, {"descriptor": target}]}
    rule = inheritance.FinetuneRuleItem(["O", "H"], ["O", "H"])
    with caplog.at_level(logging.WARNING):
        rule.warn_config_mismatch(dest, source)
        assert not caplog.text
        pretrained["list"][0]["rcut"] = 7.0
        target["list"][0]["exclude_types"] = []
        rule.warn_config_mismatch(dest, source)

    path = "models[1].descriptor.list[0]"
    assert f"{path}.exclude_types: input=[], pretrained=[[0, 1]]" in caplog.text
    assert f"{path}.rcut: input=6.0, pretrained=7.0" in caplog.text
    assert "seed:" not in caplog.text


def test_descriptor_config_warning_falls_back_to_raw_if_normalization_fails(
    monkeypatch, caplog
):
    input_descriptor = {"type": "dpa3", "repflow": {"nlayers": 6}}
    pretrained_descriptor = {"type": "dpa3", "repflow": {"nlayers": 16}}

    def normalize_one_side_then_fail(descriptor):
        if descriptor is pretrained_descriptor:
            raise ValueError("legacy schema")
        return {**descriptor, "implicit_default": True}

    monkeypatch.setattr(
        inheritance,
        "_normalize_descriptor_for_compare",
        normalize_one_side_then_fail,
    )

    with caplog.at_level(logging.WARNING):
        inheritance.warn_configuration_mismatch_during_finetune(
            input_descriptor,
            pretrained_descriptor,
        )

    assert "repflow.nlayers" in caplog.text
    assert "implicit_default" not in caplog.text


def test_descriptor_config_warning_distinguishes_none_from_missing(monkeypatch, caplog):
    monkeypatch.setattr(
        inheritance,
        "_normalize_descriptor_for_compare",
        lambda descriptor: descriptor,
    )

    with caplog.at_level(logging.WARNING):
        inheritance.warn_configuration_mismatch_during_finetune(
            {"type": "dpa3", "input_none": None},
            {"type": "dpa3", "pretrained_none": None},
        )

    assert "input_none: input=None, pretrained=(missing)" in caplog.text
    assert "pretrained_none: input=(missing), pretrained=None" in caplog.text


def test_finetune_rule_builder_updates_single_task_config_preserving_trainable(caplog):
    pretrained = _model_config(["O", "H"], descriptor_sel=[8, 16], fitting_neuron=[32])
    target = _model_config(
        ["O", "H", "B"],
        descriptor_sel=[1, 1, 1],
        fitting_neuron=[2],
        trainable=False,
    )
    pretrained["descriptor"]["exclude_types"] = [[0, 0]]
    pretrained["fitting_net"]["atom_ener"] = [1.5, None]
    target["descriptor"]["exclude_types"] = []

    updated, links = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    rule = links["Default"]
    rule.warn_config_mismatch(updated, pretrained)
    assert "exclude_types" not in caplog.text
    assert updated["descriptor"]["sel"] == [8, 16]
    assert updated["descriptor"]["trainable"] is False
    assert updated["descriptor"]["exclude_types"] == []
    assert updated["fitting_net"]["neuron"] == [32]
    assert updated["fitting_net"]["atom_ener"] == [1.5, None, None]
    assert updated["fitting_net"]["trainable"] is False
    assert rule.get_finetune_tmap() == ["O", "H", "B"]
    assert rule.get_pretrained_tmap() == ["O", "H"]
    assert rule.get_has_new_type()


def test_finetune_keeps_the_shared_zero_descriptor_reference() -> None:
    source = _model_config(["O", "H", "B"])
    source["fitting_net"]["atom_ener"] = [None, 0.0, None]
    target = _model_config(["H", "O"])
    for model in (source, target):
        model["descriptor"] = {"type": "dpa1", "sel": 8}

    def inherited() -> list[float | None]:
        config, _ = inheritance.FinetuneRuleBuilder(source, target).build()
        return config["fitting_net"]["atom_ener"]

    assert inherited() == [0.0, None]
    target["type_map"] = ["B", "O"]
    with pytest.raises(ValueError, match=r"atom_ener.*zero descriptor"):
        inherited()
    # A copied source list still has the source length and order.
    target["fitting_net"]["atom_ener"] = source["fitting_net"]["atom_ener"]
    with pytest.raises(ValueError, match=r"atom_ener.*zero descriptor"):
        inherited()
    for override in ([], None, [None, None], [None, -2.0]):
        target["fitting_net"]["atom_ener"] = override
        assert inherited() == (override or [])
    target["fitting_net"]["atom_ener"] = [-1.0]
    with pytest.raises(ValueError, match="one entry per target type"):
        inherited()


def test_finetune_rule_builder_carries_long_range_preserving_trainable():
    long_range = {"type": "latent_charge", "kernel": {"type": "les", "alpha": 0.7}}
    pretrained = _model_config(["O", "H"])
    pretrained["long_range"] = deepcopy(long_range)
    target = _model_config(["O", "H"], trainable=False)
    target["long_range"] = {
        "type": "latent_charge",
        "charge_net": {"trainable": False},
        "kernel": {"type": "les", "alpha": 2.0, "trainable": False},
    }

    updated, _ = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    assert updated["long_range"]["kernel"]["alpha"] == 0.7
    assert updated["long_range"]["kernel"]["trainable"] is False
    assert updated["long_range"]["charge_net"]["trainable"] is False


def test_finetune_rule_builder_random_fitting_keeps_target_fitting_net():
    pretrained = _model_config(["O", "H"], descriptor_sel=[8, 16], fitting_neuron=[32])
    target = _model_config(["O", "H"], descriptor_sel=[1, 1], fitting_neuron=[2])

    updated, links = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        model_branch="RANDOM",
        change_model_params=True,
    ).build()

    assert updated["descriptor"]["sel"] == [8, 16]
    assert updated["fitting_net"]["neuron"] == [2]
    assert links["Default"].get_random_fitting()


@pytest.mark.parametrize("change_model_params", [False, True])
@pytest.mark.parametrize(
    ("target_default", "expected"), [(None, [1.0, 2.0]), ([0.0, 1.0], [0.0, 1.0])]
)
def test_finetune_rule_builder_inherits_unset_default_chg_spin(
    target_default: list[float] | None,
    expected: list[float],
    change_model_params: bool,
) -> None:
    pretrained = _model_config(["O", "H"])
    pretrained["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    target = _model_config(["O", "H"])
    target["descriptor"]["add_chg_spin_ebd"] = True
    if target_default is not None:
        target["descriptor"]["default_chg_spin"] = target_default

    updated, _ = inheritance.FinetuneRuleBuilder(
        pretrained, target, change_model_params=change_model_params
    ).build()

    assert updated["descriptor"]["default_chg_spin"] == expected


def test_finetune_rule_builder_keeps_default_chg_spin_off_unconditioned_targets() -> (
    None
):
    pretrained = _model_config(["O", "H"])
    pretrained["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    target = _model_config(["O", "H"])

    updated, _ = inheritance.FinetuneRuleBuilder(
        pretrained, target, change_model_params=False
    ).build()

    assert "default_chg_spin" not in updated["descriptor"]


def test_finetune_rule_builder_names_single_task_pretrained_by_task() -> None:
    pretrained = _model_config(["O", "H"])
    pretrained["task"] = "omat24"
    target = {
        "model_dict": {
            "omat24": _model_config(["O", "H"]),
            "omol25": {**_model_config(["O", "H"]), "finetune_head": "omat24"},
            "matpes": _model_config(["O", "H"]),
        }
    }

    _, links = inheritance.FinetuneRuleBuilder(
        pretrained, target, change_model_params=False
    ).build()

    assert links["omat24"].get_resuming()
    assert not links["omol25"].get_resuming()
    assert not links["omol25"].get_random_fitting()
    assert links["matpes"].get_random_fitting()
    assert {link.get_model_branch() for link in links.values()} == {"Default"}


def test_finetune_rule_builder_rejects_unknown_pretrained_task() -> None:
    pretrained = _model_config(["O", "H"])
    pretrained["task"] = "omat24"
    branch = {**_model_config(["O", "H"]), "finetune_head": "matpes"}
    target = {"model_dict": {"omol25": branch}}

    with pytest.raises(ValueError, match="matpes"):
        inheritance.FinetuneRuleBuilder(
            pretrained, target, change_model_params=False
        ).build()


def test_finetune_rule_builder_rejects_unknown_branch_from_single_task():
    try:
        inheritance.FinetuneRuleBuilder(
            _model_config(["O", "H"]),
            _model_config(["O", "H"], descriptor_sel=[1, 1]),
            model_branch="typo",
        ).build()
    except ValueError as exc:
        assert "Single-task pretrained models" in str(exc)
        assert "typo" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_finetune_rule_builder_handles_multitask_resume_branch_and_random():
    pretrained = {
        "model_dict": {
            "task_a": _model_config(["O", "H"], descriptor_sel=[8, 16]),
            "task_b": _model_config(["O", "H"], descriptor_sel=[4, 4]),
        }
    }
    target = {
        "model_dict": {
            "task_a": _model_config(["O", "H"], descriptor_sel=[1, 1]),
            "task_c": {
                **_model_config(["O", "H"], descriptor_sel=[1, 1]),
                "finetune_head": "task_b",
            },
            "task_d": _model_config(
                ["O", "H"], descriptor_sel=[1, 1], fitting_neuron=[7]
            ),
        }
    }

    updated, links = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    assert links["task_a"].get_resuming()
    assert links["task_a"].get_model_branch() == "task_a"
    assert not links["task_c"].get_resuming()
    assert links["task_c"].get_model_branch() == "task_b"
    assert not links["task_c"].get_random_fitting()
    assert links["task_d"].get_model_branch() == "task_a"
    assert links["task_d"].get_random_fitting()
    assert updated["model_dict"]["task_c"]["descriptor"]["sel"] == [4, 4]
    assert updated["model_dict"]["task_d"]["descriptor"]["sel"] == [8, 16]
    assert updated["model_dict"]["task_d"]["fitting_net"]["neuron"] == [7]


def test_finetune_rule_builder_accepts_multitask_finetune_head_alias():
    pretrained = {
        "model_dict": {
            "task_a": _model_config(["O", "H"], descriptor_sel=[8, 16]),
            "task_b": {
                **_model_config(["O", "H"], descriptor_sel=[4, 4]),
                "model_branch_alias": ["alias_b"],
            },
        }
    }
    target = {
        "model_dict": {
            "task_c": {
                **_model_config(["O", "H"], descriptor_sel=[1, 1]),
                "finetune_head": "alias_b",
            },
        }
    }

    updated, links = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    assert links["task_c"].get_model_branch() == "task_b"
    assert updated["model_dict"]["task_c"]["descriptor"]["sel"] == [4, 4]


def test_finetune_rule_builder_does_not_mutate_input_config():
    target = _model_config(["O", "H"], descriptor_sel=[1, 1], fitting_neuron=[2])
    target_before = deepcopy(target)

    inheritance.FinetuneRuleBuilder(
        _model_config(["O", "H"], descriptor_sel=[8, 16], fitting_neuron=[32]),
        target,
        change_model_params=True,
    ).build()

    assert target == target_before


def test_finetune_rule_builder_rejects_multitask_cli_branch():
    pretrained = {"model_dict": {"task_a": _model_config(["O", "H"])}}
    target = {"model_dict": {"task_a": _model_config(["O", "H"])}}

    try:
        inheritance.FinetuneRuleBuilder(
            pretrained,
            target,
            model_branch="task_a",
        ).build()
    except ValueError as exc:
        assert "Multi-task fine-tuning" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_finetune_rule_builder_accepts_compatible_native_spin_transfers():
    compatible_pairs = (
        (
            _native_spin_model_config(["Fe", "C"], [False, False]),
            _native_spin_model_config(["Fe", "C"], [True, False]),
        ),
        (
            _native_spin_model_config(["Fe", "C"], ["Fe"]),
            _native_spin_model_config(["C", "Fe"], ["Fe"]),
        ),
        (
            _native_spin_model_config(["Fe", "C"], ["Fe"]),
            _native_spin_model_config(["Fe", "C", "O"], ["Fe"]),
        ),
    )
    for pretrained, target in compatible_pairs:
        _, rules = inheritance.FinetuneRuleBuilder(
            pretrained,
            target,
            change_model_params=False,
        ).build()
        assert not rules["Default"].convert_to_native_spin


def test_finetune_rule_builder_accepts_spin_free_pretraining() -> None:
    pretrained = _model_config(["Fe", "C"])
    target = _native_spin_model_config(["Fe", "C"], ["Fe"])
    target["preset_out_bias"] = {"energy": {"Fe": -1.0, "C": -2.0}}
    target["bridging_method"] = "zbl"
    original = deepcopy(target)
    for change_model_params in (False, True):
        config, rules = inheritance.FinetuneRuleBuilder(
            pretrained, target, change_model_params=change_model_params
        ).build()
        assert rules["Default"].convert_to_native_spin
        assert config["spin"] == original["spin"]
        assert config["preset_out_bias"] == original["preset_out_bias"]
        assert config["bridging_method"] == "zbl"
        assert target == original


def test_spin_free_multitask_branch_requires_finetune_statistics() -> None:
    pretrained = {"model_dict": {"magnetic": _model_config(["Fe", "C"])}}
    target = {
        "model_dict": {"magnetic": _native_spin_model_config(["Fe", "C"], ["Fe"])}
    }
    _, rules = inheritance.FinetuneRuleBuilder(pretrained, target).build()
    assert rules["magnetic"].convert_to_native_spin
    assert not rules["magnetic"].get_resuming()


@pytest.mark.parametrize("type_map", [["Fe", "C", "Ni"], ["Fe"], ["C", "Fe"]])
def test_spin_free_conversion_rejects_changed_type_map(type_map: list[str]) -> None:
    with pytest.raises(ValueError, match="identical ordered type maps"):
        inheritance.FinetuneRuleBuilder(
            _model_config(["Fe", "C"]),
            _native_spin_model_config(type_map, ["Fe"]),
            change_model_params=False,
        ).build()


def test_finetune_rule_builder_rejects_virtual_spin_pretraining():
    pretrained = _model_config(["Fe", "C"])
    pretrained["spin"] = {"use_spin": [True, False], "scheme": "deepspin"}
    try:
        inheritance.FinetuneRuleBuilder(
            pretrained,
            _native_spin_model_config(["Fe", "C"], [True, False]),
            change_model_params=False,
        ).build()
    except ValueError as exc:
        assert "requires a spin-free or native-spin pretrained model" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_finetune_rule_builder_rejects_changed_magnetic_element_set():
    try:
        inheritance.FinetuneRuleBuilder(
            _native_spin_model_config(["Fe", "C"], ["Fe"]),
            _native_spin_model_config(["Fe", "C"], ["C"]),
            change_model_params=False,
        ).build()
    except ValueError as exc:
        assert "active magnetic element set" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def _moe_config(moe: dict | None, region: str = "descriptor") -> dict:
    """Return a model config that states ``moe`` in one region."""
    config = _model_config(["O", "H"])
    config[region]["moe"] = deepcopy(moe)
    return config


def test_finetune_rule_adds_the_target_moe_to_a_plain_pretrained_model():
    """An input may add MoE to a pretrained model that has none."""
    pretrained = _model_config(["O", "H"])
    target = _moe_config({"n_experts": 3})
    target["fitting_net"]["moe"] = {"n_experts": 3}

    updated, _ = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    assert updated["descriptor"]["moe"] == {"n_experts": 3}
    assert updated["fitting_net"]["moe"] == {"n_experts": 3}


def test_finetune_rule_keeps_the_pretrained_moe():
    """A pretrained model that has MoE keeps the increments it trained."""
    pretrained = _moe_config({"n_experts": 4})
    target = _moe_config({"n_experts": 3})

    updated, _ = inheritance.FinetuneRuleBuilder(
        pretrained,
        target,
        change_model_params=True,
    ).build()

    assert updated["descriptor"]["moe"] == {"n_experts": 4}

    # A new head shares element banks even though it has its own task index.
    target["type_map"] = ["H", "O"]
    for config in (pretrained, target):
        config["fitting_net"]["moe"] = {"n_experts": 2}
    remapped, _ = inheritance.FinetuneRuleBuilder(
        pretrained, target, model_branch="RANDOM", change_model_params=True
    ).build()
    for region in ("descriptor", "fitting_net"):
        assert remapped[region]["moe"]["element"] == ["O", "H"]


def test_finetune_rule_leaves_moe_out_of_the_configuration_warnings(caplog):
    """Adding MoE is not a descriptor mismatch, since its terms start at zero."""
    plain = _model_config(["O", "H"])
    target = _moe_config({"n_experts": 3})
    with caplog.at_level(logging.WARNING, logger="deepmd.train.inheritance"):
        inheritance.warn_configuration_mismatch_during_finetune(
            target["descriptor"], plain["descriptor"]
        )
    assert "moe" not in caplog.text
