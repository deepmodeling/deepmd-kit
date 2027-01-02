# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import pytest

from deepmd import (
    train,
)
from deepmd.train.prepare import (
    inheritance,
)
from deepmd.train.prepare.inheritance import (
    get_finetune_rules,
)
from deepmd.train.progress.checkpoint import (
    TrainingMode,
    TrainingSource,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.training.multitask import (
    _make_multitask_config,
)


def _rules(
    pretrained: dict, target: dict, **options: Any
) -> tuple[dict, dict[str, inheritance.FinetuneRuleItem]]:
    """Resolve a task before any model weights are materialized."""
    source = TrainingSource("", "finetune", pretrained, {})
    return get_finetune_rules(source, target, **options)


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


def _dpa4_config(type_map: list[str]) -> dict:
    return {
        "type": "dpa4",
        "type_map": type_map,
        "descriptor": {"type": "dpa4", "sel": 8, "n_blocks": 1},
        "fitting_net": {"type": "dpa4_ener", "neuron": [8]},
    }


def _native_spin_model_config(
    type_map: list[str], use_spin: list[bool | int | str]
) -> dict:
    config = _dpa4_config(type_map)
    config["spin"] = {"scheme": "native", "use_spin": use_spin}
    return config


def test_descriptor_config_warning_reports_nested_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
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


def test_descriptor_config_warning_skips_default_only_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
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


def test_finetune_warnings_distinguish_runtime_options_and_exclusions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pretrained = _model_config(["O", "H"])
    target = _model_config(["H", "O"])
    pretrained["descriptor"] = {
        "type": "dpa4",
        "seed": 42,
        "exclude_types": [[0, 0]],
    }
    target["descriptor"] = {"type": "dpa4", "seed": None}

    with caplog.at_level(logging.WARNING):
        normal, rules = _rules(pretrained, target, change_model_params=False)
        rules["Default"].warn_config_mismatch(normal, {"Default": pretrained})
        assert "exclude_types: input=[], pretrained=[[1, 1]]" in caplog.text
        assert "seed:" not in caplog.text
        caplog.clear()
        normal["descriptor"]["exclude_types"] = [[1, 1]]
        rules["Default"].warn_config_mismatch(normal, {"Default": pretrained})
        assert not caplog.text

        copied, rules = _rules(pretrained, target, change_model_params=True)
        rules["Default"].warn_config_mismatch(copied, {"Default": pretrained})

    assert normal["descriptor"]["seed"] is None
    assert copied["descriptor"]["seed"] == 42
    assert copied["descriptor"]["exclude_types"] == [[1, 1]]
    assert "exclude_types" not in caplog.text
    assert "seed: None -> 42" in caplog.text


def test_finetune_hybrid_warning_distinguishes_runtime_and_cutoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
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
        rule.warn_config_mismatch(dest, {"Default": source})
        assert not caplog.text
        pretrained["list"][0]["rcut"] = 7.0
        target["list"][0]["exclude_types"] = []
        rule.warn_config_mismatch(dest, {"Default": source})

    path = "models[1].descriptor.list[0]"
    assert f"{path}.exclude_types: input=[], pretrained=[[0, 1]]" in caplog.text
    assert f"{path}.rcut: input=6.0, pretrained=7.0" in caplog.text
    assert "seed:" not in caplog.text


def test_partial_descriptor_warning_compares_raw_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A target override without a type tag has no implied defaults."""
    with caplog.at_level(logging.WARNING):
        inheritance.warn_configuration_mismatch_during_finetune(
            {"type": "dpa3", "repflow": {"nlayers": 6}, "input_none": None},
            {"repflow": {"nlayers": 16}, "pretrained_none": None},
        )

    assert "repflow.nlayers: input=6, pretrained=16" in caplog.text
    assert "input_none: input=None, pretrained=(missing)" in caplog.text
    assert "pretrained_none: input=(missing), pretrained=None" in caplog.text
    assert "seed" not in caplog.text
    assert "precision" not in caplog.text


def test_finetune_updates_single_task_config_preserving_trainable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pretrained = _model_config(["O", "H"], descriptor_sel=[8, 16], fitting_neuron=[32])
    target = _model_config(
        ["O", "H"],
        descriptor_sel=[1, 1],
        fitting_neuron=[2],
        trainable=False,
    )
    pretrained["descriptor"]["exclude_types"] = [[0, 0]]
    pretrained["fitting_net"]["atom_ener"] = [1.5, None]
    target["descriptor"]["exclude_types"] = []

    updated, links = _rules(
        pretrained,
        target,
        change_model_params=True,
    )

    rule = links["Default"]
    rule.warn_config_mismatch(updated, {"Default": pretrained})
    assert "exclude_types" not in caplog.text
    assert updated["descriptor"]["sel"] == [8, 16]
    assert updated["descriptor"]["trainable"] is False
    assert updated["descriptor"]["exclude_types"] == []
    assert updated["fitting_net"]["neuron"] == [32]
    assert updated["fitting_net"]["atom_ener"] == [1.5, None]
    assert updated["fitting_net"]["trainable"] is False


def test_finetune_keeps_the_shared_zero_descriptor_reference() -> None:
    source = _model_config(["O", "H", "B"])
    source["fitting_net"]["atom_ener"] = [None, 0.0, None]
    target = _model_config(["H", "O"])
    for model in (source, target):
        model["descriptor"] = {"type": "dpa1", "sel": 8}

    def inherited() -> list[float | None]:
        config, _ = _rules(source, target)
        return config["fitting_net"]["atom_ener"]

    assert inherited() == [0.0, None]
    target["type_map"] = ["H", "C", "O"]
    assert inherited() == [0.0, None, None]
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


def test_finetune_carries_long_range_preserving_trainable() -> None:
    long_range = {"type": "latent_charge", "kernel": {"type": "les", "alpha": 0.7}}
    pretrained = _model_config(["O", "H"])
    pretrained["long_range"] = deepcopy(long_range)
    target = _model_config(["O", "H"], trainable=False)
    target["long_range"] = {
        "type": "latent_charge",
        "charge_net": {"trainable": False},
        "kernel": {"type": "les", "alpha": 2.0, "trainable": False},
    }

    updated, _ = _rules(
        pretrained,
        target,
        change_model_params=True,
    )

    assert updated["long_range"]["kernel"]["alpha"] == 0.7
    assert updated["long_range"]["kernel"]["trainable"] is False
    assert updated["long_range"]["charge_net"]["trainable"] is False


def test_finetune_random_fitting_keeps_target_fitting_net() -> None:
    pretrained = _model_config(["O", "H"], descriptor_sel=[8, 16], fitting_neuron=[32])
    target = _model_config(["O", "H"], descriptor_sel=[1, 1], fitting_neuron=[2])

    updated, links = _rules(
        pretrained,
        target,
        source_task="RANDOM",
        change_model_params=True,
    )

    assert updated["descriptor"]["sel"] == [8, 16]
    assert updated["fitting_net"]["neuron"] == [2]
    assert links["Default"].random_fitting


@pytest.mark.parametrize("change_model_params", [False, True])
@pytest.mark.parametrize(
    ("target_default", "expected"), [(None, [1.0, 2.0]), ([0.0, 1.0], [0.0, 1.0])]
)
def test_finetune_inherits_unset_default_chg_spin(
    target_default: list[float] | None,
    expected: list[float],
    change_model_params: bool,
) -> None:
    pretrained = _dpa4_config(["O", "H"])
    pretrained["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    target = _dpa4_config(["O", "H"])
    target["descriptor"]["add_chg_spin_ebd"] = True
    if target_default is not None:
        target["descriptor"]["default_chg_spin"] = target_default

    updated, _ = _rules(pretrained, target, change_model_params=change_model_params)

    assert updated["descriptor"]["default_chg_spin"] == expected


@pytest.mark.parametrize("mode", ["init", "finetune", "restart"])
def test_spin_offsets_follow_descriptor_positions(mode: TrainingMode) -> None:
    """Repeated Python objects occupy independent positions in the input."""
    child = {"type": "se_a", "sel": [4]}
    model = _model_config(["Ni"])
    model["spin"] = {"use_spin": [True], "virtual_scale": 0.3}
    model["descriptor"] = {"type": "hybrid", "list": [child, child]}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": {"numb_steps": 1, "training_data": {"systems": ["train"]}},
    }
    saved = deepcopy(model)
    saved["descriptor"]["list"] = [
        {"type": "se_e2_a", "sel": [4], "env_protection": 0.0},
        {"type": "se_e2_a", "sel": [4], "env_protection": 0.04},
    ]
    source = TrainingSource("", mode, saved, {})
    options = {"init_model" if mode == "init" else mode: source}

    def offsets(**kwargs: Any) -> list[float]:
        current = train.resolve(config, **kwargs).config["model"]["descriptor"]
        return [leaf["env_protection"] for leaf in current["list"]]

    original = deepcopy(config)
    assert offsets() == [1e-6, 1e-6]
    assert offsets(**options) == [0.0, 0.04]
    assert config == original
    model["descriptor"]["env_protection"] = 0.01
    model["descriptor"]["list"][1] = {**child, "env_protection": 0.0}
    assert offsets(**options) == [0.01, 0.0]
    if mode != "restart":
        assert offsets(**options, use_pretrain_script=True) == [0.0, 0.04]
        model["descriptor"] = {"env_protection": -1.0}
        with pytest.raises(ValueError, match="env_protection"):
            offsets(**options, use_pretrain_script=True)


def test_spin_offsets_follow_shared_hybrid_sources(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A fresh readout uses the selected owner only for its shared segment."""
    child = {"type": "se_e2_a", "sel": [4, 4]}
    config = _make_multitask_config(child)
    tasks = config["model"]["model_dict"]
    for key, children in (
        ("model_1", ["my_descriptor", child]),
        ("model_2", [child, "my_descriptor", {**child, "type": "se_e2_r"}]),
    ):
        tasks[key]["spin"] = {"use_spin": [True, False], "virtual_scale": 0.3}
        tasks[key]["descriptor"] = {"type": "hybrid", "list": children}
    owner = _model_config(["O", "H"])
    owner["spin"] = tasks["model_2"]["spin"]
    owner["descriptor"] = {
        "type": "hybrid",
        "env_protection": 0.02,
        "list": [child, {**child, "env_protection": 0.05}, child],
    }
    first = deepcopy(owner)
    del first["spin"]
    saved = {"model_dict": {"other": first, "model_2": owner}}
    original = deepcopy(saved)
    source = TrainingSource("", "finetune", saved, {})
    resolved, bindings = resolve_training(config, source)
    assert saved == original
    rule = bindings.finetune_links["model_1"]
    assert rule.random_fitting
    assert rule.descriptor_source(0).index == 1
    models = resolved["model"]["model_dict"]
    for key, expected in (("model_1", [0.05, 1e-6]), ("model_2", [0.02, 0.05, 1e-6])):
        leaves = models[key]["descriptor"]["list"]
        assert [leaf["env_protection"] for leaf in leaves] == expected

    caplog.clear()
    rule.warn_config_mismatch(models["model_1"], source.task_params)
    assert "descriptor.list[0].env_protection" not in caplog.text
    models["model_1"]["descriptor"]["list"][0]["env_protection"] = 0.0
    rule.warn_config_mismatch(models["model_1"], source.task_params)
    assert any(
        "branch 'model_2'" in message
        and "descriptor.list[0].env_protection: input=0.0, pretrained=0.05" in message
        for message in caplog.messages
    )


def test_hybrid_defaults_follow_their_learned_terms() -> None:
    first = _dpa4_config(["O", "H"])
    first["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[5.0, 1.0])
    peer = deepcopy(first)
    peer["descriptor"]["default_chg_spin"] = [0.0, 3.0]
    first["descriptor"] = {
        "type": "hybrid",
        "list": [first["descriptor"], deepcopy(first["descriptor"])],
    }
    pretrained = {
        "type": "linear_ener",
        "type_map": ["O", "H"],
        "models": [first, peer],
    }
    target = deepcopy(pretrained)
    leaves = target["models"][0]["descriptor"]["list"]
    del leaves[0]["default_chg_spin"]
    leaves[1]["default_chg_spin"] = [1.0, 2.0]
    del target["models"][1]["descriptor"]["default_chg_spin"]
    updated, _ = _rules(pretrained, target, change_model_params=False)
    hybrid, plain = updated["models"]
    assert [leaf["default_chg_spin"] for leaf in hybrid["descriptor"]["list"]] == [
        [5.0, 1.0],
        [1.0, 2.0],
    ]
    assert plain["descriptor"]["default_chg_spin"] == [0.0, 3.0]


@pytest.mark.parametrize("alias", ["RANDOM", "random", "Random"])
def test_reserved_pretrained_alias_cannot_redirect_finetuning(alias: str) -> None:
    target = _model_config(["O", "H"])
    source = {
        "model_dict": {
            "water": target,
            "ice": {**target, "model_branch_alias": [alias]},
        }
    }
    for requested in ("RANDOM", alias.lower()):
        with pytest.raises(ValueError, match="RANDOM is both"):
            _rules(source, target, source_task=requested)
    _, links = _rules(source, target, source_task="ice")
    assert links["Default"].source_task == "ice"


def test_new_readout_selects_a_named_descriptor() -> None:
    """A fresh readout can choose a specific pretrained feature provider."""
    first = _model_config(["O", "H"])
    second = _model_config(["O", "H"], descriptor_sel=[6, 12])
    second["model_branch_alias"] = ["water"]
    source = {"model_dict": {"A": first, "B": second}}
    target = {**first, "finetune_head": "RANDOM"}
    selected = {"Default": "water"}
    model, rules = _rules(source, target, descriptor_tasks=selected)
    assert model["descriptor"]["sel"] == [6, 12]
    assert rules["Default"].source_task == "B"
    assert rules["Default"].random_fitting
    target["finetune_head"] = "A"
    with pytest.raises(ValueError, match=r"descriptor from 'B'.*fitting from 'A'"):
        _rules(source, target, descriptor_tasks=selected)


def test_finetune_keeps_default_chg_spin_off_unconditioned_targets() -> None:
    pretrained = _dpa4_config(["O", "H"])
    pretrained["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[1.0, 2.0])
    target = _dpa4_config(["O", "H"])

    updated, _ = _rules(pretrained, target, change_model_params=False)

    assert "default_chg_spin" not in updated["descriptor"]


def test_finetune_names_single_task_pretrained_by_task() -> None:
    pretrained = _model_config(["O", "H"])
    pretrained["task"] = "omat24"
    target = {
        "model_dict": {
            "omat24": _model_config(["O", "H"]),
            "omol25": {**_model_config(["O", "H"]), "finetune_head": "OMAT24"},
            "matpes": _model_config(["O", "H"]),
        }
    }

    _, links = _rules(pretrained, target, change_model_params=False)

    assert links["omat24"].resuming
    assert not links["omol25"].resuming
    assert not links["omol25"].random_fitting
    assert links["matpes"].random_fitting
    assert {link.source_task for link in links.values()} == {"Default"}


def test_finetune_rejects_unknown_pretrained_task() -> None:
    pretrained = _model_config(["O", "H"])
    pretrained["task"] = "omat24"
    branch = {**_model_config(["O", "H"]), "finetune_head": "matpes"}
    target = {"model_dict": {"omol25": branch}}

    with pytest.raises(ValueError, match="matpes"):
        _rules(pretrained, target, change_model_params=False)


def test_finetune_rejects_unknown_branch_from_single_task() -> None:
    with pytest.raises(ValueError, match=r"Unknown task 'typo'.*Default"):
        _rules(
            _model_config(["O", "H"]),
            _model_config(["O", "H"], descriptor_sel=[1, 1]),
            source_task="typo",
        )


def test_finetune_handles_multitask_resume_branch_and_random() -> None:
    pretrained = {
        "model_dict": {
            "task_a": _model_config(["O", "H"], descriptor_sel=[8, 16]),
            "task_b": {
                **_model_config(["O", "H"], descriptor_sel=[4, 4]),
                "model_branch_alias": ["alias_b", "Default"],
            },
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
            "task_e": {**_model_config(["O", "H"]), "finetune_head": "alias_b"},
        }
    }

    source_before, target_before = deepcopy(pretrained), deepcopy(target)
    updated, links = _rules(pretrained, target)
    assert pretrained == source_before and target == target_before
    assert links["task_e"].source_task == "task_b"
    assert updated["model_dict"]["task_e"]["descriptor"]["sel"] == [4, 4]
    assert links["task_a"].resuming
    assert links["task_a"].source_task == "task_a"
    assert not links["task_c"].resuming
    assert links["task_c"].source_task == "task_b"
    assert not links["task_c"].random_fitting
    assert links["task_d"].source_task == "task_a"
    assert links["task_d"].random_fitting
    assert updated["model_dict"]["task_c"]["descriptor"]["sel"] == [4, 4]
    assert updated["model_dict"]["task_d"]["descriptor"]["sel"] == [8, 16]
    assert updated["model_dict"]["task_d"]["fitting_net"]["neuron"] == [7]

    # A Default alias is an explicit selection, never the implicit backbone.
    plain = _model_config(["O", "H"])
    _, ordinary = _rules(pretrained, plain)
    assert ordinary["Default"].source_task == "task_a"
    assert ordinary["Default"].random_fitting
    plain["finetune_head"] = "task_a"
    resolved, selected = _rules(pretrained, plain, source_task="Default")
    assert resolved["finetune_head"] == "Default"
    assert plain["finetune_head"] == "task_a"
    assert selected["Default"].source_task == "task_b"
    assert not selected["Default"].random_fitting
    with pytest.raises(ValueError, match="finetune_head"):
        _rules(pretrained, {**plain, "finetune_head": 0})

    with pytest.raises(ValueError, match="Multi-task fine-tuning"):
        _rules(pretrained, target, source_task="task_a")


def test_finetune_accepts_compatible_native_spin_transfers() -> None:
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
        _, rules = _rules(
            pretrained,
            target,
            change_model_params=False,
        )
        assert not rules["Default"].convert_to_native_spin


def test_finetune_accepts_spin_free_pretraining() -> None:
    pretrained = _dpa4_config(["Fe", "C"])
    target = _native_spin_model_config(["Fe", "C"], ["Fe"])
    target["preset_out_bias"] = {"energy": {"Fe": -1.0, "C": -2.0}}
    target["bridging_method"] = "zbl"
    original = deepcopy(target)
    for change_model_params in (False, True):
        config, rules = _rules(
            pretrained, target, change_model_params=change_model_params
        )
        assert rules["Default"].convert_to_native_spin
        assert config["spin"] == original["spin"]
        assert config["preset_out_bias"] == original["preset_out_bias"]
        assert config["bridging_method"] == "zbl"
        assert target == original


def test_spin_free_multitask_branch_requires_finetune_statistics() -> None:
    pretrained = {"model_dict": {"magnetic": _dpa4_config(["Fe", "C"])}}
    target = {
        "model_dict": {"magnetic": _native_spin_model_config(["Fe", "C"], ["Fe"])}
    }
    _, rules = _rules(pretrained, target)
    assert rules["magnetic"].convert_to_native_spin
    assert not rules["magnetic"].resuming


@pytest.mark.parametrize("type_map", [["Fe", "C", "Ni"], ["Fe"], ["C", "Fe"]])
def test_spin_free_conversion_rejects_changed_type_map(type_map: list[str]) -> None:
    with pytest.raises(ValueError, match="identical ordered type maps"):
        _rules(
            _dpa4_config(["Fe", "C"]),
            _native_spin_model_config(type_map, ["Fe"]),
            change_model_params=False,
        )


def test_finetune_rejects_virtual_spin_pretraining() -> None:
    pretrained = _model_config(["Fe", "C"])
    pretrained["spin"] = {"use_spin": [True, False], "scheme": "deepspin"}
    with pytest.raises(
        ValueError, match="requires a spin-free or native-spin pretrained model"
    ):
        _rules(
            pretrained,
            _native_spin_model_config(["Fe", "C"], [True, False]),
            change_model_params=False,
        )


def test_finetune_rejects_changed_magnetic_element_set() -> None:
    with pytest.raises(ValueError, match="active magnetic element set"):
        _rules(
            _native_spin_model_config(["Fe", "C"], ["Fe"]),
            _native_spin_model_config(["Fe", "C"], ["C"]),
            change_model_params=False,
        )


def _moe_config(moe: dict) -> dict:
    config = _dpa4_config(["O", "H"])
    config["descriptor"]["moe"] = deepcopy(moe)
    return config


def test_finetune_rule_adds_the_target_moe_to_a_plain_pretrained_model() -> None:
    """An input may add MoE to a pretrained model that has none."""
    pretrained = _dpa4_config(["O", "H"])
    target = _moe_config({"n_experts": 3})
    target["fitting_net"]["moe"] = {"n_experts": 3}

    updated, _ = _rules(
        pretrained,
        target,
        change_model_params=True,
    )

    assert updated["descriptor"]["moe"] == {"n_experts": 3}
    assert updated["fitting_net"]["moe"] == {"n_experts": 3}


def test_finetune_rule_keeps_the_pretrained_moe() -> None:
    """A pretrained model that has MoE keeps the increments it trained."""
    pretrained = _moe_config({"n_experts": 4})
    target = _moe_config({"n_experts": 3})

    updated, _ = _rules(
        pretrained,
        target,
        change_model_params=True,
    )

    assert updated["descriptor"]["moe"] == {"n_experts": 4}

    # A new head shares element banks even though it has its own task index.
    target["type_map"] = ["H", "O"]
    for config in (pretrained, target):
        config["fitting_net"]["moe"] = {"n_experts": 2}
    remapped, _ = _rules(
        pretrained, target, source_task="RANDOM", change_model_params=True
    )
    for region in ("descriptor", "fitting_net"):
        assert remapped[region]["moe"]["element"] == ["O", "H"]


def test_finetune_rule_leaves_moe_out_of_the_configuration_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Adding MoE is not a descriptor mismatch, since its terms start at zero."""
    plain = _dpa4_config(["O", "H"])
    target = _moe_config({"n_experts": 3})
    with caplog.at_level(logging.WARNING, logger="deepmd.train.prepare.inheritance"):
        inheritance.warn_configuration_mismatch_during_finetune(
            target["descriptor"], plain["descriptor"]
        )
        # Named element banks can contain more entries than the task's types.
        inheritance.warn_configuration_mismatch_during_finetune(
            {"type": "dpa4", "moe": {"n_experts": 0, "element": ["O", "H", "C"]}},
            {"type": "dpa4", "n_blocks": 3},
        )
    assert not caplog.text
