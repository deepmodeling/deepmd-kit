# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import logging

import pytest
from dargs import (
    Argument,
)
from dargs.dargs import (
    ArgumentError,
)

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.assembly.sharing import (
    SharedReference,
    preprocess_shared_params,
)
from deepmd.dpmodel.definition.presets import (
    MODEL_PRESETS,
    expand_model_preset,
    get_model_preset,
    resolve_model_input,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.options.layers.variants import (
    ComponentFields,
    argument_scope,
)
from deepmd.train.session.input import (
    normalize,
)
from tests.cases.training.config import (
    normalize_model,
    single_species_input,
)


@pytest.mark.cpu_ci
def test_multitask_descriptor_defaults() -> None:
    """Explicit links determine sharing even when Python reuses a container."""
    tasks = ("first", "second")
    template = {"type_map": ["H"], "descriptor": "radial", "fitting_net": {}}
    config = {
        "model": {
            "shared_dict": {"radial": {"type": "se_e2_r", "sel": [1]}},
            "model_dict": dict.fromkeys(tasks, template),
        },
        "training": {
            "numb_steps": 1,
            "data_dict": {key: {"training_data": {"systems": key}} for key in tasks},
        },
    }
    config["model"], links = preprocess_shared_params(config["model"])
    assert [ref.task for ref in links["radial"].links] == list(tasks)
    models = normalize(config)["model"]["model_dict"]
    models["first"]["descriptor"]["exclude_types"].append([0, 0])
    second = models["second"]["descriptor"]
    assert second["exclude_types"] == []
    assert BaseDescriptor(ntypes=1, **second).get_ntypes() == 1

    # The model type determines the head of each shared Python dictionary.
    first, second = config["model"]["model_dict"].values()
    first.update(type="dpa4", descriptor={"type": "dpa4"})
    second["fitting_net"] = first["fitting_net"]
    for order in (tasks, tasks[::-1]):
        config["model"]["model_dict"] = {
            key: config["model"]["model_dict"][key] for key in order
        }
        models = normalize(config)["model"]["model_dict"]
        assert models["first"]["fitting_net"]["type"] == "dpa4_ener"
        assert models["second"]["fitting_net"]["type"] == "ener"
    assert first["fitting_net"] == {}
    first["model_branch_alias"] = ["second"]
    with pytest.raises(ValueError, match="already belongs"):
        normalize(config)


@pytest.mark.cpu_ci
def test_fitting_widths_and_frame_defaults() -> None:
    source = single_species_input({"systems": "dataset"})
    model = source["model"]
    model["descriptor"] = {"type": "dpa4c"}
    for kind, widths in (("ener", []), ("ener", [4]), ("dpa4_ener", [4, 0])):
        model["fitting_net"] = {"type": kind, "neuron": widths}
        assert normalize(source)["model"]["fitting_net"]["neuron"] == widths
    for widths in ([0], [4, 0, 4], [True]):
        model["fitting_net"] = {"neuron": widths}
        with pytest.raises(ArgumentError, match="neuron"):
            normalize(source)

    model["fitting_net"] = {"default_fparam": [1.0]}
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"].update(numb_fparam=1, default_fparam=[1e7], precision="double")
    model["long_range"] = {"type": "latent_charge", "charge_net": {"neuron": [0]}}
    with pytest.raises(ArgumentError, match="neuron"):
        normalize(source)
    model["long_range"]["charge_net"] = {"neuron": [], "precision": "half"}
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"]["default_fparam"] = [True]
    with pytest.raises(ValueError, match="default_fparam"):
        normalize(source)
    model["fitting_net"]["default_fparam"] = [0.5]
    normalize(source)


@pytest.mark.cpu_ci
def test_tensor_and_population_fitting_options() -> None:
    source = single_species_input({"systems": "dataset"})
    for options in (
        {"type": "polar", "trainable": False},
        {"type": "dipole", "trainable": [False, True], "neuron": [8]},
        {"type": "population", "numb_fparam": 1, "default_fparam": [0.75]},
    ):
        source["model"]["fitting_net"] = options
        normalized = normalize(source)
        fitting = normalized["model"]["fitting_net"]
        assert all(fitting[key] == value for key, value in options.items())
        assert normalize(normalized) == normalized


@pytest.mark.cpu_ci
def test_charge_embedding_defaults() -> None:
    source = single_species_input({"systems": "dataset"})
    descriptor = {"type": "dpa4c", "add_chg_spin_ebd": True}
    source["model"]["descriptor"] = descriptor
    for pair in (None, [-100.0, 0], [99, 99.0]):
        descriptor["default_chg_spin"] = pair
        assert normalize(source)["model"]["descriptor"]["default_chg_spin"] == pair
    for pair in ([0], [0.5, 1], [100, 1], [0, 100]):
        descriptor["default_chg_spin"] = pair
        with pytest.raises(ValueError, match=r"charge|multiplicity"):
            normalize(source)


@pytest.mark.cpu_ci
def test_shared_reference_constraints() -> None:
    config = {
        "shared_dict": {"types": ["H"], "backbone": {"type": "dpa4c"}},
        "type_map": "types",
        "descriptor": "backbone",
    }
    expanded, groups = preprocess_shared_params({**config, "model_dict": {"task": {}}})
    assert not groups
    assert expanded["model_dict"]["task"]["descriptor"] == {"type": "dpa4c"}
    for branch in (
        {"type_map": "types:0"},
        {"descriptor": "backbone:-1"},
        {"descriptor": "backbone:1"},
        None,
    ):
        with pytest.raises(ValueError, match="task"):
            preprocess_shared_params({**config, "model_dict": {"task": branch}})


@pytest.mark.cpu_ci
def test_nested_plugin_defaults() -> None:
    """One definition serves all nested uses without sharing mutable defaults."""
    plugins = ComponentFields("descriptor")
    revision = 0

    @plugins.register("leaf", alias=["legacy"])
    def fields() -> list[Argument]:
        nonlocal revision
        revision += 1
        return [Argument("items", list, optional=True, default=[revision])]

    @plugins.register("parent", alias=["root"], doc="Nested field")
    def parent() -> Argument:
        leaf = plugins.get_argument("leaf")
        leaf.doc = "Nested items"
        return Argument("parent", dict, [leaf])

    leaf, nested = plugins.choices()
    assert leaf.alias == ("legacy",)
    assert nested.alias == ("root",) and nested.doc == "Nested field"
    with pytest.raises(ValueError, match="legacy"):
        plugins.register("legacy")(parent)
    direct = leaf.normalize_value({})
    child = nested.normalize_value({"leaf": {}})["leaf"]
    assert direct == child == {"items": [1]}
    direct["items"].append(0)
    assert child["items"] == [1]
    assert plugins.get_argument("leaf").normalize_value({}) == {"items": [2]}
    with argument_scope():
        nested = plugins.get_argument("parent")
        nested.sub_fields["leaf"].sub_fields["items"].default.append(4)
        direct_leaf = plugins.get_argument("leaf")
        assert not direct_leaf.doc
        assert direct_leaf.normalize_value({}) == {"items": [3]}


def _multi_task_input(model: dict, loss: dict) -> dict:
    tasks = model["model_dict"]
    return {
        "model": model,
        "loss_dict": {key: loss.copy() for key in tasks},
        "training": {
            "data_dict": {
                key: {"training_data": {"systems": ["fake"]}} for key in tasks
            },
            "numb_steps": 10,
        },
    }


@pytest.mark.cpu_ci
def test_explicit_entries_override_and_supplement(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = {
        "preset": "dpa4.5-nano-v20261111",
        "type_map": ["O", "H"],
        "descriptor": {"rcut": 5.0, "seed": 1, "so2_layers": 5},
        "fitting_net": {"seed": 1},
        "data_stat_protect": 0.005,
    }
    original = copy.deepcopy(model)
    with caplog.at_level(logging.INFO, logger="deepmd.dpmodel.definition.presets"):
        expanded = expand_model_preset(model)
    assert model == original
    assert expand_model_preset(expanded) is expanded
    preset = get_model_preset("dpa4.5-nano-v20261111")

    assert "preset" not in expanded
    assert expanded["type"] == "dpa4"
    assert expanded["type_map"] == ["O", "H"]
    assert expanded["descriptor"] == {
        **preset["descriptor"],
        "rcut": 5.0,
        "seed": 1,
        "mixing_layers": 5,
    }
    assert expanded["fitting_net"] == {**preset["fitting_net"], "seed": 1}
    assert expanded["data_stat_protect"] == 0.005
    normalize_model(expanded)

    # Only entries that change a preset value are reported as overrides.
    assert "type_map" in caplog.text
    assert "descriptor.rcut" in caplog.text
    assert "seed" not in caplog.text


@pytest.mark.cpu_ci
def test_recorded_component_aliases() -> None:
    """An aliased saved type and its canonical tag describe the same component."""
    recorded = {
        "descriptor": {"type": "DPA4C", "channels": 32, "rcut": 5.0},
        "fitting_net": {"type": "sezm_ener", "n_neuron": [17]},
    }
    script = {
        "preset": "saved",
        "descriptor": {"type": "dpa4c", "seed": 8},
        "fitting_net": {"type": "dpa4_ener", "seed": 9},
    }
    model = expand_model_preset(script, recorded=recorded)
    assert model["descriptor"] == {**script["descriptor"], "channels": 32, "rcut": 5.0}
    assert model["fitting_net"] == {**script["fitting_net"], "neuron": [17]}
    script["descriptor"] = {"type": "se_a", "n_axis_neuron": 2}
    assert expand_model_preset(script, recorded=recorded)["descriptor"] == {
        "type": "se_e2_a",
        "axis_neuron": 2,
    }


@pytest.mark.cpu_ci
def test_restart_resolves_presets_from_recorded_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restart preserves the saved model and explicit overrides without a catalog."""
    name = "dpa4.5-nano-v20261111"
    saved = normalize_model(
        expand_model_preset(
            {
                "preset": name,
                "type_map": ["O", "H"],
                "bridging_method": "nlh",
                "descriptor": {"rcut": 5.125, "seed": 21},
                "pair_exclude_types": [[0, 1]],
            }
        )
    )
    # A saved shared declaration has no task-local schema defaults.
    declaration = {**get_model_preset(name)["descriptor"], "rcut": 5.125}
    monkeypatch.delitem(MODEL_PRESETS, name)
    options = {"preset": name, "bridging_method": "none", "pair_exclude_types": []}
    single = {**options, "descriptor": {"seed": 9}}
    restored = expand_model_preset(single, recorded=saved)
    assert restored["descriptor"] == {**saved["descriptor"], "seed": 9}
    assert restored["bridging_method"] == "none"
    assert restored["pair_exclude_types"] == []
    assert saved["bridging_method"] == "nlh"
    assert saved["descriptor"]["seed"] == 21

    shared = {
        **options,
        "descriptor": "backbone:0",
        "shared_dict": {"backbone": single["descriptor"]},
        "model_dict": {"a": {}, "b": {}},
    }
    other = {**saved, "fitting_net": {**saved["fitting_net"], "seed": 0}}
    expanded = expand_model_preset(
        shared, recorded={"model_dict": {"a": saved, "b": other}}
    )
    processed, links = preprocess_shared_params(expanded)
    assert set(links) == {"backbone"}
    assert processed["model_dict"]["a"] == restored
    assert processed["model_dict"]["b"] == {
        **restored,
        "fitting_net": other["fitting_net"],
    }

    archived = {
        "shared_dict": {"backbone": declaration},
        "model_dict": {"a": saved, "b": other},
    }
    expanded = expand_model_preset(shared, recorded=archived)
    assert expanded["shared_dict"]["backbone"] == {**declaration, "seed": 9}
    processed, _ = preprocess_shared_params(expanded)
    assert normalize_model(processed["model_dict"]["a"]) == restored


@pytest.mark.cpu_ci
def test_unknown_or_malformed_preset_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        expand_model_preset({"preset": "dpa4.5-huge-v20261111"})
    with pytest.raises(ValueError, match="must be a string"):
        expand_model_preset({"preset": 3})


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("preset", "alias"),
    [("dpa4.5-nano-v20261111", "SeZM"), ("dpa4c-mini-v20261111", "DPA4C")],
)
def test_shared_property_and_energy_presets(preset: str, alias: str) -> None:
    """A shared property head replaces the energy fitting and its defaults."""
    head = {"type": "property", "property_name": "gap"}
    config = expand_model_preset(
        {
            "preset": preset,
            "type_map": ["O", "H"],
            "descriptor": "backbone:0",
            "bridging_method": "nlh",
            "bridging_clamp": 0.65,
            "bridging_support": 2,
            "shared_dict": {"backbone": {"type": alias, "seed": 23}, "output": head},
            "model_dict": {"energy": {}, "gap": {"fitting_net": "output"}},
        }
    )
    processed, _ = preprocess_shared_params(config)
    energy = processed["model_dict"]["energy"]
    prop = processed["model_dict"]["gap"]
    assert energy["descriptor"] == prop["descriptor"]
    assert prop["descriptor"]["type"] == get_model_preset(preset)["descriptor"]["type"]
    assert energy["bridging_method"] == prop["bridging_method"] == "nlh"
    assert energy["bridging_support"] == prop["bridging_support"] == 2
    assert energy["bridging_clamp"] == prop["bridging_clamp"] == 0.65
    assert energy["fitting_net"]["vacuum_ref"]
    assert prop["fitting_net"] == head
    resolved = normalize_model(prop)
    assert resolved == normalize_model(resolved)
    assert resolved["fitting_net"]["resnet_dt"]
    prop["fitting_net"]["resnet_dt"] = False
    assert not normalize_model(prop)["fitting_net"]["resnet_dt"]


@pytest.mark.cpu_ci
def test_multi_task_branches_expand_with_shared_references() -> None:
    model = {
        "preset": "dpa4.5-mini-v20261111",
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"type": "dpa4", "rcut": 6.0},
        },
        "model_dict": {
            "water_1": {
                "type_map": "type_map",
                "descriptor": "descriptor",
                "fitting_net": {"seed": 2},
            },
            "water_2": {
                "preset": "dpa4.5-neo-v20261111",
                "type_map": "type_map",
            },
        },
    }
    expanded = expand_model_preset(model)
    assert "preset" not in expanded
    # The shared descriptor is the mini descriptor with the explicit keys on top.
    mini = get_model_preset("dpa4.5-mini-v20261111")
    assert expanded["shared_dict"]["descriptor"] == {**mini["descriptor"], "rcut": 6.0}
    assert expanded["shared_dict"]["type_map"] == ["O", "H"]

    water_1 = expanded["model_dict"]["water_1"]
    assert "preset" not in water_1
    assert water_1["type"] == "dpa4"
    # Shared-dict references are kept for the multi-task preprocessing.
    assert water_1["type_map"] == "type_map"
    assert water_1["descriptor"] == "descriptor"
    assert water_1["fitting_net"] == {**mini["fitting_net"], "seed": 2}

    water_2 = expanded["model_dict"]["water_2"]
    assert "preset" not in water_2
    assert water_2["type_map"] == "type_map"
    assert water_2["descriptor"]["l_schedule"] == [2, 2, 3]
    assert water_2["descriptor"]["n_focus"] == 2


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("family", "version", "options"),
    [
        (
            "dpa4",
            "v20260820",
            {"edge_norm": True, "sandwich_norm": [False, True, True, False]},
        ),
        (
            "dpa4",
            "v20260911",
            {
                "edge_norm": [False, False, True],
                "sandwich_norm": [True, False, True, False],
                "env_exp": 5,
                "basis_type": "gaussian/fix",
            },
        ),
        (
            "dpa4.5",
            "v20261111",
            {
                "edge_norm": [False, False, True],
                "sandwich_norm": [True, False, True, False],
                "env_exp": 5,
                "basis_type": "gaussian/fix",
                "density_floor": 8.0,
                "readout_norm": True,
                "parity": True,
                "kmax": 0,
                "message_node_so3": False,
                "add_chg_spin_ebd": True,
                "default_chg_spin": [0.0, 1.0],
            },
        ),
        ("dpa4c", "v20260901", {"basis_type": "bessel"}),
        ("dpa4c", "v20260911", {"basis_type": "gaussian/fix"}),
        (
            "dpa4c",
            "v20261111",
            {"basis_type": "gaussian/fix", "density_floor": 8.0},
        ),
    ],
)
def test_version_descriptor_options(family: str, version: str, options: dict) -> None:
    """Each generation selects its own radial basis and normalization policy."""
    name = f"{family}-nano-{version}"
    model = normalize_model(expand_model_preset({"preset": name}))
    assert {key: model["descriptor"][key] for key in options} == options
    descriptor = "dpa4c" if family == "dpa4c" else "dpa4"
    fitting = "ener" if family == "dpa4c" else "dpa4_ener"
    assert model["descriptor"]["type"] == descriptor
    assert model["fitting_net"]["type"] == fitting
    assert model["fitting_net"]["vacuum_ref"] is (version == "v20261111")


@pytest.mark.cpu_ci
def test_duo_preset_adds_one_block_to_its_grade() -> None:
    single = get_model_preset("dpa4c-mini-v20261111")
    duo = get_model_preset("dpa4c-mini-duo-v20261111")
    assert duo == {**single, "descriptor": {**single["descriptor"], "n_blocks": 2}}


@pytest.mark.cpu_ci
def test_preset_type_order_and_runtime_settings() -> None:
    # Architecture grades share the element order. Training controls
    # remain user choices, independent of the selected grade.
    for name, preset in MODEL_PRESETS.items():
        assert preset["type_map"] == list(PERIODIC_TABLE), name
        assert "bridging_method" not in preset, name
        for region in ("descriptor", "fitting_net"):
            assert {"seed", "sel", "trainable"}.isdisjoint(preset[region]), name


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "preset,shared_type_map",
    [("dpa4.5-nano-v20261111", False), ("dpa4c-nano-v20261111", True)],
)
def test_multi_task_preset_passes_shared_param_preprocessing(
    preset: str, shared_type_map: bool
) -> None:
    """The expansion runs before multi-task preprocessing and argument check."""
    nano = get_model_preset(preset)
    model = {
        "preset": preset,
        "descriptor": "embedding",
        "shared_dict": {"embedding": {"type": nano["descriptor"]["type"], "rcut": 6.0}},
        "model_dict": {
            "water_1": {"fitting_net": {"seed": 1}},
            "water_2": {"fitting_net": {"seed": 2}},
        },
    }
    if shared_type_map:
        model["type_map"] = "elements"
        model["shared_dict"]["elements"] = ["O", "H"]
    processed, shared_links = resolve_model_input(model)
    assert set(shared_links) == {"embedding"}
    for branch in processed["model_dict"].values():
        assert branch.get("type", "standard") == nano.get("type", "standard")
        assert branch["type_map"] == (
            ["O", "H"] if shared_type_map else list(PERIODIC_TABLE)
        )
        assert branch["descriptor"] == nano["descriptor"]
        assert branch["fitting_net"]["neuron"] == nano["fitting_net"]["neuron"]
    config = _multi_task_input(processed, {"type": "ener"})
    config["training"]["model_prob"] = {"water_1": 0.5, "water_2": 0.5}
    normalized = normalize(config)
    assert set(normalized["model"]["model_dict"]) == {"water_1", "water_2"}


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("type_map", "valid"),
    [
        (["O", "H"], True),
        ("other_type_map", True),
        (["H", "O"], False),
        (["O", "C"], False),
        (None, False),
    ],
)
def test_multi_task_checks_resolved_type_maps(
    type_map: list[str] | str | None, valid: bool
) -> None:
    model = {
        "shared_dict": {"type_map": ["O", "H"], "other_type_map": ["O", "H"]},
        "model_dict": {
            "a": {"type_map": "type_map"},
            "b": {"type_map": type_map} if type_map is not None else {},
        },
    }
    if valid:
        processed, _ = preprocess_shared_params(model)
        for branch in processed["model_dict"].values():
            assert branch["type_map"] == ["O", "H"]
    else:
        with pytest.raises(ValueError, match="same type_map"):
            preprocess_shared_params(model)


@pytest.mark.cpu_ci
def test_multi_task_top_level_regions_are_branch_defaults() -> None:
    model = {
        "preset": "dpa4.5-nano-v20261111",
        "descriptor": {"rcut": 7.0, "seed": 17},
        "fitting_net": {"seed": 3},
        "shared_dict": {"type_map": ["O", "H"]},
        "model_dict": {
            "water_1": {"type_map": "type_map"},
            "water_2": {
                "preset": "dpa4.5-mini-v20261111",
                "type_map": "type_map",
                "descriptor": {"rcut": 5.0},
            },
        },
    }
    expanded = expand_model_preset(model)
    water_1 = expanded["model_dict"]["water_1"]
    assert water_1["descriptor"]["seed"] == 17
    assert water_1["descriptor"]["rcut"] == 7.0
    assert water_1["descriptor"]["l_schedule"] == [1, 2]
    nano = get_model_preset("dpa4.5-nano-v20261111")
    assert water_1["fitting_net"] == {**nano["fitting_net"], "seed": 3}
    # A branch entry replaces the top-level default as a whole.
    water_2 = expanded["model_dict"]["water_2"]
    assert "seed" not in water_2["descriptor"]
    assert water_2["descriptor"]["rcut"] == 5.0
    assert water_2["descriptor"]["l_schedule"] == [1, 2, 2]
    assert water_2["fitting_net"]["seed"] == 3
    # Preset expansion consumes model defaults before shared parameters resolve.
    assert "descriptor" not in expanded
    assert "preset" not in expanded
    processed, _ = preprocess_shared_params(expanded)
    assert "descriptor" not in processed


@pytest.mark.cpu_ci
def test_shared_dict_entries_take_the_top_level_preset_as_base() -> None:
    model = {
        "preset": "dpa4.5-nano-v20261111",
        "shared_dict": {
            "type_map": ["O", "H"],
            "descriptor": {"trainable": False, "seed": 42},
            "shared_fit": {"dim_case_embd": 2, "seed": 42},
            "unreferenced": {"rcut": 5.0},
        },
        "model_dict": {
            "water_1": {
                "type_map": "type_map",
                "descriptor": "descriptor:1",
                "fitting_net": "shared_fit",
            },
            "water_2": {
                "preset": "dpa4.5-mini-v20261111",
                "type_map": "type_map",
                "descriptor": "descriptor",
            },
        },
    }
    expanded = expand_model_preset(model)
    nano = get_model_preset("dpa4.5-nano-v20261111")
    shared = expanded["shared_dict"]
    # Referenced entries: preset region plus the run-specific keys; a shared
    # level suffix in the reference does not change the entry it names.
    assert shared["descriptor"] == {
        **nano["descriptor"],
        "trainable": False,
        "seed": 42,
    }
    assert shared["shared_fit"] == {
        **nano["fitting_net"],
        "dim_case_embd": 2,
        "seed": 42,
    }
    # Entries nobody references and the type map are left as written.
    assert shared["unreferenced"] == {"rcut": 5.0}
    assert shared["type_map"] == ["O", "H"]
    # A branch-level preset shapes only that branch's own regions.
    water_2 = expanded["model_dict"]["water_2"]
    assert water_2["descriptor"] == "descriptor"
    assert water_2["fitting_net"]["neuron"] == [0]
    # Without a top-level preset the shared dictionary is untouched.
    branch_only = {
        "shared_dict": {"type_map": ["O"], "descriptor": {"rcut": 5.0}},
        "model_dict": {
            "a": {
                "preset": "dpa4.5-nano-v20261111",
                "type_map": "type_map",
                "descriptor": "descriptor",
            }
        },
    }
    assert expand_model_preset(branch_only)["shared_dict"] == branch_only["shared_dict"]


@pytest.mark.cpu_ci
def test_shared_descriptor_has_one_definition_inside_and_outside_hybrids() -> None:
    name = "dpa4c-nano-v20261111"
    descriptor = get_model_preset(name)["descriptor"]
    hybrid = {"type": "hybrid", "list": [descriptor, "emb:0"]}
    model = {
        "preset": name,
        "type_map": ["O", "H"],
        "shared_dict": {"emb": {"type": "dpa4c", "seed": 7}},
        "model_dict": {"a": {"descriptor": hybrid}, "b": {"descriptor": hybrid}},
    }
    original, _ = resolve_model_input(model)
    task = original["model_dict"]["a"]
    assert task["descriptor"]["list"][1] == {**descriptor, "seed": 7}
    model["model_dict"]["c"] = {"descriptor": "emb"}
    expanded, links = resolve_model_input(model)
    assert expanded["model_dict"]["a"] == task
    assert links["emb"].links == (
        SharedReference("a", "descriptor", 1, 0),
        SharedReference("b", "descriptor", 1, 0),
        SharedReference("c", "descriptor", None, 0),
    )

    # Without a saved declaration, every occurrence identifies the same
    # shared component even if the task stores it at a different position.
    del expanded["shared_dict"]
    restored = expand_model_preset(model, recorded=expanded)
    assert restored["shared_dict"] == original["shared_dict"]
    expanded["model_dict"]["c"]["descriptor"]["rcut"] = 4.0
    with pytest.raises(ValueError, match=r"different defaults.*emb"):
        expand_model_preset(model, recorded=expanded)
    model["shared_dict"]["emb"]["rcut"] = descriptor["rcut"]
    assert expand_model_preset(model, recorded=expanded) == restored


@pytest.mark.cpu_ci
def test_shared_fitting_requires_an_unambiguous_default() -> None:
    name = "dpa4.5-nano-v20261111"
    model = {
        "type_map": ["O", "H"],
        "descriptor": "backbone",
        "shared_dict": {
            "backbone": get_model_preset(name)["descriptor"],
            "readout": {"seed": 7},
        },
        "model_dict": {
            "a": {"preset": name, "fitting_net": "readout"},
            "b": {"preset": "dpa4c-nano-v20261111", "fitting_net": "readout"},
        },
    }
    with pytest.raises(ValueError, match="Specify the fitting type"):
        resolve_model_input(model)
    model["shared_dict"]["readout"]["type"] = "dpa4_ener"
    processed, _ = resolve_model_input(model)
    for task in processed["model_dict"].values():
        assert normalize_model(task)["fitting_net"]["type"] == "dpa4_ener"


@pytest.mark.cpu_ci
def test_multi_task_shared_settings_match_inline_entries() -> None:
    """A branch that names a shared `spin` or `preset_out_bias` entry is
    processed as the branch that writes the entry out.
    """
    spin = {"scheme": "native", "use_spin": ["O"]}
    bias = {"energy": "omat24"}

    def preprocess(spin_entry: dict | str, bias_entry: dict | str) -> tuple[dict, dict]:
        plain = {
            "descriptor": "descriptor",
            "fitting_net": {"seed": 1},
            "preset_out_bias": bias_entry,
        }
        magnetic = {**plain, "spin": spin_entry}
        model = {
            "preset": "dpa4.5-nano-v20261111",
            "type_map": ["O", "H"],
            "shared_dict": {"descriptor": {"rcut": 6.0}, "spin": spin, "bias": bias},
            "model_dict": {"a": magnetic, "b": magnetic, "c": plain},
        }
        return resolve_model_input(copy.deepcopy(model))

    def normalized_branches(model: dict) -> dict:
        config = _multi_task_input(model, {})
        return normalize(config)["model"]["model_dict"]

    shared, shared_links = preprocess("spin", "bias")
    inline, _ = preprocess(spin, bias)
    # Only the networks are linked; every branch owns a copy of a setting.
    assert set(shared_links) == {"descriptor"}
    branches = shared["model_dict"]
    assert branches["a"]["spin"] == branches["b"]["spin"] == spin
    assert branches["a"]["spin"] is not branches["b"]["spin"]
    assert "spin" not in branches["c"]
    assert branches["c"]["preset_out_bias"] == bias
    assert normalized_branches(shared) == normalized_branches(inline)


@pytest.mark.cpu_ci
def test_multi_task_bridging_overrides() -> None:
    """Each task can override or disable the model-wide bridging method."""
    shared = {"type_map": "type_map", "descriptor": "descriptor"}
    model = {
        "preset": "dpa4c-neo-v20261111",
        "bridging_method": "nlh",
        "shared_dict": {"type_map": ["O", "H"], "descriptor": {"seed": 1}},
        "model_dict": {
            "default": shared,
            "none": {**shared, "bridging_method": "none"},
            "zbl": {**shared, "bridging_method": "zbl"},
        },
    }
    expanded = expand_model_preset(model)
    assert "bridging_method" not in expanded
    processed, shared_links = preprocess_shared_params(expanded)
    assert set(shared_links) == {"descriptor"}
    config = _multi_task_input(processed, {"type": "ener"})
    config["training"]["model_prob"] = dict.fromkeys(processed["model_dict"], 1.0 / 3.0)
    normalized = normalize(config)["model"]["model_dict"]
    for key, method in (("default", "nlh"), ("none", "none"), ("zbl", "zbl")):
        assert expanded["model_dict"][key]["bridging_method"] == method
        assert normalized[key]["bridging_method"] == method


@pytest.mark.cpu_ci
@pytest.mark.parametrize("preset", ["dpa4c-mini-v20261111", "dpa4.5-nano-v20261111"])
def test_property_task_inherits_bridge_settings(preset: str) -> None:
    task = {
        "preset": preset,
        "type_map": ["O", "H"],
        "descriptor": {"seed": 7},
        "fitting_net": {
            "type": "property",
            "property_name": "virial",
            "neuron": [16, 16, 32],
        },
    }
    contact = {"bridging_method": "nlh", "bridging_clamp": 0.65, "bridging_support": 2}
    branches, _ = preprocess_shared_params(
        expand_model_preset({"model_dict": {"virial": task}, **contact})
    )
    assert branches["model_dict"]["virial"] == expand_model_preset({**task, **contact})
