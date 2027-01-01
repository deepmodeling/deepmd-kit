# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for normalized training arguments."""

import copy
from typing import (
    Any,
)

import pytest
from dargs import (
    Argument,
)
from dargs.dargs import (
    ArgumentError,
    ArgumentKeyError,
    ArgumentTypeError,
)

from deepmd.config.arguments.plugin import (
    ArgsPlugin,
    ComponentVariant,
    argument_scope,
)
from deepmd.config.arguments.training import (
    training_args,
)
from deepmd.config.compat import (
    drop_inert_checkpoint_options,
    migrate_training_input,
)
from deepmd.config.input import (
    normalize,
)
from deepmd.config.multi_task import (
    SharedGroup,
    SharedReference,
    preprocess_shared_params,
)
from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.config.training import (
    resolve_full_validation_start_step,
)
from deepmd.dpmodel.descriptor import (
    BaseDescriptor,
)
from deepmd.train.tasks import (
    iter_training_task_configs,
)
from deepmd.train.workflow import (
    resolve_training,
)


def test_amp_schedule() -> None:
    argument = training_args()
    values = argument.normalize_value(
        {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    )
    assert values["enable_amp"] is None
    invalid_ratio = {**values, "enable_amp": "fp16:1.1"}
    with pytest.raises(ValueError, match=r"training\.enable_amp"):
        argument.check_value(invalid_ratio, strict=True)
    with pytest.raises(ValueError, match=r"training\.enable_amp"):
        argument.check({"training": invalid_ratio}, strict=True)
    assert AmpSchedule.parse(None).cutoff_step(17) == 0
    assert AmpSchedule.parse("BF16").cutoff_step(2**54 + 1) == 2**54 + 1
    assert AmpSchedule.parse("Fp16:0.85").cutoff_step(17) == 14
    assert AmpSchedule.parse("bf16:0").cutoff_step(17) == 0
    assert AmpSchedule.parse("bf16:0.57").cutoff_step(10000) == 5700
    assert resolve_full_validation_start_step(0.57, 10000) == 5700
    assert resolve_full_validation_start_step(0.85, 17) == 14
    assert AmpSchedule.parse("fp16").cutoff_step(0) == 0
    for invalid in (
        "",
        "fp32",
        "half",
        "fp16:",
        "bf16:1:1",
        "bf16:inf",
        "fp16:nan",
        "fp16:-0.1",
        "bf16:1.01",
        True,
    ):
        with pytest.raises(ValueError, match=r"training\.enable_amp"):
            normalize({"training": {"enable_amp": invalid}})


def test_checkpoint_defaults() -> None:
    argument = training_args()
    values = argument.normalize_value(
        {
            "numb_steps": 1,
            "max_ckpt_keep": 7,
            "training_data": {"systems": "dataset"},
        }
    )
    argument.check_value(values, strict=True)
    assert values["ema_ckpt_keep"] is None
    assert values["reset_data_progress"] is False


def test_reset_data_progress_requires_a_boolean() -> None:
    argument = training_args()
    base = {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    for reset in (True, False):
        values = argument.normalize_value({**base, "reset_data_progress": reset})
        argument.check_value(values, strict=True)
        assert values["reset_data_progress"] is reset

    for invalid in (None, 0, "true"):
        values = argument.normalize_value({**base, "reset_data_progress": invalid})
        with pytest.raises(ArgumentTypeError, match="reset_data_progress"):
            argument.check_value(values, strict=True)


def test_task_sampling_modes() -> None:
    argument = training_args(multi_task=True)
    values = {
        "numb_steps": 1,
        "data_dict": {
            key: {"training_data": {"systems": "dataset"}}
            for key in ("first", "second")
        },
    }
    normalized = argument.normalize_value(values)
    argument.check_value(normalized, strict=True)
    assert "task_sampling" not in normalized
    for mode in ("synchronized", "independent"):
        normalized = argument.normalize_value({**values, "task_sampling": mode})
        argument.check_value(normalized, strict=True)
        assert normalized["task_sampling"] == mode

    for invalid in ("uniform", "", None, 1):
        normalized = argument.normalize_value({**values, "task_sampling": invalid})
        with pytest.raises(ArgumentError, match="task_sampling"):
            argument.check_value(normalized, strict=True)


@pytest.mark.parametrize("mode", ["synchronized", "independent"])
def test_task_sampling_requires_multiple_tasks(mode: str) -> None:
    data = {"systems": "dataset"}
    config = _training_input(data)
    config["training"]["task_sampling"] = mode
    with pytest.raises(ValueError, match="task_sampling requires at least two tasks"):
        normalize(config)

    config["model"] = {"model_dict": {"first": config["model"]}}
    config["training"] = {
        "data_dict": {"first": {"training_data": data}},
        "numb_steps": 1,
        "task_sampling": mode,
    }
    with pytest.raises(ValueError, match="at least two tasks"):
        normalize(config, multi_task=True)


def _training_input(data: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": {
            "type_map": ["H"],
            "descriptor": {"type": "se_e2_a", "sel": [1]},
            "fitting_net": {},
        },
        "training": {"numb_steps": 1, "training_data": data},
    }


def test_multitask_descriptor_defaults() -> None:
    """YAML aliases preserve sharing links and independent task defaults."""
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
    models = normalize(config, multi_task=True)["model"]["model_dict"]
    models["first"]["descriptor"]["exclude_types"].append([0, 0])
    second = models["second"]["descriptor"]
    assert second["exclude_types"] == []
    assert BaseDescriptor(ntypes=1, **second).get_ntypes() == 1

    # YAML aliases share containers, but the model type determines each head.
    first, second = config["model"]["model_dict"].values()
    first.update(type="dpa4", descriptor={"type": "dpa4"})
    second["fitting_net"] = first["fitting_net"]
    for order in (tasks, tasks[::-1]):
        config["model"]["model_dict"] = {
            key: config["model"]["model_dict"][key] for key in order
        }
        models = normalize(config, multi_task=True)["model"]["model_dict"]
        assert models["first"]["fitting_net"]["type"] == "dpa4_ener"
        assert models["second"]["fitting_net"]["type"] == "ener"
    assert first["fitting_net"] == {}
    first["model_branch_alias"] = ["second"]
    with pytest.raises(ValueError, match="already belongs"):
        normalize(config, multi_task=True)


def test_stored_dpa4_input_preserves_training_controls() -> None:
    """Discard inert defaults from saved inputs without changing training precision."""
    defaults = {
        "data_stat_full": False,
        "srtab_add_bias": True,
        "use_compile": False,
        "enable_tf32": True,
        "lora": None,
    }
    source = _training_input({"systems": "dataset"})
    source["model"].update(type="dpa4", descriptor={"type": "dpa4"}, **defaults)
    source["training"].update(acc_freq=1, enable_tf32=False)

    normalized = normalize(source)
    assert defaults.keys().isdisjoint(normalized["model"])
    assert "acc_freq" not in normalized["training"]
    assert normalized["training"]["enable_tf32"] is False

    source["model"]["enable_tf32"] = False
    source["training"]["enable_tf32"] = True
    with pytest.raises(ArgumentKeyError, match="enable_tf32"):
        normalize(source)

    drop_inert_checkpoint_options(source["model"])
    inherited = normalize(source)
    assert inherited["model"] == normalized["model"]
    assert inherited["training"]["enable_tf32"] is True

    source["training"]["acc_freq"] = 2
    with pytest.raises(ArgumentKeyError, match="acc_freq"):
        normalize(source)


@pytest.mark.parametrize(
    "kind,option,default,override",
    [
        ("HybridMuon", "flash_muon", True, False),
        ("Adam", "adam_eps", 1e-8, 1e-6),
        ("AdamW", "weight_decay", 0.0, 0.01),
    ],
)
def test_optimizer_round_trip(
    kind: str, option: str, default: bool | float, override: bool | float
) -> None:
    """Saved training inputs preserve both defaults and explicit options."""
    source = _training_input({"systems": "dataset"})
    source["optimizer"] = {"type": kind}
    assert normalize(source)["optimizer"][option] == default
    source["optimizer"][option] = override
    normalized = normalize(source)
    assert normalized["optimizer"][option] == override
    assert normalize(normalized) == normalized
    assert normalize({**source, "validating": {}}) == normalized


def test_optimizer_defaults_and_training_overrides() -> None:
    """Explicit optimizer settings survive input migration and normalization."""
    source = _training_input({"systems": "dataset"})
    defaults = normalize(source)["optimizer"]
    assert defaults == {
        "type": "Adam",
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_eps": 1e-8,
        "weight_decay": 0.0,
    }
    source["optimizer"] = {"adam_beta1": 0.8, "adam_eps": 1e-6}
    source["training"].update(opt_type="AdamW", adam_beta1=0.95)
    migrated = migrate_training_input(source, warning=False)
    assert {"opt_type", "adam_beta1"}.isdisjoint(migrated["training"])
    assert normalize(migrated)["optimizer"] == {
        **defaults,
        "type": "AdamW",
        "adam_beta1": 0.95,
        "adam_eps": 1e-6,
    }


def test_training_coefficients() -> None:
    source = _training_input({"systems": "dataset"})
    for changes in (
        {"optimizer": {"type": "Adam", "adam_eps": 0.0}},
        {"optimizer": {"type": "AdamW", "weight_decay": float("inf")}},
        {"optimizer": {"type": "HybridMuon", "momentum": float("nan")}},
        {"learning_rate": {"start_lr": True}},
        {"learning_rate": {"start_lr": 1e-3, "decay_steps": True}},
        {"validating": {"full_val_start": float("inf")}},
    ):
        with pytest.raises((ValueError, ArgumentError)):
            normalize({**source, **changes})

    for field, value in (
        ("zero_stage", True),
        ("zero_stage", 2),
        ("zero_stage", 3),
        ("ema_decay", False),
        ("ema_ckpt_keep", True),
        ("tensorboard_freq", 0),
        ("tensorboard_freq", True),
    ):
        training = {**source["training"], "tensorboard": True, field: value}
        with pytest.raises((ValueError, ArgumentError), match=field):
            normalize({**source, "training": training})


def test_fitting_widths_and_frame_defaults() -> None:
    source = _training_input({"systems": "dataset"})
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


def test_tensor_and_population_fitting_options() -> None:
    source = _training_input({"systems": "dataset"})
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


def test_charge_embedding_defaults() -> None:
    source = _training_input({"systems": "dataset"})
    descriptor = {"type": "dpa4c", "add_chg_spin_ebd": True}
    source["model"]["descriptor"] = descriptor
    for pair in (None, [-100.0, 0], [99, 99.0]):
        descriptor["default_chg_spin"] = pair
        assert normalize(source)["model"]["descriptor"]["default_chg_spin"] == pair
    for pair in ([0], [0.5, 1], [100, 1], [0, 100]):
        descriptor["default_chg_spin"] = pair
        with pytest.raises(ValueError, match=r"charge|multiplicity"):
            normalize(source)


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


def test_shared_reference_checkpoint_roundtrip() -> None:
    """Hybrid positions and partial sharing survive the serialized field name."""
    link = {
        "model_key": "task",
        "shared_type": "descriptor_hybrid_1",
        "shared_level": "1",
    }
    owner = {"model_key": "owner", "shared_type": "descriptor", "shared_level": 0}
    group = SharedGroup.from_checkpoint({"links": [link, owner]})
    assert group.links == (
        SharedReference("task", "descriptor", 1, 1),
        SharedReference("owner", "descriptor"),
    )
    assert group.to_checkpoint("DescrptDPA1") == {
        "type": "DescrptDPA1",
        "links": [{**link, "shared_level": 1}, owner],
    }
    for invalid in (True, -1):
        with pytest.raises(ValueError, match="sharing level"):
            SharedGroup.from_checkpoint({"links": [{**link, "shared_level": invalid}]})


def test_data_layout_preserves_decay_schedule() -> None:
    from deepmd.train.update.learning_rate import (
        LearningRateExp,
    )

    for interval in ({}, {"decay_steps": 100}, {"decay_steps": 25}):
        rates = {"start_lr": 1e-3, "decay_rate": 0.9, **interval}
        for budget in ("stop_batch", "numb_steps"):
            source = _training_input({"systems": "dataset"})
            source["learning_rate"] = rates
            source["training"] = {"systems": "dataset", budget: 100}
            config, _ = resolve_training(source)
            options = config["learning_rate"]
            assert options.pop("type") == "exp"
            schedule = LearningRateExp(num_steps=100, **options)
            expected = [
                1e-3 * 0.9 ** (step // interval.get("decay_steps", 5000))
                for step in range(100)
            ]
            assert [schedule.value(step) for step in range(100)] == pytest.approx(
                expected
            )


def test_training_groups_normalize_aliases_without_mutating_input() -> None:
    source = _training_input(
        [
            {
                "systems": "first.lmdb",
                "prob": 0.6,
                "auto_prob_style": "prob_sys_size;0:1:1",
            },
            {
                "systems": ["second.lmdb", "third.lmdb"],
                "prob": 0.4,
                "sys_weights": [0.25, 0.75],
                "_comment": "within-group weights",
            },
        ]
    )
    original = copy.deepcopy(source)

    groups = normalize(source)["training"]["training_data"]

    assert source == original
    assert groups[0]["auto_prob"] == "prob_sys_size;0:1:1"
    assert "auto_prob_style" not in groups[0]
    assert groups[1]["auto_prob"] == "prob_sys_size"
    assert groups[1]["sys_probs"] == [0.25, 0.75]
    assert "_comment" not in groups[1]
    assert groups[0]["batch_size"] == groups[1]["batch_size"] == "auto"
    assert [group["prob"] for group in groups] == [0.6, 0.4]


def test_legacy_training_data_preserves_sampling_weights() -> None:
    config = _training_input({"systems": "dataset"})
    training = config["training"]
    del training["training_data"]
    training.update(systems=["a", "b"], sys_prob=[0.8, 0.2])
    group = normalize(migrate_training_input(config, warning=False))["training"][
        "training_data"
    ]
    assert group["systems"] == ["a", "b"]
    assert group["sys_probs"] == [0.8, 0.2]
    assert group["auto_prob"] == "prob_sys_size"
    assert group["batch_size"] == "auto"


@pytest.mark.parametrize(
    "groups,error,reason",
    [
        ([], ValueError, "nonempty list"),
        (
            [{"systems": "dataset", "unknown_option": True}],
            ArgumentKeyError,
            "unknown_option",
        ),
        ([{"systems": "dataset", "prob": -0.1}], ValueError, "non-negative"),
        ([{"systems": "dataset", "prob": 0.6}], ValueError, "remaining probability"),
        ([{"systems": "dataset", "prob": float("nan")}], ValueError, "finite"),
        ([{"systems": "dataset", "auto_prob": "unknown"}], ValueError, "auto_prob"),
        (
            [{"systems": "dataset", "auto_prob": "prob_sys_size;12"}],
            ValueError,
            "start:end:weight",
        ),
        (
            [{"systems": "dataset", "auto_prob": "prob_sys_size;0:1:nan"}],
            ValueError,
            "finite",
        ),
        ([{"systems": "dataset", "sys_probs": [True]}], ValueError, "real numbers"),
        (
            [{"systems": "dataset", "sys_probs": [0.4, 0.2]}],
            ValueError,
            "remaining probability",
        ),
    ],
)
def test_invalid_training_groups_are_rejected(
    groups: list[dict[str, Any]], error: type[Exception], reason: str
) -> None:
    with pytest.raises(error, match=reason):
        normalize(_training_input(groups))


def test_named_data_group_error_path() -> None:
    tasks = ("first", "second")
    source = _training_input({"systems": "a"})
    source["model"] = {"model_dict": dict.fromkeys(tasks, source["model"])}
    data = {"systems": "a"}
    source["training"] = {
        "numb_steps": 1,
        "data_dict": {name: {"training_data": [data, data]} for name in tasks},
    }
    groups = source["training"]["data_dict"]["second"]["training_data"]
    for field in ("systems", "prob", "min_pair_dist"):
        groups[1] = {} if field == "systems" else {**data, field: "bad"}
        with pytest.raises(
            ArgumentError, match=f"training/data_dict/second/training_data/1.*{field}"
        ):
            normalize(source, multi_task=True)


def test_nested_plugin_defaults() -> None:
    """One definition serves all nested uses without sharing mutable defaults."""
    plugins = ArgsPlugin()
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

    leaf, nested = plugins.get_all_argument()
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


def test_discovered_argument_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    plugins = ArgsPlugin()
    field = Argument("model", dict, sub_variants=[ComponentVariant(plugins)])
    restricted = Argument(
        "model",
        dict,
        sub_variants=[ComponentVariant(plugins, allowed=lambda tag: tag != "energy")],
    )

    def load(tag: str) -> bool:
        assert tag == "e"

        @plugins.register("energy")
        def energy() -> Argument:
            return Argument("energy", dict, alias=["e"])

        return True

    monkeypatch.setattr("deepmd.config.arguments.plugin.load_component", load)
    assert field.normalize_value({"type": "e"}) == {"type": "energy"}
    assert field.normalize_value({"type": "e"}) == {"type": "energy"}
    with pytest.raises(ArgumentError, match="invalid choice"):
        restricted.normalize_value({"type": "e"})
    with pytest.raises(ValueError, match="Duplicate"):
        plugins.register("e")(list)


@pytest.mark.parametrize(
    "task_names", [None, ("only",), ("Default",), ("first", "second")]
)
def test_omitted_loss_resolves_independent_energy_defaults(
    task_names: tuple[str, ...] | None,
) -> None:
    """Omitting loss or loss_dict resolves the default ener objective per task."""
    data = {"training_data": {"systems": ["dataset"]}}
    model: dict[str, Any] = {"preset": "dpa4c-nano-v20261111"}
    training: dict[str, Any] = {"numb_steps": 10}
    if task_names is None:
        training.update(data)
    else:
        model["model_dict"] = {name: {} for name in task_names}
        training["data_dict"] = {name: copy.deepcopy(data) for name in task_names}
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }
    explicit = copy.deepcopy(config)
    if task_names is None:
        explicit["loss"] = {}
    else:
        explicit["loss_dict"] = {name: {} for name in task_names}

    resolved, _ = resolve_training(copy.deepcopy(config))
    expected, _ = resolve_training(explicit)
    assert resolved == expected

    tasks = list(iter_training_task_configs(resolved))
    assert [task.key for task in tasks] == list(task_names or ("Default",))
    for task in tasks:
        assert task.loss_params["type"] == "ener"
        assert task.loss_params["start_pref_e"] == 0.02
        assert task.loss_params["limit_pref_e"] == 1.0
    if len(tasks) > 1:
        assert tasks[0].loss_params is not tasks[1].loss_params
        resolved["loss_dict"][tasks[0].key]["start_pref_e"] = 5.0
        assert resolved["loss_dict"][tasks[1].key]["start_pref_e"] == 0.02


def test_omitted_single_task_loss_supports_full_validation() -> None:
    """Full validation sees the default energy weights when loss is omitted."""
    config = _training_input({"systems": "train"})
    config["learning_rate"] = {"start_lr": 0.001}
    config["training"]["validation_data"] = {"systems": "valid"}
    config["validating"] = {"full_validation": True}

    normalized, _ = resolve_training(copy.deepcopy(config))
    assert normalized["loss"]["type"] == "ener"
    assert normalized["loss"]["start_pref_e"] == 0.02
    assert normalized["loss"]["limit_pref_e"] == 1.0

    config["validating"]["validation_metric"] = "V:MAE"
    with pytest.raises(ValueError, match="start_pref_v"):
        resolve_training(config)


@pytest.mark.parametrize("task_names", [("only",), ("first", "second")])
def test_explicit_loss_dict_must_still_cover_every_task(
    task_names: tuple[str, ...],
) -> None:
    """An explicit loss_dict cannot omit tasks or supply unknown task names."""
    model = {
        "model_dict": {
            name: {
                "type_map": ["H"],
                "descriptor": {"type": "se_e2_a", "sel": [1]},
                "fitting_net": {},
            }
            for name in task_names
        }
    }
    base = {
        "model": model,
        "training": {
            "numb_steps": 1,
            "data_dict": {
                name: {"training_data": {"systems": "dataset"}} for name in task_names
            },
        },
    }
    for bad_loss_dict, message in (
        ({}, task_names[0]),
        ({"other": {}, **{name: {} for name in task_names[1:]}}, task_names[0]),
        ({**{name: {} for name in task_names}, "extra": {}}, "unknown tasks"),
    ):
        cfg = {**copy.deepcopy(base), "loss_dict": bad_loss_dict}
        with pytest.raises(ValueError, match=message):
            normalize(cfg, multi_task=True)
        with pytest.raises(ValueError, match=message):
            list(iter_training_task_configs(cfg))


@pytest.mark.parametrize(
    "task_names,expected_location",
    [
        (None, "training"),
        (("only",), "training/data_dict/only"),
        (("first", "second"), "training/data_dict/second"),
    ],
)
def test_missing_training_data_is_diagnosed_upfront(
    task_names: tuple[str, ...] | None,
    expected_location: str,
) -> None:
    """Complete inputs reject omitted training_data before task readers open."""
    model: dict[str, Any] = {
        "type_map": ["H"],
        "descriptor": {"type": "se_e2_a", "sel": [1]},
        "fitting_net": {},
    }
    training: dict[str, Any] = {"numb_steps": 1}
    if task_names is not None:
        model = {"model_dict": {name: copy.deepcopy(model) for name in task_names}}
        training["data_dict"] = {
            name: {"training_data": {"systems": "dataset"}} for name in task_names
        }
        del training["data_dict"][task_names[-1]]["training_data"]
    config = {
        "model": model,
        "learning_rate": {"start_lr": 0.001},
        "training": training,
    }

    with pytest.raises(ArgumentKeyError, match=expected_location):
        resolve_training(copy.deepcopy(config))
    with pytest.raises(ValueError, match="training_data is required"):
        list(iter_training_task_configs(config))

    # Partial inputs without a learning rate keep normalizing when data is present,
    # and unchecked normalization still handles fragments without training_data.
    del config["learning_rate"]
    unchecked = normalize(
        copy.deepcopy(config), multi_task=task_names is not None, check=False
    )
    if task_names is None:
        assert unchecked["loss"]["type"] == "ener"
    else:
        assert list(unchecked["loss_dict"]) == list(task_names)


def test_direct_task_iteration_resolves_omitted_multi_task_losses() -> None:
    """Direct task iteration resolves independent ener losses for named branches."""
    config = {
        "model": {"model_dict": {"first": {}, "second": {}}},
        "training": {
            "data_dict": {
                "first": {"training_data": {"systems": "a"}},
                "second": {"training_data": {"systems": "b"}},
            }
        },
    }
    tasks = list(iter_training_task_configs(config))
    assert [task.key for task in tasks] == ["first", "second"]
    assert tasks[0].loss_params["type"] == tasks[1].loss_params["type"] == "ener"
    assert tasks[0].loss_params is not tasks[1].loss_params
