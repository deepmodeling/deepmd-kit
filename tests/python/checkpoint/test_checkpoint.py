# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import logging
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch
from dargs.dargs import (
    ArgumentKeyError,
)

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
)
from deepmd.checkpoint import (
    read,
    write,
)
from deepmd.checkpoint.tasks import (
    TaskDirectory,
    decode_group,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.sharing import (
    SharedReference,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.infer import (
    open_session,
)
from deepmd.train.prepare.inheritance import (
    apply_checkpoint_defaults,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)
from deepmd.train.session.input import (
    normalize,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.compositions.long_range import _config as long_range_model_config
from tests.cases.data.paths import (
    REFERENCE,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
    activate_blocks,
)
from tests.cases.model_inputs.se_a import (
    _build_model_and_params,
    model_params,
)
from tests.cases.training.config import (
    single_species_input,
)


def test_pt_expt_network_aliases(tmp_path: Path) -> None:
    """A copied alias may agree with its layer but never override it."""
    state = torch.load(
        REFERENCE / "pt_expt" / "hybrid.pt", map_location="cpu", weights_only=True
    )["model"]
    key = next(name for name in state if "._module_networks." in name)
    alias = key.replace("._module_networks.", "._networks.")
    state[alias] = state[alias].clone()
    path = tmp_path / "source.pt"
    torch.save(state, path)
    source = TrainingSource.from_path(str(path), mode="finetune")
    assert alias not in source.model_state
    torch.testing.assert_close(source.model_state[key], state[key])
    state[alias].add_(1)
    torch.save(state, path)
    with pytest.raises(ValueError, match="Conflicting checkpoint weights"):
        TrainingSource.from_path(str(path), mode="finetune")


def test_pt_expt_versioned_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored options and omitted defaults survive removal of the installed preset."""
    from deepmd.dpmodel.definition.presets import (
        MODEL_PRESETS,
    )

    name = "dpa4c-nano-v20261111"
    params = {"preset": name, "type_map": ["H", "O"]}
    model = build(params)
    state = TaskModels({"full": model, "partial": build(params)}).state_dict()
    extra = state["_extra_state"]
    extra.pop("model_version")
    branches = extra["model_params"]["model_dict"]
    branches["full"]["preset"] = name
    branches["full"]["descriptor"]["rcut"] = 5.0
    branches["partial"] = {**params, "model_branch_alias": ["Default"]}
    path = tmp_path / "preset.pt"
    torch.save(state, path)
    monkeypatch.delitem(MODEL_PRESETS, name)
    source = read(path)
    assert source.tasks.resolve() == "partial"
    assert source.restore("full").get_rcut() == 5.0
    assert source.restore("partial").get_rcut() == model.get_rcut()
    for branch in source.definition["model_dict"].values():
        assert "preset" not in branch


@pytest.mark.parametrize(
    "options",
    [{"type": "se_atten_v2"}, {"type": "dpa1", "tebd_input_mode": "strip"}],
)
def test_pt_expt_attention_mode(tmp_path: Path, options: dict[str, str]) -> None:
    """The v3 boolean takes precedence even over the fixed se_atten_v2 mode."""
    geometry = {"rcut": 4.0, "rcut_smth": 0.5, "sel": 4, "attn_layer": 0}
    definition = {
        "type_map": ["C", "N"],
        "descriptor": {"type": "se_atten", **geometry},
        "fitting_net": {},
    }
    state = TaskModels(build(definition)).state_dict()
    extra = state["_extra_state"]
    extra.pop("model_version")
    extra["model_params"]["descriptor"] = {
        **geometry,
        **options,
        "stripped_type_embedding": False,
    }
    path = tmp_path / "source.pt"
    torch.save(state, path)
    source = read(path)
    descriptor = source.definition["descriptor"]
    assert "stripped_type_embedding" not in descriptor
    assert descriptor["tebd_input_mode"] == "concat"
    assert descriptor["smooth_type_embedding"]
    assert not descriptor["set_davg_zero"]
    assert source.restore().get_descriptor().se_atten.tebd_input_mode == "concat"


def test_pt_expt_dos_bias(tmp_path: Path) -> None:
    """Only bias_atom_e contributes to the pt_expt DOS prediction."""
    params = model_params()
    params["fitting_net"] = {"type": "dos", "numb_dos": 3, "neuron": [8]}
    state = TaskModels(build(params).cpu()).state_dict()
    state["_extra_state"].pop("model_version")
    prefix = "model.Default.atomic_model.fitting_net."
    bias = state[prefix + "bias_atom_e"]
    bias[0, 1] = 3.0
    state[prefix + "bias_dos"] = torch.ones_like(bias)
    path = tmp_path / "dos.pt"
    torch.save(state, path)
    restored = read(path).restore().cpu().get_fitting_net()
    torch.testing.assert_close(restored.bias_atom_e, bias)
    assert "bias_dos" not in restored.state_dict()

    del state[prefix + "bias_atom_e"]
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="bias_atom_e"):
        read(path).restore()


def test_pt_expt_scalar_les_width(tmp_path: Path) -> None:
    """Decode a v3 scalar LES width into its 1D axis and reject it in v4."""
    config = long_range_model_config("les")
    config["long_range"]["kernel"]["precision"] = "float64"
    model = build(config).cpu()
    state = TaskModels(model, config).state_dict()
    key = "model.Default.atomic_model.long_range.kernel.log_alpha"
    assert state[key].shape == (1,)
    assert state[key].dtype == torch.float64
    scalar = torch.tensor(float(np.log(0.5)), dtype=torch.float64)
    state[key] = scalar
    path = tmp_path / "les.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match=r"log_alpha.*\(1,\).*\(\)"):
        read(path).restore()
    state["_extra_state"].pop("model_version")
    torch.save(state, path)
    restored = read(path).restore()
    actual = restored.atomic_model.long_range.kernel.log_alpha
    assert isinstance(actual, torch.nn.Parameter)
    assert actual.shape == (1,)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual.cpu(), scalar.reshape(1), atol=0, rtol=0)


def test_hybrid_requires_saved_slot_cutoff(tmp_path: Path) -> None:
    """A missing component definition in a current archive is not a v3 default."""
    original = torch.load(
        REFERENCE / "pt_expt" / "hybrid.pt", map_location="cpu", weights_only=True
    )
    term = original["model"]["_extra_state"]["model_params"]
    model = {
        "type": "linear_ener",
        "type_map": term["type_map"],
        "weights": "sum",
        "models": [term],
    }
    state = TaskModels({"cn": build(model)}, {"model_dict": {"cn": model}}).state_dict()
    branch = state["_extra_state"]["model_params"]["model_dict"]["cn"]
    assert branch["models"][0]["descriptor"].pop("_slot_cutoff") == "child"
    path = tmp_path / "incomplete.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match=r"cn.*models\[0\]\.descriptor\._slot_cutoff"):
        TrainingSource.from_path(str(path), mode="finetune")


def test_checkpoint_requires_exact_case_for_ambiguous_tasks() -> None:
    """Ignore case only when all matching aliases refer to one task."""
    tasks = {"A": {"model_branch_alias": ["Water", "WATER"]}}
    directory = TaskDirectory({"model_dict": tasks})
    assert directory.resolve("water") == "A"

    tasks["A"]["model_branch_alias"] = ["Water", "default"]
    assert directory.resolve() == "A"
    tasks["B"] = {"model_branch_alias": ["WATER", "DEFAULT"]}
    with pytest.raises(ValueError, match="ambiguous"):
        directory.resolve()
    assert directory.resolve("Water") == "A"
    assert directory.resolve("WATER") == "B"
    with pytest.raises(ValueError, match="ambiguous"):
        directory.resolve("water", require_explicit=True)


def test_property_head_restores_only_omitted_settings(
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """A selected head inherits archived defaults without changing the source."""
    script = {
        "shared_dict": {"properties": {"type": "property"}},
        "model_dict": {
            "shared": {"fitting_net": "properties:1"},
            "inline": {
                "model_branch_alias": ["water"],
                "fitting_net": {"type": "property"},
            },
            "explicit": {
                "fitting_net": {"type": "property", "distinguish_types": True}
            },
            "energy": {
                "fitting_net": {"type": "ener"},
                "info": {"fitting_net": {"type": "property"}},
            },
        },
        "models": [{"fitting_net": {"type": "property"}}],
    }
    path = tmp_path / "heads.pt"
    torch.save({"_extra_state": {"model_params": script}}, path)
    with caplog.at_level(logging.WARNING, logger="deepmd.checkpoint.definition"):
        source = read(path)
        selected = source.tasks.definition(source.tasks.resolve("water"))

    assert selected["task"] == "inline"
    assert "model_branch_alias" not in selected
    assert source.tasks.resolve("water") == "inline"
    assert selected["fitting_net"]["distinguish_types"] is False
    assert source.definition["shared_dict"]["properties"]["distinguish_types"] is False
    branches = source.definition["model_dict"]
    assert branches["explicit"]["fitting_net"]["distinguish_types"] is True
    assert "distinguish_types" not in branches["energy"]["fitting_net"]
    assert branches["energy"]["info"] == script["model_dict"]["energy"]["info"]
    assert source.definition["models"][0]["fitting_net"]["distinguish_types"] is False
    assert "distinguish_types" not in script["model_dict"]["inline"]["fitting_net"]
    assert len(caplog.records) == 1
    assert "distinguish_types" in caplog.text
    assert "share output statistics" in caplog.text


def test_checkpoint_defaults_preserve_explicit_config(
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpoint_params = {
        "fitting_net": {"type": "property", "property_name": "foo"},
    }
    model_params = {
        "fitting_net": {"type": "property", "property_name": "foo"},
    }

    with caplog.at_level(logging.WARNING, logger="deepmd.checkpoint.definition"):
        apply_checkpoint_defaults(model_params, checkpoint_params)

    assert model_params["fitting_net"]["distinguish_types"] is False
    assert len(caplog.records) == 1
    assert "distinguish_types" in caplog.text
    assert "share output statistics" in caplog.text

    caplog.clear()
    explicit_params = {
        "fitting_net": {
            "type": "property",
            "property_name": "foo",
            "distinguish_types": True,
        },
    }
    with caplog.at_level(logging.WARNING, logger="deepmd.checkpoint.definition"):
        apply_checkpoint_defaults(explicit_params, checkpoint_params)

    assert explicit_params["fitting_net"]["distinguish_types"] is True

    # An explicit mode in a weight source does not replace fresh input defaults.
    apply_checkpoint_defaults(checkpoint_params, model_params)
    assert "distinguish_types" not in checkpoint_params["fitting_net"]
    apply_checkpoint_defaults(checkpoint_params, model_params, restart=True)
    assert checkpoint_params["fitting_net"]["distinguish_types"] is False
    apply_checkpoint_defaults(explicit_params, model_params, restart=True)
    assert explicit_params["fitting_net"]["distinguish_types"] is True
    assert not caplog.records


def test_checkpoint_rejects_external_model_references(tmp_path: Path) -> None:
    """Every task must be self-contained, including unselected terms."""
    reference = {"type": "frozen", "model_file": "missing.pt"}
    external = {"type": "linear_ener", "models": [reference]}
    tasks = {"model_dict": {"energy": {}, "other": external}}
    path = tmp_path / "weights.pt"
    for params, wrapped in ((reference, False), (tasks, True)):
        state = {"_extra_state": {"model_params": params}}
        torch.save({"model": state} if wrapped else state, path)
        with pytest.raises(ValueError, match="type='frozen'"):
            read(path)


def test_charge_survives_selection_and_initialization(tmp_path: Path) -> None:
    """Selected weights retain the default condition of their own task."""
    config = _compressed_config(32)
    config["descriptor"].update(
        n_blocks=2, add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0]
    )
    charged = {
        **config,
        "model_branch_alias": ["ion"],
        "descriptor": {**config["descriptor"], "default_chg_spin": [2.0, 3.0]},
    }
    model = build(config).cpu().eval()
    descriptor = model.get_descriptor()
    activate_blocks(descriptor)
    with torch.no_grad():
        descriptor.charge_spin_embedding.network.layers[-1].w.fill_(0.1)
    neutral = build(config).cpu().eval()
    neutral.load_state_dict(model.state_dict())
    state = TaskModels(
        {"charged": model, "neutral": neutral},
        {
            "model_dict": {
                "charged": {**config, "model_branch_alias": ["ion"]},
                "neutral": config,
            }
        },
    )
    descriptor.default_chg_spin[:] = [2.0, 3.0]
    path = str(tmp_path / "heads.pt")
    torch.save({"model": state.state_dict()}, path)
    source = TrainingSource.from_path(path, mode="finetune")
    selected, _, name = source.select_finetune_head("ion")
    restored, _ = selected.restore_finetune_model(name)
    initialized = build(charged).cpu()
    TrainingSource.from_path(path, mode="init").restore_weights(
        TaskModels({"charged": initialized, "neutral": build(config)})
    )
    frames = AtomicFrames(np.array([[0.0, 0, 0], [1.0, 0, 0]]), [0, 1])
    outputs = ("energy", "force", "virial")

    def evaluate(
        source: str | torch.nn.Module, task: str | None = None
    ) -> ModelOutputs:
        with open_session(source, task=task, device="cpu") as session:
            return session.predict(frames, outputs=outputs)

    expected = evaluate(model)
    delta = evaluate(path, "neutral")["energy"] - expected["energy"]
    assert abs(delta.item()) > 1e-5
    for actual in (evaluate(path, "ion"), evaluate(restored), evaluate(initialized)):
        for key in outputs:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_task_names_do_not_classify_weights() -> None:
    """Only a component path can identify type tables or expert parameters."""
    names = ("mapping_list", "task_bias", "expert_router")
    models = TaskModels({name: _build_model_and_params()[0] for name in names})
    state = models.state_dict()
    source = TrainingSource("source.pt", "init", {}, state)
    source.restore_weights(models)
    for name in names:
        key = next(
            k for k in state if k.startswith(f"model.{name}.") and k.endswith(".w")
        )
        value = state.pop(key)
        with pytest.raises(ValueError, match=key):
            source.restore_weights(models)
        state[key] = value


def test_pt_expt_shared_tasks(tmp_path: Path) -> None:
    """Shared descriptors require equal copies but allow task-local references."""
    params = model_params()
    params["fitting_net"]["vacuum_ref"] = True
    tasks = {
        "assigned": {**params, "preset_out_bias": {"energy": [1.0, 2.0]}},
        "fitted": {**params, "model_branch_alias": ["Default"], "task": None},
    }
    models = build(
        {
            "shared_dict": {"features": params["descriptor"]},
            "model_dict": {
                key: {**data, "descriptor": "features"} for key, data in tasks.items()
            },
        }
    )
    assigned, fitted = models.values()
    assert next(assigned.get_descriptor().parameters()) is next(
        fitted.get_descriptor().parameters()
    )
    assert next(assigned.get_fitting_net().parameters()) is not next(
        fitted.get_fitting_net().parameters()
    )
    state = models.state_dict()
    extra = state["_extra_state"]
    assert "train_infos" not in extra
    extra["train_infos"] = {"step": 7, "lr": 0.001}
    models.load_state_dict(state)
    assert "train_infos" not in models.state_dict()["_extra_state"]
    extra.pop("model_version")
    references = extra.pop("references")
    # v3 saves the request even when no preset activates the subtraction.
    extra["model_params"]["model_dict"] = tasks
    path = tmp_path / "source.pt"
    torch.save(state, path)
    source = read(path)
    current = tmp_path / "current.pt"
    write(current, source.state)
    restored = read(current)
    assert restored.tasks.names == source.tasks.names
    assert restored.shared_links == source.shared_links
    assert restored.tasks.resolve() == "fitted"
    assert "task" not in restored.definition["model_dict"]["fitted"]
    for name, model in restored.restore_tasks().items():
        assert model.get_fitting_net().vacuum_ref == (name == "assigned")

    key = next(name for name in references if name.endswith(".w"))
    state[key] = state[key] + 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="Conflicting shared tensors"):
        read(path).restore_tasks()

    extra.pop("shared_links")
    torch.save(state, path)
    write(current, read(path).restore_tasks())
    assert read(current).shared_links is None


def test_shared_checkpoint_round_trip(tmp_path: Path) -> None:
    """A task may reference an unselected owner's weights but own its readout."""
    params = model_params()
    model = build(params)
    models = {"source": model, "target": build(params), "peer": build(params)}
    for name in ("target", "peer"):
        models[name].atomic_model.descriptor = model.get_descriptor()
    models["target"].get_fitting_net().load_state_dict(
        model.get_fitting_net().state_dict()
    )
    path = tmp_path / "shared.pt"
    write(path, models)
    packed = torch.load(path, map_location="cpu", weights_only=True)["model"]
    assert "train_infos" not in packed["_extra_state"]
    assert not any(
        key.startswith("model.target.atomic_model.descriptor.") for key in packed
    )
    source = read(path)
    assert source.tasks.names == tuple(models)
    assert source.restore("target").definition["task"] == "target"
    selected = source.restore_tasks(["peer", "target"])
    assert list(selected) == ["peer", "target"]
    assert next(selected["peer"].get_descriptor().parameters()) is next(
        selected["target"].get_descriptor().parameters()
    )
    full = source.restore_tasks()
    for field in ("descriptor", "fitting_net"):
        original = getattr(model.atomic_model, field)
        peers = [getattr(task.atomic_model, field) for task in full.values()]
        for values in zip(
            original.parameters(), *(peer.parameters() for peer in peers), strict=True
        ):
            expected, owner, target, other = values
            torch.testing.assert_close(expected, target)
            if field == "descriptor":
                assert owner is target is other
            else:
                assert owner is not target
    alias = next(iter(packed["_extra_state"]["references"]))
    refs = packed["_extra_state"]["references"]
    refs["model.unknown.weight"] = refs[alias]
    torch.save(packed, path)
    with pytest.raises(ValueError, match="Invalid checkpoint tensor reference"):
        read(path)
    del refs["model.unknown.weight"]
    refs[alias] = "model.missing"
    torch.save(packed, path)
    with pytest.raises(ValueError, match="Invalid checkpoint tensor reference"):
        read(path)


def test_reject_legacy_pt_and_unknown_model_versions(tmp_path: Path) -> None:
    """The file suffix alone cannot identify a pt_expt parameter layout."""
    path = tmp_path / "source.pt"
    state = torch.load(
        REFERENCE / "pt_expt" / "trained.pt", map_location="cpu", weights_only=True
    )["model"]
    state["model.Default.atomic_model.fitting_net.nets.networks.0.layers.0.matrix"] = (
        torch.ones(1)
    )
    torch.save(state, path)
    with pytest.raises(ValueError, match="legacy PT layer"):
        read(path)
    state["_extra_state"]["model_version"] = 42
    torch.save(state, path)
    with pytest.raises(ValueError, match="model version 42"):
        read(path)


def test_checkpoint_with_single_precision_interface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Task increments and type embeddings retain the writer's parameter dtype."""
    import subprocess
    import sys

    monkeypatch.setenv("DP_INTERFACE_PREC", "low")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
from deepmd.checkpoint import write
from deepmd.dpmodel import build

torch.manual_seed(1)
write("moe.pt", build({
    "type_map": ["H", "O"],
    "descriptor": {
        "type": "dpa1", "sel": 4, "rcut": 4.0, "rcut_smth": 0.5,
        "neuron": [3, 6], "axis_neuron": 2, "attn": 4, "attn_layer": 0,
        "precision": "float64",
    },
    "fitting_net": {
        "type": "ener", "neuron": [8, 8], "precision": "default",
        "moe": {"n_experts": 0, "element": False},
    },
}))
write("embedding.pt", build({
    "preset": "dpa4c-nano-v20261111",
    "type_map": ["H", "O"],
    "descriptor": {"precision": "default"},
}))
""",
        ],
        cwd=tmp_path,
        check=True,
    )
    for filename, component, key in (
        ("moe.pt", "fitting_net", "task_weight.0"),
        ("embedding.pt", "descriptor", "type_embedding.adam_type_embedding"),
    ):
        path = tmp_path / filename
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        options = state["_extra_state"]["model_params"][component]
        assert options["precision"] == "float32"
        name = f"atomic_model.{component}.{key}"
        expected = state[f"model.Default.{name}"]
        assert expected.dtype == torch.float32
        for declaration in ("float32", "default", "float64"):
            options["precision"] = declaration
            fixture = tmp_path / f"{declaration}-{filename}"
            torch.save(state, fixture)
            source = read(fixture)
            if declaration == "float64":
                with pytest.raises(ValueError, match=r"torch.float64"):
                    source.restore()
                continue
            restored = source.restore()
            torch.testing.assert_close(
                restored.get_parameter(name).cpu(), expected, rtol=0, atol=0
            )


def test_failed_write_preserves_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate staged values before replacing a readable model."""
    model = build(model_params())
    path = tmp_path / "snapshot.pt"
    write(path, model)
    before = path.read_bytes()
    state = read(path).state
    key = next(name for name in state if name.endswith(".w"))
    weight = state.pop(key)
    with pytest.raises(ValueError, match="missing required tensors"):
        write(path, state)
    assert path.read_bytes() == before

    state[key] = weight.to(torch.int32)
    malformed = tmp_path / "malformed.pt"
    torch.save({"model": state}, malformed)
    with pytest.raises(ValueError, match=r"torch\.int32"):
        read(malformed).restore()
    with pytest.raises(ValueError, match=r"torch\.int32"):
        TrainingSource.load(init_model=str(malformed)).restore_weights(
            TaskModels(model)
        )
    with pytest.raises(ValueError, match=r"torch\.int32"):
        write(path, state)
    assert path.read_bytes() == before

    state[key] = torch.full_like(weight, torch.inf)
    with pytest.raises(ValueError, match="non-finite"):
        write(path, state)
    assert path.read_bytes() == before

    save = torch.save

    def wrong_model(payload: dict, staged: str) -> None:
        save({"model": {}}, staged)

    monkeypatch.setattr(torch, "save", wrong_model)
    with pytest.raises(ValueError, match="differs from the supplied snapshot"):
        write(path, model)
    assert before == path.read_bytes()
    read(path).restore()


@pytest.mark.parametrize("declared", [False, True])
def test_repeated_hybrid_reference(tmp_path: Path, declared: bool) -> None:
    """A selected branch retains its aliases even if their first owner is absent."""
    params = model_params()
    tasks = build(
        {
            "shared_dict": {"a": params["descriptor"], "b": params["descriptor"]},
            "model_dict": {
                name: {**params, "descriptor": {"type": "hybrid", "list": items}}
                for name, items in (("owner", ["a", "b"]), ("peer", ["a", "b", "a"]))
            },
        }
    )
    path = tmp_path / "shared.pt"
    write(path, tasks if declared else dict(tasks.items()))
    source = read(path)
    single = source.restore("peer")
    projected = tmp_path / "projected.pt"
    write(projected, single)
    for model in (
        single,
        source.restore_tasks(["peer"])["peer"],
        read(projected).restore(),
    ):
        for dtype in (torch.float32, torch.float64):
            model.to(dtype=dtype)
            a, b, repeated = model.get_descriptor().descrpt_list
            assert next(a.parameters()) is next(repeated.parameters())
            assert next(a.parameters()) is not next(b.parameters())
            assert a.davg is repeated.davg and a.dstd is repeated.dstd
            assert a.davg is not b.davg


def test_shared_reference_checkpoint_roundtrip() -> None:
    """Hybrid positions and partial sharing survive the serialized field name."""
    link = {
        "model_key": "task",
        "shared_type": "descriptor_hybrid_1",
        "shared_level": "1",
    }
    owner = {"model_key": "owner", "shared_type": "descriptor", "shared_level": 0}
    group = decode_group({"links": [link, owner]})
    assert group.links == (
        SharedReference("task", "descriptor", 1, 1),
        SharedReference("owner", "descriptor"),
    )
    assert group.record("DescrptDPA1") == {
        "type": "DescrptDPA1",
        "links": [{**link, "shared_level": 1}, owner],
    }
    for invalid in (True, -1):
        with pytest.raises(ValueError, match="sharing level"):
            decode_group({"links": [{**link, "shared_level": invalid}]})


@pytest.mark.cpu_ci
def test_training_input_and_checkpoint_precision(tmp_path: Path) -> None:
    """An archived execution option is invalid in a training definition."""
    import torch

    from deepmd.checkpoint import (
        read,
    )
    from deepmd.train.progress.checkpoint import (
        TrainingSource,
    )

    data = single_species_input({"systems": "dataset"})
    data["model"].update(type="dpa4", descriptor={"type": "dpa4", "use_amp": False})
    data["training"].update(enable_tf32=False, enable_amp="bf16")
    data["learning_rate"] = {"start_lr": 1e-3}
    with pytest.raises(ArgumentKeyError, match="use_amp"):
        normalize(data)

    model = copy.deepcopy(data["model"])
    model.update(use_compile=False, enable_tf32=True, data_stat_full=False, lora=None)
    checkpoint = tmp_path / "model.pt"
    torch.save({"_extra_state": {"model_params": model}}, checkpoint)
    state = read(checkpoint).state
    archived = state["_extra_state"]["model_params"]
    for mode in ("init", "finetune"):
        source = TrainingSource(str(checkpoint), mode, archived, state)
        with pytest.raises(ArgumentKeyError, match="use_amp"):
            resolve_training(data, source, use_pretrain_script=True)
    del data["model"]["descriptor"]["use_amp"]
    assert archived == data["model"]
    settings = normalize(data)["training"]
    assert settings["enable_tf32"] is False
    assert settings["enable_amp"] == "bf16"
    model["lora"] = {"rank": 2}
    torch.save({"_extra_state": {"model_params": model}}, checkpoint)
    with pytest.raises(ValueError, match="LoRA"):
        read(checkpoint)
