# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for PyTorch checkpoint compatibility helpers."""

import logging
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)
from deepmd.execution.checkpoint import (
    apply_pt_checkpoint_defaults,
    read_checkpoint,
    select_checkpoint_head,
)
from deepmd.infer import (
    DeepPot,
)
from deepmd.train.progress.checkpoint import (
    TrainingSource,
)

from ...cases.models.dpa4c import (
    _compressed_config,
    activate_blocks,
)
from ...cases.paths import (
    REFERENCE,
)
from ...cases.training.checkpoints import (
    _build_model_and_params,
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
    state = ModelState(
        {"cn": get_model(model)}, {"model_dict": {"cn": model}}
    ).state_dict()
    branch = state["_extra_state"]["model_params"]["model_dict"]["cn"]
    assert branch["models"][0]["descriptor"].pop("_slot_cutoff") == "child"
    path = tmp_path / "incomplete.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match=r"cn.*models\[0\]\.descriptor\._slot_cutoff"):
        TrainingSource.from_path(str(path), mode="finetune")


def test_checkpoint_requires_exact_case_for_ambiguous_tasks() -> None:
    """Ignore case only when all matching aliases refer to one task."""
    tasks = {"A": {"model_branch_alias": ["Water", "WATER"]}}
    state = {"_extra_state": {"model_params": {"model_dict": tasks}}}
    assert select_checkpoint_head(state, "water").params["task"] == "A"

    tasks["A"]["model_branch_alias"] = ["Water"]
    tasks["B"] = {"model_branch_alias": ["WATER"]}
    assert select_checkpoint_head(state, "Water").params["task"] == "A"
    assert select_checkpoint_head(state, "WATER").params["task"] == "B"
    with pytest.raises(ValueError, match="ambiguous"):
        select_checkpoint_head(state, "water", require_head=True)


def test_property_head_restores_only_omitted_settings(
    caplog: pytest.LogCaptureFixture,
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
    state = {"_extra_state": {"model_params": script}}
    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        selected = select_checkpoint_head(state, "water")

    assert selected.params["task"] == "inline"
    assert selected.params["fitting_net"]["distinguish_types"] is False
    assert selected.script["shared_dict"]["properties"]["distinguish_types"] is False
    branches = selected.script["model_dict"]
    assert branches["explicit"]["fitting_net"]["distinguish_types"] is True
    assert "distinguish_types" not in branches["energy"]["fitting_net"]
    assert branches["energy"]["info"] == script["model_dict"]["energy"]["info"]
    assert selected.script["models"][0]["fitting_net"]["distinguish_types"] is False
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

    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        apply_pt_checkpoint_defaults(model_params, checkpoint_params)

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
    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        apply_pt_checkpoint_defaults(explicit_params, checkpoint_params)

    assert explicit_params["fitting_net"]["distinguish_types"] is True

    # An explicit mode in a weight source does not replace fresh input defaults.
    apply_pt_checkpoint_defaults(checkpoint_params, model_params)
    assert "distinguish_types" not in checkpoint_params["fitting_net"]
    apply_pt_checkpoint_defaults(checkpoint_params, model_params, restart=True)
    assert checkpoint_params["fitting_net"]["distinguish_types"] is False
    apply_pt_checkpoint_defaults(explicit_params, model_params, restart=True)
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
            read_checkpoint(str(path))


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
    model = get_model(charged).cpu().eval()
    descriptor = model.get_descriptor()
    activate_blocks(descriptor)
    with torch.no_grad():
        descriptor.charge_spin_embedding.network.layers[-1].w.fill_(0.1)
    neutral = get_model(config).cpu().eval()
    neutral.load_state_dict(model.state_dict())
    state = ModelState(
        {"charged": model, "neutral": neutral},
        {"model_dict": {"charged": charged, "neutral": config}},
    )
    path = str(tmp_path / "heads.pt")
    torch.save({"model": state.state_dict()}, path)
    source = TrainingSource.from_path(path, mode="finetune")
    selected, _, name = source.select_finetune_head("ion")
    restored, _ = selected.restore_finetune_model(name)
    initialized = get_model(charged).cpu()
    TrainingSource.from_path(path, mode="init").restore_weights(
        ModelState({"charged": initialized, "neutral": get_model(config)})
    )
    coordinates = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])

    def evaluate(source: object, head: str | None = None) -> tuple[np.ndarray, ...]:
        with DeepPot(
            source,
            head=head,
            device="cpu",
            auto_batch_size=False,
            neighbor_graph_method="dense",
        ) as potential:
            return potential.eval(coordinates, None, [0, 1])

    expected = evaluate(model)
    assert abs((evaluate(path, "neutral")[0] - expected[0]).item()) > 1e-5
    for actual in (evaluate(path, "ion"), evaluate(restored), evaluate(initialized)):
        for value, target in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(value, target)


def test_task_names_do_not_classify_weights() -> None:
    """Only a component path can identify type tables or expert parameters."""
    names = ("mapping_list", "task_bias", "expert_router")
    models = ModelState({name: _build_model_and_params()[0] for name in names})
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
