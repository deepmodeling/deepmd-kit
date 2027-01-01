# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspection of training checkpoints through every shared show attribute."""

import copy
import json
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.cli.main import (
    main,
)
from deepmd.cli.show import (
    show,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime.env import (
    DEVICE,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.pretrained.registry import (
    MODEL_REGISTRY,
)

from ...cases.training.checkpoints import (
    _save_pt_checkpoint,
    model_params,
)

ATTRIBUTES = [
    "model-branch",
    "type-map",
    "descriptor",
    "fitting-net",
    "size",
    "observed-type",
    "serialization-tree",
]


@pytest.fixture(scope="module")
def inspection_models() -> tuple[dict, dict]:
    params = model_params()
    params["type_map"] = ["H", "O"]
    first = copy.deepcopy(params)
    first["info"] = {"observed_type": ["H"]}
    second = copy.deepcopy(params)
    second["model_branch_alias"] = ["water"]
    second["fitting_net"]["neuron"] = [4]
    definitions = {"first": first, "second": second}
    models = {
        key: get_model(copy.deepcopy(value)).to(DEVICE).eval()
        for key, value in definitions.items()
    }
    with torch.no_grad():
        for model in models.values():
            model.atomic_model.out_bias[0, 1, 0] = 2.0
    return models, {"model_dict": definitions}


def test_multitask_show_all_attributes(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    _save_pt_checkpoint(models, params, path)
    # Inspection must restore real CPU weights even inside a tracing context.
    with (
        kernel_target(torch.device("meta")),
        caplog.at_level("INFO", logger="deepmd.cli.show"),
    ):
        show(INPUT=path, ATTRIBUTES=ATTRIBUTES)
    assert "Multi-task model" in caplog.messages
    assert "Selected tasks: first, second" in caplog.messages
    assert any(
        line.startswith("second aliases:") and "water" in line
        for line in caplog.messages
    )
    for text in (
        "Type map",
        "Descriptor",
        "Fitting network",
        "first — observed types (1) ['H']",
        "second — observed types (1) ['O']",
        "Observed types across selected tasks (2) ['H', 'O']",
    ):
        assert text in caplog.text
    for head in models:
        assert f"Parameter counts for task {head}:" in caplog.messages
        assert f"Model serialization tree for task {head}:" in caplog.text

    caplog.clear()
    with caplog.at_level("INFO", logger="deepmd.cli.show"):
        show(INPUT=path, ATTRIBUTES=["observed-type"], head="water")
    assert "second — observed types (1) ['O']" in caplog.messages
    assert "across selected tasks" not in caplog.text


def test_single_task_show_attributes(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    caplog: pytest.LogCaptureFixture,
) -> None:
    models, params = inspection_models
    path = str(tmp_path / "single.pt")
    _save_pt_checkpoint(models["second"], params["model_dict"]["second"], path)
    with caplog.at_level("INFO", logger="deepmd.cli.show"):
        show(INPUT=path, ATTRIBUTES=[a for a in ATTRIBUTES if a != "model-branch"])
    assert "Parameter counts:" in caplog.text
    assert "Single-task model" in caplog.messages
    assert "Observed types (1) ['O']" in caplog.messages
    assert "Model serialization tree:" in caplog.text
    with pytest.raises(RuntimeError, match="requires a multitask model"):
        show(INPUT=path, ATTRIBUTES=["model-branch"])


@pytest.mark.usefixtures("isolated_logging")
def test_show_local_prefix_keeps_the_same_file(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Selecting an output log cannot turn a local filename into an alias."""
    monkeypatch.chdir(tmp_path)
    models, params = inspection_models
    _save_pt_checkpoint(models["first"], params["model_dict"]["first"], "local.pt")
    monkeypatch.setitem(
        MODEL_REGISTRY, "local.pt", {"filename": "other.pt", "sha256": "", "urls": []}
    )
    for logging_args in ([], ["--log-path", "inspection.log"]):
        main(["show", "local", "type-map", "--json", *logging_args])
        report = json.loads(capsys.readouterr().out)
        assert report["tasks"]["Default"]["type-map"] == ["H", "O"]


@pytest.mark.usefixtures("isolated_logging")
def test_show_json_uses_recorded_task(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI resolves aliases and reports the selected weights in JSON."""
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    _save_pt_checkpoint(models, params, path, compiled=True)

    main(["show", path, "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "multitask": True,
        "tasks": params["model_dict"],
    }
    main(["show", path, "size", "observed-type", "--json"])
    tasks = json.loads(capsys.readouterr().out)["tasks"]
    assert tasks["first"]["size"]["total"] != tasks["second"]["size"]["total"]
    for head, model in models.items():
        fields = tasks[head]
        assert fields["observed-type"] == (["H"] if head == "first" else ["O"])
        assert fields["size"] == {
            "total": sum(p.numel() for p in model.parameters()),
            "descriptor": sum(
                p.numel() for p in model.atomic_model.descriptor.parameters()
            ),
            "fitting-net": sum(
                p.numel() for p in model.atomic_model.fitting_net.parameters()
            ),
        }
    main(["show", path, "size", "observed-type", "--task", "water", "--json"])
    assert json.loads(capsys.readouterr().out)["tasks"] == {"second": tasks["second"]}
    with pytest.raises(ValueError, match="missing"):
        main(["show", path, "--task", "missing", "--json"])
