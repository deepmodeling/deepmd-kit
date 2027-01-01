# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspection of tasks, parameter identity and recorded training elements."""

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
from deepmd.config.multi_task import (
    SharedGroup,
    SharedReference,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.tasks import (
    TaskModels,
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

pytestmark = pytest.mark.usefixtures("isolated_logging")


@pytest.fixture
def inspection_models() -> tuple[dict, dict]:
    first = model_params()
    first["type_map"] = ["H", "O"]
    first["descriptor"]["trainable"] = False
    second = copy.deepcopy(first)
    first["info"] = {"observed_type": ["H"]}
    second["model_branch_alias"] = ["water"]
    definitions = {"first": first, "second": second}
    models = {key: build(copy.deepcopy(value)) for key, value in definitions.items()}
    with torch.no_grad():
        for model in models.values():
            model.atomic_model.out_bias[0, 1, 0] = 2.0
    return models, {"model_dict": definitions}


def test_shared_parameters(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Count a frozen backbone once, while two equal fitting networks count twice."""
    models, params = inspection_models
    wrapper = TaskModels(models, params)
    links = tuple(SharedReference(key, "descriptor") for key in models)
    wrapper.share_params(
        {"backbone": SharedGroup(links)}, dict.fromkeys(models, 0.5), resume=True
    )
    path = str(tmp_path / "shared.pt")
    torch.save({"model": wrapper.state_dict()}, path)
    descriptor = models["first"].get_descriptor()
    frozen = sum(p.numel() for p in descriptor.parameters() if not p.requires_grad)
    assert frozen > 0
    assert frozen == sum(p.numel() for p in descriptor.parameters())
    fitting = sum(p.numel() for p in models["first"].get_fitting_net().parameters())
    with kernel_target(torch.device("meta")):
        main(["show", path, "size", "serialization-tree", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["size"]["total"] == frozen + 2 * fitting
    for task in report["tasks"].values():
        assert "descriptor" in task["serialization-tree"]
        assert task["size"] == {
            "descriptor": frozen,
            "fitting-net": fitting,
            "total": frozen + fitting,
        }

    main(["show", path, "-v", "ERROR"])
    text = capsys.readouterr().out
    assert text.index("Task: first") < text.index("Task: second")
    assert "Aliases: water" in text
    assert "Observed types: ['H']" in text
    assert "Observed types: unknown" in text
    assert f"Unique parameters across tasks: {frozen + 2 * fitting:,}" in text

    state = wrapper.state_dict()
    del state["_extra_state"]["shared_links"]
    torch.save(state, path)
    main(["show", path, "size", "--json"])
    assert json.loads(capsys.readouterr().out)["size"] == report["size"]


def test_recorded_tasks(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An observed element can have zero bias and a nonzero bias proves no coverage."""
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    _save_pt_checkpoint(models, params, path, compiled=True)
    main(["show", path, "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "multitask": True,
        "tasks": params["model_dict"],
    }
    main(["show", path, "model-branch", "observed-type", "--json"])
    tasks = json.loads(capsys.readouterr().out)["tasks"]
    assert tasks["first"]["observed-type"] == ["H"]
    assert tasks["second"]["observed-type"] is None
    assert tasks["second"]["model-branch"]["alias"] == ["water"]
    main(["show", path, "observed-type", "--task", "WATER", "--json"])
    assert json.loads(capsys.readouterr().out)["tasks"] == {
        "second": {"observed-type": None}
    }
    record = torch.load(path, map_location="cpu", weights_only=True)
    del record["model"]["_extra_state"]["shared_links"]
    torch.save(record, path)
    main(["show", path, "size", "--json"])
    assert json.loads(capsys.readouterr().out)["size"]["total"] is None
    with pytest.raises(ValueError, match="missing"):
        main(["show", path, "--task", "missing", "--json"])


def test_show_local_prefix(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Selecting a log cannot turn a local filename into a registered model."""
    monkeypatch.chdir(tmp_path)
    models, params = inspection_models
    first = params["model_dict"]["first"]
    first["info"]["observed_type"] = []
    _save_pt_checkpoint(models["first"], first, "local.pt")
    Path("local.pt2").touch()
    monkeypatch.setitem(
        MODEL_REGISTRY, "local.pt", {"filename": "other.pt", "sha256": "", "urls": []}
    )
    for logging_args in ([], ["--log-path", "inspection.log"]):
        main(
            [
                "show",
                "local",
                "type-map",
                "observed-type",
                "descriptor",
                "fitting-net",
                "--json",
                *logging_args,
            ]
        )
        fields = json.loads(capsys.readouterr().out)["tasks"]["Default"]
        assert fields["type-map"] == ["H", "O"]
        assert fields["observed-type"] == []
        assert fields["descriptor"]["type"] == "se_e2_a"
        assert fields["fitting-net"]["type"] == "ener"


def test_single_model_keeps_recorded_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A projected task retains its name and supports structural inspection."""
    params = model_params()
    params["task"] = "water"
    path = str(tmp_path / "task.pt")
    model = build(copy.deepcopy(params))
    _save_pt_checkpoint(model, params, path)
    main(["show", path, "--json"])
    assert list(json.loads(capsys.readouterr().out)["tasks"]) == ["water"]

    def reject_serialization(self: torch.nn.Module) -> None:
        pytest.fail("Structural inspection serialized the model's weights.")

    monkeypatch.setattr(type(model), "serialize", reject_serialization)
    main(["show", path, "serialization-tree", "--task", "Default", "--json"])
    tree = json.loads(capsys.readouterr().out)["tasks"]["water"]["serialization-tree"]
    assert "descriptor" in tree and "Parameter" in tree
