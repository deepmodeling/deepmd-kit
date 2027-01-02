# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import json
import subprocess
import sys
import textwrap
from dataclasses import (
    replace,
)
from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.cli.inspection import (
    Node,
)
from deepmd.cli.main import (
    main,
)
from deepmd.deploy.manifest import (
    Entry,
    Manifest,
    TensorSpec,
    frame_inputs,
)
from deepmd.deploy.package import (
    write,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.sharing import (
    SharedGroup,
    SharedReference,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from deepmd.pretrained.registry import (
    MODEL_REGISTRY,
)
from tests.cases.model_inputs.se_a import (
    model_params,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)


def test_serialization_tree() -> None:
    layer = torch.nn.Linear(2, 3, dtype=torch.float64)
    model = torch.nn.Sequential(layer, layer)
    expected = textwrap.dedent("""\
        Sequential (size=18)
        └──0, 1 -> Linear (size=9)
           ├──weight -> Parameter torch.float64 (3, 2) (size=6)
           └──bias -> Parameter torch.float64 (3,) (size=3)""")
    assert str(Node.from_module(model)) == expected


@pytest.mark.usefixtures("isolated_logging")
def test_show_deployment_without_torch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A CPU host can list a CUDA program without importing the device runtime."""
    entries = tuple(
        Entry(
            entry_id=name,
            device="cuda",
            boundary="open",
            layout="padded",
            frame_count=1,
            slot_count=2,
            inputs=frame_inputs("float64", periodic=False),
            outputs=(TensorSpec("energy", "float64", (), "eV"),),
            program=f"data/deepmd/programs/{name}.pt2",
            size=1,
            torch_version="2.13.0",
        )
        for name in ("second", "first")
    )
    path = tmp_path / "model.pt2"
    domain = replace(
        entries[0],
        layout="domain",
        inputs=frame_inputs("float64", periodic=False, candidates=True),
        edge_count=0,
        exchange={"energy": "frame_sum"},
    )
    write(
        path,
        Manifest("model", "water", ("O", "H"), 6.0, (domain, entries[1])),
        (b"A", b"B"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from deepmd.cli.main import main; main(); assert 'torch' not in sys.modules",
            "show",
            str(path),
            "--json",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    fields = json.loads(result.stdout)["tasks"]["water"]
    assert fields["type-map"] == ["O", "H"]
    deployment = fields["deployment"]
    assert deployment["cutoff"] == 6.0
    assert deployment["entries"][0]["exchange"] == {"energy": "frame_sum"}
    assert [entry["entry_id"] for entry in deployment["entries"]] == ["second", "first"]
    main(["show", str(path), "deployment", "--task", "water", "-v", "ERROR"])
    text = capsys.readouterr().out
    for field in ("device=cuda", "dtype=float64", "name=energy", "boundary=open"):
        assert field in text
    with pytest.raises(ValueError, match="deployed task"):
        main(["show", str(path), "--task", "other"])
    with pytest.raises(ValueError, match=r"Expected \.pt"):
        main(["show", str(path), "size"])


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


@pytest.mark.usefixtures("isolated_logging")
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


@pytest.mark.usefixtures("isolated_logging")
def test_recorded_tasks(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An observed element can have zero bias and a nonzero bias proves no coverage."""
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    # Unversioned pt_expt tasks stored each model beneath a compiler wrapper.
    state = TaskModels(models, params).state_dict()
    state["_extra_state"].pop("model_version")
    state["_extra_state"].pop("references", None)
    for key in tuple(state):
        if key.startswith("model."):
            _, task, field = key.split(".", 2)
            state[f"model.{task}.original_model.{field}"] = state.pop(key)
    for head in models:
        prefix = f"model.{head}."
        state[prefix + "compiled_forward_lower._orig_mod._param_constant0"] = (
            torch.zeros(1)
        )
        state[prefix + "_task_bias_atom_e"] = torch.zeros(1)
    torch.save({"model": state}, path)
    record = torch.load(path, map_location="cpu", weights_only=True)
    recorded = record["model"]["_extra_state"]["model_params"]["model_dict"]
    expected = copy.deepcopy(params["model_dict"])
    for task in expected.values():
        task["descriptor"].update(precision="float64", set_davg_zero=False)
    assert recorded == expected
    main(["show", path, "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "multitask": True,
        "tasks": recorded,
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
    del record["model"]["_extra_state"]["shared_links"]
    torch.save(record, path)
    main(["show", path, "size", "--json"])
    assert json.loads(capsys.readouterr().out)["size"]["total"] is None
    with pytest.raises(ValueError, match="missing"):
        main(["show", path, "--task", "missing", "--json"])


@pytest.mark.usefixtures("isolated_logging")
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


@pytest.mark.usefixtures("isolated_logging")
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
