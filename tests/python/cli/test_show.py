# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspection of training checkpoints through every shared show attribute."""

import copy
import json
from pathlib import (
    Path,
)

import numpy as np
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
from deepmd.infer import (
    DeepPot,
)

from ...cases.training.checkpoints import (
    _build_model_and_params,
    _save_multitask_checkpoint,
    _save_pt_checkpoint,
    _save_pt_checkpoint_compiled,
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
    _, params = _build_model_and_params()
    params["type_map"] = ["H", "O"]
    first = copy.deepcopy(params)
    first["info"] = {"observed_type": ["H"]}
    second = copy.deepcopy(params)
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


@pytest.mark.parametrize("compiled", [False, True])
def test_multitask_show_all_attributes(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    compiled: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    _save_multitask_checkpoint(models, params, path, compiled=compiled)
    with caplog.at_level("INFO", logger="deepmd.cli.show"):
        show(INPUT=path, ATTRIBUTES=ATTRIBUTES)
    for text in [
        "Available model branches",
        "type_map",
        "descriptor parameter",
        "fitting_net parameter",
        "Observed types",
        "Model serialization tree of branch first",
        "Model serialization tree of branch second",
    ]:
        assert text in caplog.text
    counts = []
    for head, model in models.items():
        with DeepPot(path, head=head) as evaluator:
            size = evaluator.get_model_size()
            assert size["total"] == sum(p.numel() for p in model.parameters())
            assert size["descriptor"] == sum(
                p.numel() for p in model.atomic_model.descriptor.parameters()
            )
            assert size["fitting-net"] == sum(
                p.numel() for p in model.atomic_model.fitting_net.parameters()
            )
            expected = ["H"] if head == "first" else ["O"]
            assert evaluator.get_observed_types() == {
                "type_num": 1,
                "observed_type": expected,
            }
            np.testing.assert_equal(evaluator.serialize(), model.serialize())
            counts.append(size["total"])
    assert counts[0] != counts[1], "The fixture must detect counting the wrong branch"
    totals = [
        message
        for message in caplog.messages
        if message.startswith("Parameters in total:")
    ]
    assert totals == [f"Parameters in total: {count:,}" for count in counts]


@pytest.mark.parametrize("compiled", [False, True])
def test_single_task_show_attributes(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    compiled: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    models, params = inspection_models
    path = str(tmp_path / "single.pt")
    save = _save_pt_checkpoint_compiled if compiled else _save_pt_checkpoint
    save(models["second"], params["model_dict"]["second"], path)
    with caplog.at_level("INFO", logger="deepmd.cli.show"):
        show(INPUT=path, ATTRIBUTES=[a for a in ATTRIBUTES if a != "model-branch"])
    assert "Parameter counts:" in caplog.text
    assert "Observed types: ['O']" in caplog.text
    assert "Model serialization tree:" in caplog.text
    with pytest.raises(RuntimeError, match="requires a multitask model"):
        show(INPUT=path, ATTRIBUTES=["model-branch"])


def test_show_json_uses_recorded_task(
    tmp_path: Path,
    inspection_models: tuple[dict, dict],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI resolves aliases and reports the selected weights in JSON."""
    models, params = inspection_models
    path = str(tmp_path / "multi.pt")
    script = copy.deepcopy(params)
    script["model_dict"]["second"]["model_branch_alias"] = ["water"]
    _save_multitask_checkpoint(models, script, path, compiled=True)

    main(["show", path, "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "multitask": True,
        "tasks": script["model_dict"],
    }
    main(["show", path, "size", "observed-type", "--task", "water", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert list(report["tasks"]) == ["second"]
    fields = report["tasks"]["second"]
    expected = sum(p.numel() for p in models["second"].parameters())
    assert fields["size"]["total"] == expected
    assert fields["observed-type"] == ["O"]
    with pytest.raises(ValueError, match="missing"):
        main(["show", path, "--task", "missing", "--json"])
