# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation and backend visibility."""

import json

import pytest
from dargs import (
    Argument,
)

from deepmd.entrypoints.doc import (
    doc_train_input,
)
from deepmd.utils import (
    argcheck,
)


@pytest.mark.parametrize("multi_task", [False, True])
def test_training_input_json(
    capsys: pytest.CaptureFixture[str], multi_task: bool
) -> None:
    doc_train_input(out_type="json", multi_task=multi_task)
    fields = {arg["name"]: arg for arg in json.loads(capsys.readouterr().out)}
    assert ("model_dict" in fields["model"]["sub_fields"]) == multi_task
    assert ("data_dict" in fields["training"]["sub_fields"]) == multi_task


def test_backend_visibility(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, backend in {
        "first": argcheck.BackendDocumentation("First"),
        "hidden": argcheck.BackendDocumentation("Hidden", visible=False),
        "last": argcheck.BackendDocumentation("Last"),
    }.items():
        monkeypatch.setitem(argcheck.BACKEND_DOCUMENTATION, name, backend)
    label = argcheck.supported_backends("last", "hidden", "first", "last")
    assert label.index("First") < label.index("Last")
    assert label.count("Last") == 1
    assert "Hidden" not in label
    assert argcheck.supported_backends("hidden") == ""
    with pytest.raises(ValueError):
        argcheck.supported_backends("missing")


def test_nested_plugin_defaults() -> None:
    """One definition serves all nested uses without sharing mutable defaults."""
    plugins = argcheck.ArgsPlugin()
    revision = 0

    @plugins.register("leaf", alias=["legacy"])
    def fields() -> list[Argument]:
        nonlocal revision
        revision += 1
        return [Argument("items", list, optional=True, default=[revision])]

    @plugins.register("parent")
    def parent() -> Argument:
        return Argument("parent", dict, [plugins.get_argument("leaf")])

    leaf, nested = plugins.get_all_argument()
    assert leaf.alias == ("legacy",)
    direct = leaf.normalize_value({})
    child = nested.normalize_value({"leaf": {}})["leaf"]
    assert direct == child == {"items": [1]}
    direct["items"].append(0)
    assert child["items"] == [1]
    assert plugins.get_argument("leaf").normalize_value({}) == {"items": [2]}
