# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation."""

import json
import logging

import pytest

from deepmd.cli.main import (
    main,
)


@pytest.mark.parametrize("multi_task", [False, True])
def test_training_input_json(
    capsys: pytest.CaptureFixture[str],
    multi_task: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = ["doc-train-input", "--out-type", "json"]
    if multi_task:
        args.append("--multi-task")
    monkeypatch.setattr(logging.getLogger("deepmd"), "handlers", [])
    main(args)
    fields = {arg["name"]: arg for arg in json.loads(capsys.readouterr().out)}
    assert ("model_dict" in fields["model"]["sub_fields"]) == multi_task
    assert ("data_dict" in fields["training"]["sub_fields"]) == multi_task
