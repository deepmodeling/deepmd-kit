# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training input documentation."""

import json

import pytest

from deepmd.cli.main import (
    main,
)


@pytest.mark.parametrize("multi_task", [False, True])
@pytest.mark.usefixtures("isolated_logging")
def test_training_input_json(
    capsys: pytest.CaptureFixture[str],
    multi_task: bool,
) -> None:
    args = ["doc-train-input", "--out-type", "json"]
    if multi_task:
        args.append("--multi-task")
    main(args)
    reference = capsys.readouterr().out
    assert "numb_steps" in reference and "num_steps" not in reference
    assert "momentum" in reference and "muon_momentum" not in reference
    fields = {arg["name"]: arg for arg in json.loads(reference)}
    assert ("model_dict" in fields["model"]["sub_fields"]) == multi_task
    assert ("data_dict" in fields["training"]["sub_fields"]) == multi_task
