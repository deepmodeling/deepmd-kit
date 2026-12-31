# SPDX-License-Identifier: LGPL-3.0-or-later
"""Inspect a portable model without loading the training backend."""

import json
import textwrap
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)


@pytest.mark.usefixtures("isolated_logging")
def test_serialization_tree(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    layer = {
        "activation_function": "tanh",
        "resnet": True,
        "@variables": {"w": np.full((3, 2), 3.0), "b": np.full((3,), 4.0)},
    }
    model = {"@class": "some_class", "type": "some_type", "layers": [layer, layer]}
    expected = textwrap.dedent("""\
        some_class some_type (size=18)
        └──layers -> ListNode (size=18)
           └──0, 1 -> Node (size=9)""")
    path = str(tmp_path / "model.dp")
    save_dp_model(path, {"model": model})
    main(["show", path, "serialization-tree", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"]["Default"]["serialization-tree"] == expected
