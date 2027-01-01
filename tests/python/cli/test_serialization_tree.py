# SPDX-License-Identifier: LGPL-3.0-or-later
"""Serialization tree structure and deployment declarations."""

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

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.deploy.package import (
    Entry,
    Manifest,
    TensorSpec,
    frame_inputs,
    write,
)
from deepmd.inspection import (
    Node,
)


def test_serialization_tree() -> None:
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
    assert str(Node.deserialize(model)) == expected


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
            atom_count=2,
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
