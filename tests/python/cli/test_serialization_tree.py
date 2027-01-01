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

import pytest
import torch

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
