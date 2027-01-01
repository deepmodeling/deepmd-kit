# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exercise training recipes from the common examples directory."""

import shutil
import subprocess
import sys
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.config.input import (
    read_json,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.train.options.data import (
    data_group_configs,
)
from deepmd.train.session.workflow import (
    resolve_training,
)
from tests.cases.data.paths import (
    EXAMPLES,
)

pytestmark = pytest.mark.cpu_ci

_QUICKSTART = EXAMPLES / "quickstart"


@pytest.mark.parametrize(
    "path",
    sorted(
        path
        for group in ("quickstart", "training", "properties")
        for path in (EXAMPLES / group).rglob("*.json")
        if path.name != "e0.json"
    ),
    ids=lambda path: str(path.relative_to(EXAMPLES)),
)
def test_training_example(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve each recipe and locate every task's training and validation data."""
    monkeypatch.chdir(EXAMPLES)
    config = read_json(path)
    tf32 = config["training"].get("enable_tf32", False)
    normalized, _ = resolve_training(config)
    training = normalized["training"]
    if "model_dict" in normalized["model"]:
        assert training["enable_tf32"] == tf32
        for branch in normalized["model"]["model_dict"].values():
            assert "enable_tf32" not in branch

    directory = EXAMPLES
    prepare = path.parent / "prepare.py"
    if prepare.is_file():
        source = Path("datasets/qm9/bands")
        shutil.copytree(EXAMPLES / source, tmp_path / source)
        subprocess.run([sys.executable, str(prepare)], cwd=tmp_path, check=True)
        directory = tmp_path
    tasks = training["data_dict"].values() if "data_dict" in training else (training,)
    for task in tasks:
        groups = list(data_group_configs(task["training_data"]))
        if task.get("validation_data") is not None:
            groups.append(task["validation_data"])
        for group in groups:
            systems = group["systems"]
            for system in [systems] if isinstance(systems, str) else systems:
                assert (directory / system).exists(), (
                    f"System {system!r} does not resolve from {directory}"
                )


def test_explicit_dpa4c_matches_preset() -> None:
    """The two DPA4C recipes describe the same potential on the packaged water frame."""
    import torch

    from deepmd.dpmodel import (
        build,
    )
    from deepmd.execution.geometry.frames import (
        forward_graph,
    )

    preset = read_json(_QUICKSTART / "dpa4c.json")
    explicit = read_json(_QUICKSTART / "dpa4c_explicit.json")
    assert "preset" not in explicit["model"]
    reference = resolve_training(preset)[0]
    actual = resolve_training(explicit)[0]
    assert actual["model"] == reference["model"]
    assert actual["training"]["training_data"] == reference["training"]["training_data"]

    data = EXAMPLES / reference["training"]["training_data"]["systems"][0]
    types = np.loadtxt(data / "type.raw", dtype=np.int64)
    coord = np.load(data / "set.000" / "coord.npy")[:1].reshape(1, -1, 3)
    box = np.load(data / "set.000" / "box.npy")[:1].reshape(1, 3, 3)
    inputs = {
        "coord": torch.as_tensor(coord, device=default_device()),
        "atype": torch.as_tensor(types[None], device=default_device()),
        "box": torch.as_tensor(box, device=default_device()),
    }
    prediction = forward_graph(
        build(actual["model"]).to(default_device()).eval(), **inputs
    )
    for key, shape in (("energy", (1, 1)), ("force", coord.shape), ("virial", (1, 9))):
        assert prediction[key].shape == shape
        assert torch.isfinite(prediction[key]).all()
