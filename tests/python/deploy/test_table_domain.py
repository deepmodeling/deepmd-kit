# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distances used to tabulate one selected model during freezing."""

import copy
import json
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd import (
    checkpoint,
)
from deepmd.cli.main import (
    main,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.execution.bindings.factory import (
    get_model,
)

from ...cases.data.columns import (
    write_system,
)
from ...cases.models.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from ...cases.models.dpa4c import (
    _compressed_config,
)
from ...cases.models.spin import (
    SPIN_CONFIG,
)


def _radial_config() -> dict:
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"]["tebd_input_mode"] = "strip"
    return config


def test_spin_model_min_nbor_dist_reaches_the_backbone() -> None:
    """The supplied distance reaches the backbone that constructs the tables."""
    wrapper = get_model(copy.deepcopy(SPIN_CONFIG))
    wrapper.min_nbor_dist = 1.25
    assert wrapper.backbone_model.min_nbor_dist == 1.25
    assert wrapper.min_nbor_dist == 1.25


@pytest.fixture
def pair_script(tmp_path: Path) -> Path:
    """Zero copies and a size limit exclude two contacts below 0.5 Å."""
    pair = write_system(
        tmp_path / "pair",
        np.array([0, 1]),
        [
            {
                "coord": np.array([[0, 0, 0, 0.25, 0, 0], [0, 0, 0, 0.5, 0, 0]]),
                "box": np.tile(np.eye(3).reshape(1, 9) * 10, (2, 1)),
                "numb_copy": np.array([0, 3]),
            }
        ],
        type_map=["O", "H"],
    )
    triple = write_system(
        tmp_path / "triple",
        np.array([0, 1, 1]),
        [
            {
                "coord": np.array([[0, 0, 0, 0.5, 0, 0, 0.125, 0, 0]]),
                "box": np.eye(3).reshape(1, 9) * 10,
            }
        ],
        type_map=["O", "H"],
    )
    script = tmp_path / "train.json"
    data = {"systems": [pair, triple], "batch_size": "filter:2", "min_pair_dist": 0.6}
    script.write_text(json.dumps({"training": {"training_data": data}}))
    return script


@pytest.mark.usefixtures("isolated_logging")
@pytest.mark.parametrize("system", ["pair", "triple"])
def test_scan_protects_coordinates(pair_script: Path, system: str) -> None:
    """A log cannot replace a coordinate file discovered through the input script."""
    directory = pair_script.parent
    config = _radial_config()
    source = directory / "model.pt"
    checkpoint.write(source, get_model(config))
    coordinates = directory / system / "set.000/coord.npy"
    original = coordinates.read_bytes()
    target = directory / "frozen.pt2"
    with pytest.raises(ValueError, match="conflicts with input"):
        main(
            [
                "freeze",
                "-c",
                str(source),
                "-o",
                str(target),
                "--compress",
                "--training-script",
                str(pair_script),
                "-l",
                str(coordinates),
            ]
        )
    assert coordinates.read_bytes() == original
    assert not target.exists()


def test_measured_table_domain(pair_script: Path) -> None:
    """The closest eligible row sets the fine grid despite a training filter."""
    model = get_model(_radial_config()).eval()
    report = compress(model, mode="required", training_script=pair_script)
    distance = report["minimum_distance"]
    assert distance["source"] == "measurement"
    assert distance["eligible_frames"] == 1
    assert distance["group_source_frame"] == [0, 0, 1]
    assert distance["value"] == model.get_min_nbor_dist() == 0.5
    assert model.get_descriptor().compress_info[0][1] == 2.0


def test_saved_distance_avoids_rescan(tmp_path: Path) -> None:
    """A saved domain and a fixed-domain table need no data files."""
    absent = tmp_path / "missing.json"
    model = get_model(_radial_config()).eval()
    model.min_nbor_dist = 1.25
    report = compress(model, mode="required", training_script=absent)
    assert report["minimum_distance"] == {
        "source": "checkpoint",
        "value": 1.25,
        "unit": "Å",
    }
    assert model.get_descriptor().compress_info[0][1] == 1.0
    fixed = get_model(_compressed_config()).eval()
    fixed.min_nbor_dist = 0.75
    report = compress(fixed, mode="required", training_script=absent)
    assert report["minimum_distance"] is None
    assert fixed.get_min_nbor_dist() == 0.75
