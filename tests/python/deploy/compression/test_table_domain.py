# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import json
from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
)
from deepmd.cli.main import (
    main,
)
from deepmd.deploy.compression import (
    compress,
)
from deepmd.dpmodel import (
    build,
)
from tests.cases.compositions.virtual_spin import (
    SPIN_CONFIG,
)
from tests.cases.model_inputs.dpa1 import (
    SMALL_DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa4c import (
    _compressed_config,
)
from tests.cases.sources.lmdb import (
    training_array,
    training_frame,
    write_mixed_lmdb,
)
from tests.cases.sources.npy import (
    write_system,
)


def _embedding_model(*, attention: int = 0) -> torch.nn.Module:
    config = deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"].update(tebd_input_mode="strip", attn_layer=attention)
    return build(config).eval().requires_grad_(False)


@pytest.mark.cpu_ci
def test_lmdb_full_domain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The unique closest eligible pair is beyond the first 2,000 rows."""
    monkeypatch.chdir(tmp_path)
    pair = training_frame(2, 1)

    def frame(distance: float) -> dict:
        return {
            **pair,
            "coords": training_array(np.array([[0.0, 0, 0], [distance, 0, 0]])),
        }

    # The closest pair is also outside the 2,000-row seeded survey.
    frames = [frame(1.0)] * 2610
    frames[2000] = frame(0.5)
    frames[0] = {**frame(0.125), "frame_mask": 0}
    triple = training_frame(3, 2)
    triple["coords"] = training_array(np.array([[0.0, 0, 0], [0.25, 0, 0], [2, 0, 0]]))
    write_mixed_lmdb("pairs.lmdb", [2] * len(frames) + [3], [*frames, triple])
    data = {"systems": ["pairs.lmdb"], "batch_size": "filter:2", "min_pair_dist": 0.6}
    data["auto_prob"] = "irrelevant-to-measurement"
    tasks = {
        "water": {"training_data": data},
        "other": {"training_data": {"systems": ["missing"]}},
    }
    script = tmp_path / "config" / "input.json"
    script.parent.mkdir()
    script.write_text(json.dumps({"training": {"data_dict": tasks}}))
    model = _embedding_model()
    info = compress(model, mode="required", training_script=script, task="water")
    distance = info["minimum_distance"]
    assert distance["value"] == 0.5
    assert distance["eligible_frames"] == 2609
    assert distance["group_source_frame"] == [0, 0, 2000]
    assert info["tables"][1]["grid"]["fine_bounds"] == [0, 2]
    assert "pairs.lmdb" not in json.dumps(info)


@pytest.mark.cpu_ci
def test_virtual_sites_and_copies(tmp_path: Path) -> None:
    """The virtual Ni site is closer to O than either pair of real atoms."""
    config = deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"]["tebd_input_mode"] = "strip"
    config["type_map"] = ["Ni", "O"]
    config["spin"] = {"use_spin": [True, False], "virtual_scale": [0.3, 0.0]}
    coord = np.array([[0.1, 0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0]])
    arrays = {
        "coord": coord,
        "box": np.tile(np.eye(3).reshape(1, 9) * 10, (2, 1)),
        "spin": np.tile([0.0, 0, 0, 1, 0, 0], (2, 1)),
        "numb_copy": np.array([0, 3]),
    }
    path = write_system(
        tmp_path / "data", np.array([0, 1]), [arrays], type_map=["O", "Ni"]
    )
    script = tmp_path / "input.json"
    script.write_text(json.dumps({"training": {"training_data": {"systems": [path]}}}))
    model = build(config).eval()
    info = compress(model, mode="required", training_script=script)
    assert info["minimum_distance"]["eligible_frames"] == 1
    assert model.get_min_nbor_dist() == pytest.approx(0.2)


@pytest.mark.cpu_ci
def test_missing_and_invalid_statistics(tmp_path: Path) -> None:
    """Only a known limitation permits automatic freezing without a table."""
    model = _embedding_model()
    assert compress(model, mode="off") is None
    assert compress(model, mode="auto") is None
    assert not model.get_descriptor().compress
    with pytest.raises(ValueError, match="training-script"):
        compress(model, mode="required")
    absent = tmp_path / "absent.json"
    with pytest.raises(FileNotFoundError):
        compress(model, mode="auto", training_script=absent)
    model.min_nbor_dist = float("nan")
    with pytest.raises(ValueError, match="Invalid minimum"):
        compress(model, mode="auto", training_script=absent)
    assert not model.get_descriptor().compress
    model.min_nbor_dist = 1.25
    info = compress(model, mode="auto", training_script=absent)
    assert info["minimum_distance"]["value"] == 1.25
    assert info["minimum_distance"]["source"] == "checkpoint"
    info = compress(_embedding_model(attention=1), mode="auto", training_script=absent)
    assert info["minimum_distance"] is None
    assert [entry["function"] for entry in info["tables"]] == ["type_embedding"]


def _radial_config() -> dict:
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"]["tebd_input_mode"] = "strip"
    return config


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


def test_spin_model_min_nbor_dist_reaches_the_backbone() -> None:
    """The supplied distance reaches the backbone that constructs the tables."""
    wrapper = build(copy.deepcopy(SPIN_CONFIG))
    wrapper.min_nbor_dist = 1.25
    assert wrapper.backbone_model.min_nbor_dist == 1.25
    assert wrapper.min_nbor_dist == 1.25


@pytest.mark.usefixtures("isolated_logging")
@pytest.mark.parametrize("system", ["pair", "triple"])
def test_scan_protects_coordinates(pair_script: Path, system: str) -> None:
    """A log cannot replace a coordinate file discovered through the input script."""
    directory = pair_script.parent
    config = _radial_config()
    source = directory / "model.pt"
    checkpoint.write(source, build(config))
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
    model = build(_radial_config()).eval()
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
    model = build(_radial_config()).eval()
    model.min_nbor_dist = 1.25
    report = compress(model, mode="required", training_script=absent)
    assert report["minimum_distance"] == {
        "source": "checkpoint",
        "value": 1.25,
        "unit": "Å",
    }
    assert model.get_descriptor().compress_info[0][1] == 1.0
    fixed = build(_compressed_config()).eval()
    fixed.min_nbor_dist = 0.75
    report = compress(fixed, mode="required", training_script=absent)
    assert report["minimum_distance"] is None
    assert fixed.get_min_nbor_dist() == 0.75
