# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stored and recomputed minimum neighbor distances for compressed models."""

import copy
import json
import logging
from pathlib import (
    Path,
)
from unittest import (
    mock,
)

import numpy as np
import pytest

from deepmd.cli.main import (
    main,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    serialize_model,
)
from deepmd.export import compress as compress_mod
from deepmd.export import (
    serialization,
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


def test_spin_model_min_nbor_dist_reaches_the_backbone() -> None:
    """The supplied distance reaches the backbone that constructs the tables."""
    wrapper = get_model(copy.deepcopy(SPIN_CONFIG))
    wrapper.min_nbor_dist = 1.25
    assert wrapper.backbone_model.min_nbor_dist == 1.25
    assert wrapper.min_nbor_dist == 1.25


def _run_compression(
    monkeypatch: pytest.MonkeyPatch,
    *,
    saved: float | None,
    needs: bool,
    flag: bool,
    training_script: str | None = "train.json",
) -> tuple[dict, mock.Mock]:
    """Build real compression tables and inspect the outgoing archive record."""
    config = copy.deepcopy(SMALL_DPA1_CONFIG) if needs else _compressed_config()
    if needs:
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = get_model(config)
    assert model.compression_needs_min_nbor_dist() is needs
    # The bounded DPA1 program omits atomic virials. The full DPA4C
    # program includes them. Compression preserves both output contracts.
    if needs:
        model.restore_neighborhood(True)
    record = serialize_model(model, None)
    record["do_atomic_virial"] = not record["bounded_neighbors"]
    if saved is not None:
        record["@variables"] = {"min_nbor_dist": saved}
    scan = mock.Mock(wraps=compress_mod._measure_min_nbor_dist)
    export = mock.Mock(return_value=[])
    archive = mock.Mock()
    archive.metadata = {"has_comm_artifact": False, "graph_main_halo": False}
    archive.model_record.return_value = record
    monkeypatch.setattr(
        "deepmd.execution.programs.archive.read_archive", lambda _: archive
    )
    monkeypatch.setattr(serialization, "export_model_record", export)
    monkeypatch.setattr(compress_mod, "_measure_min_nbor_dist", scan)
    compress_mod.compress_file(
        input_file="in.pt2",
        output="out",
        training_script=training_script,
        recompute_min_nbor_dist=flag,
    )
    archive.model_record.assert_called_once()
    export.assert_called_once()
    assert export.call_args.args[0] == "out.pt2"
    assert export.call_args.args[1]["lower_input_kind"] == "graph"
    assert export.call_args.args[1]["bounded_neighbors"] is record["bounded_neighbors"]
    assert export.call_args.kwargs["do_atomic_virial"] is record["do_atomic_virial"]
    assert export.call_args.kwargs["with_comm"] is False
    return export.call_args.args[1], scan


@pytest.mark.parametrize(("saved", "flag"), [(0.75, True), (None, False)])
def test_unused_statistic(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    saved: float | None,
    flag: bool,
) -> None:
    """A fixed tabulation domain preserves saved distances without scanning."""
    with caplog.at_level(logging.WARNING):
        data, scan = _run_compression(monkeypatch, saved=saved, needs=False, flag=flag)
    assert ("--recompute-min-nbor-dist does not apply" in caplog.text) is flag
    scan.assert_not_called()
    if saved is None:
        assert "min_nbor_dist" not in data
    else:
        assert data["min_nbor_dist"] == saved


@pytest.fixture
def pair_script(tmp_path: Path) -> Path:
    """The 0.5 Å pair is eligible. A closer contact exceeds the atom budget."""
    pair = {
        "coord": np.array([[0, 0, 0, 0.5, 0, 0]]),
        "box": np.eye(3).reshape(1, 9) * 10,
    }
    system = write_system(
        tmp_path / "pair", np.array([0, 1]), [pair], type_map=["O", "H"]
    )
    triple = write_system(
        tmp_path / "triple",
        np.array([0, 1, 1]),
        [{**pair, "coord": np.array([[0, 0, 0, 0.5, 0, 0, 0.25, 0, 0]])}],
        type_map=["O", "H"],
    )
    script = tmp_path / "train.json"
    data = {"systems": [system, triple], "batch_size": "filter:2"}
    config = {"model": SMALL_DPA1_CONFIG, "training": {"training_data": data}}
    script.write_text(json.dumps(config))
    return script


@pytest.mark.usefixtures("isolated_logging")
@pytest.mark.parametrize("system", ["pair", "triple"])
def test_scan_protects_coordinates(
    pair_script: Path, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    """A log cannot replace a coordinate file discovered through the input script."""
    monkeypatch.chdir(pair_script.parent)
    config = copy.deepcopy(SMALL_DPA1_CONFIG)
    config["descriptor"]["tebd_input_mode"] = "strip"
    save_dp_model("model.dp", {"model": get_model(config).serialize()})
    coordinates = Path(system) / "set.000/coord.npy"
    original = coordinates.read_bytes()
    with pytest.raises(ValueError, match="conflicts with input"):
        main(
            [
                "compress",
                "-i",
                "model.dp",
                "-t",
                str(pair_script),
                "-l",
                str(coordinates),
            ]
        )
    assert coordinates.read_bytes() == original


@pytest.mark.parametrize(
    ("saved", "flag", "expected", "upper"),
    [
        (1.25, False, 1.25, 1),
        (1.25, True, 0.5, 2),
        (None, False, 0.5, 2),
    ],
)
def test_consumed_statistic_paths(
    monkeypatch: pytest.MonkeyPatch,
    pair_script: Path,
    saved: float | None,
    flag: bool,
    expected: float,
    upper: int,
) -> None:
    """The nearest pair determines the fine table bound as well as the record."""
    data, scan = _run_compression(
        monkeypatch,
        saved=saved,
        needs=True,
        flag=flag,
        training_script=str(pair_script),
    )

    assert data["min_nbor_dist"] == expected
    variables = data["model"]["descriptor"]["compress"]["@variables"]
    assert variables["compress_info"][0][1] == upper
    assert scan.call_count == int(flag or saved is None)


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        (True, "Recomputing the minimal neighbor distance requires"),
        (False, "does not have a minimum neighbor distance"),
    ],
)
def test_measuring_requires_a_training_script(
    monkeypatch: pytest.MonkeyPatch, flag: bool, message: str
) -> None:
    """Both routes into measuring keep their training-script validation."""
    with pytest.raises(ValueError, match=message):
        _run_compression(
            monkeypatch,
            saved=None if not flag else 1.25,
            needs=True,
            flag=flag,
            training_script=None,
        )
