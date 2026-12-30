# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stored and recomputed minimum neighbor distances for compressed models."""

import copy
import logging
from typing import (
    Any,
)
from unittest import (
    mock,
)

import pytest

from deepmd.cli.main import (
    parse_args,
)
from deepmd.dpmodel.serialization import (
    read_saved_min_nbor_dist,
)
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.records import (
    restore_neighborhood,
    serialize_model,
)
from deepmd.export import compress as compress_mod
from deepmd.export import (
    serialization,
)

from ...cases.models.bounded_descriptors import (
    DPA1_CONFIG,
)
from ...cases.models.dpa4c import (
    _compressed_config,
)
from ...cases.models.spin import (
    SPIN_CONFIG,
)


@pytest.mark.parametrize(
    ("model_min_nbor_dist", "model_dict", "expected"),
    [
        # the model buffer wins over both metadata locations
        (
            1.5,
            {"min_nbor_dist": 9.0, "@variables": {"min_nbor_dist": 8.0}},
            (1.5, "the model"),
        ),
        # Compression records the statistic in the top-level model entry.
        (
            None,
            {"min_nbor_dist": 2.5, "@variables": {"min_nbor_dist": 8.0}},
            (2.5, "the model file"),
        ),
        # Portable models can also store the statistic with their variables.
        (
            None,
            {"@variables": {"min_nbor_dist": 3.5}},
            (3.5, "the model file (@variables)"),
        ),
        # nothing stored anywhere
        (None, {}, (None, "")),
        (None, {"@variables": {}}, (None, "")),
        (None, {"@variables": None}, (None, "")),
    ],
)
def test_read_saved_min_nbor_dist(
    model_min_nbor_dist: float | None,
    model_dict: dict[str, Any],
    expected: tuple[float | None, str],
) -> None:
    """Every storage location is honored, in order of precedence."""
    model = mock.Mock()
    model.get_min_nbor_dist.return_value = model_min_nbor_dist
    got = read_saved_min_nbor_dist(model, model_dict)
    assert got == expected


def test_recompute_min_nbor_dist_flag_defaults_to_false() -> None:
    """The compress parser exposes the flag and leaves it off by default."""
    args = ["compress", "-i", "in.pt2", "-o", "out.pt2"]
    assert parse_args(args).recompute_min_nbor_dist is False
    assert parse_args([*args, "--recompute-min-nbor-dist"]).recompute_min_nbor_dist


def test_spin_model_min_nbor_dist_reaches_the_backbone() -> None:
    """The supplied distance reaches the backbone that constructs the tables."""
    wrapper = get_model(copy.deepcopy(SPIN_CONFIG))
    wrapper.min_nbor_dist = 1.25
    assert wrapper.backbone_model.min_nbor_dist == 1.25
    assert wrapper.min_nbor_dist == 1.25


def _run_compression(
    monkeypatch: Any,
    *,
    saved: float | None,
    needs: bool,
    flag: bool,
    training_script: str | None = "train.json",
) -> tuple[dict, list[str]]:
    """Build real compression tables and inspect the outgoing archive record."""
    config = copy.deepcopy(DPA1_CONFIG) if needs else _compressed_config()
    if needs:
        config["descriptor"]["tebd_input_mode"] = "strip"
    model = get_model(config)
    assert model.compression_needs_min_nbor_dist() is needs
    # The bounded DPA1 program omits atomic virials. The full DPA4C
    # program includes them. Compression preserves both output contracts.
    if needs:
        restore_neighborhood(model, True)
    record = serialize_model(model, None)
    record["do_atomic_virial"] = not record["bounded_neighbors"]
    if saved is not None:
        record["@variables"] = {"min_nbor_dist": saved}
    scans: list[str] = []
    export = mock.Mock(return_value=[])
    archive = mock.Mock()
    archive.model_record.return_value = record
    monkeypatch.setattr(compress_mod, "read_archive", lambda _: archive)
    monkeypatch.setattr(serialization, "deserialize_to_file", export)
    monkeypatch.setattr(
        compress_mod,
        "_measure_min_nbor_dist",
        lambda script, selector: (scans.append(script), 9.99)[1],
    )
    compress_mod.compress_file(
        input_file="in.pt2",
        output="out.pt2",
        training_script=training_script,
        recompute_min_nbor_dist=flag,
    )
    archive.model_record.assert_called_once()
    export.assert_called_once()
    assert export.call_args.args[1]["lower_input_kind"] == "graph"
    assert export.call_args.args[1]["bounded_neighbors"] is record["bounded_neighbors"]
    assert export.call_args.kwargs["do_atomic_virial"] is record["do_atomic_virial"]
    return export.call_args.args[1], scans


@pytest.mark.parametrize(("saved", "flag"), [(0.75, True), (None, False)])
def test_unused_statistic(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    saved: float | None,
    flag: bool,
) -> None:
    """A fixed tabulation domain preserves saved distances without scanning."""
    with caplog.at_level(logging.WARNING):
        data, scans = _run_compression(monkeypatch, saved=saved, needs=False, flag=flag)
    assert ("--recompute-min-nbor-dist does not apply" in caplog.text) is flag
    assert scans == []
    if saved is None:
        assert "min_nbor_dist" not in data
    else:
        assert data["min_nbor_dist"] == saved


@pytest.mark.parametrize(
    ("saved", "flag", "training_script", "expected", "scanned"),
    [
        # A saved value is reused whether or not a training script is available.
        (1.25, False, None, 1.25, False),
        (1.25, False, "train.json", 1.25, False),
        # an explicit request measures again and wins over the saved value
        (1.25, True, "train.json", 9.99, True),
        # nothing saved leaves measuring as the only option
        (None, False, "train.json", 9.99, True),
    ],
)
def test_consumed_statistic_paths(
    monkeypatch: pytest.MonkeyPatch,
    saved: float | None,
    flag: bool,
    training_script: str | None,
    expected: float,
    scanned: bool,
) -> None:
    """Measured domains reuse stored distances unless a rescan is requested."""
    data, scans = _run_compression(
        monkeypatch,
        saved=saved,
        needs=True,
        flag=flag,
        training_script=training_script,
    )

    assert data["min_nbor_dist"] == expected
    assert scans == ([training_script] if scanned else [])


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        (True, "Recomputing the minimal neighbor distance requires"),
        (False, "does not have a minimum neighbor distance"),
    ],
)
def test_measuring_requires_a_training_script(
    monkeypatch: Any, flag: bool, message: str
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
