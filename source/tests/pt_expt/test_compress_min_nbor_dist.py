# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for reading the stored minimal neighbor distance in pt_expt compress."""

import copy
import logging
from typing import (
    Any,
)
from unittest import (
    mock,
)

import pytest

from deepmd.dpmodel.compression import (
    domain,
)
from deepmd.dpmodel.serialization import (
    read_saved_min_nbor_dist,
)
from deepmd.main import (
    parse_args,
)
from deepmd.pt_expt.entrypoints.compress import (
    enable_compression,
)
from deepmd.pt_expt.export import compress as compress_mod
from deepmd.pt_expt.export.archive import (
    restore_neighborhood,
)
from deepmd.pt_expt.export.serialization import (
    serialize_model,
)
from deepmd.pt_expt.model.get_model import (
    get_model,
)

from .infer.test_deep_eval_spin import (
    SPIN_CONFIG,
)
from .model.test_dpa4c_graph_lower import (
    _compressed_config,
)
from .model.test_graph_export_with_comm import (
    DPA1_CONFIG,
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
        # the top-level key, written by pt_expt's own compress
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


def test_auto_batch_size_follows_the_selected_device() -> None:
    """Growth is allowed only when pt_expt actually runs on a GPU.

    ``DEVICE`` is CPU whenever ``DEVICE=cpu`` is set, even on a CUDA host,
    where an expanding batch would risk an unrecoverable host OOM.
    """
    from deepmd.pt_expt.infer.auto_batch_size import (
        AutoBatchSize,
    )
    from deepmd.pt_expt.runtime.env import (
        DEVICE,
    )

    assert AutoBatchSize().is_gpu_available() == (DEVICE.type == "cuda")


def test_auto_batch_size_ignores_cuda_when_cpu_is_selected(monkeypatch: Any) -> None:
    """A CUDA host with ``DEVICE=cpu`` must still pin the CPU policy.

    This is the combination the policy exists for, and the only one where
    following ``torch.cuda.is_available()`` instead of the selected device
    gives a different answer.
    """
    import torch

    from deepmd.pt_expt.infer.auto_batch_size import (
        AutoBatchSize,
    )
    from deepmd.pt_expt.runtime import (
        env,
    )

    monkeypatch.setattr(env, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert AutoBatchSize(silent=True).is_gpu_available() is False


def test_spin_model_min_nbor_dist_reaches_the_backbone() -> None:
    """Assigning on the wrapper must reach the model that gets compressed.

    ``SpinModel.__getattr__`` only delegates reads, while both
    ``get_min_nbor_dist`` and ``enable_compression`` run on the backbone.
    """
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
) -> tuple[dict, list, Any]:
    """Compress a stand-in model and report what reached the archive.

    Returns
    -------
    dict
        The data handed to ``deserialize_to_file``.
    list
        One entry per training-data scan, so an empty list proves none ran.
    Any
        The model, to inspect what the run left on it.
    """
    # Use real descriptors to determine both the graph ABI and the tabulation
    # domain. Only table construction and archive I/O are outside this test.
    config = copy.deepcopy(DPA1_CONFIG) if needs else _compressed_config()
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
    monkeypatch.setattr(compress_mod, "serialize_from_file", lambda _: record)
    monkeypatch.setattr(
        compress_mod, "deserialize_export_model", lambda _, *, restore_network: model
    )
    monkeypatch.setattr(model, "enable_compression", mock.Mock())
    monkeypatch.setattr(compress_mod, "deserialize_to_file", export)
    monkeypatch.setattr(
        domain,
        "_measure_min_nbor_dist",
        lambda script, selector: (scans.append(script), 9.99)[1],
    )
    enable_compression(
        input_file="in.pt2",
        output="out.pt2",
        training_script=training_script,
        recompute_min_nbor_dist=flag,
    )
    export.assert_called_once()
    assert export.call_args.args[1]["lower_input_kind"] == "graph"
    assert export.call_args.args[1]["bounded_neighbors"] is record["bounded_neighbors"]
    assert export.call_args.kwargs["do_atomic_virial"] is record["do_atomic_virial"]
    return export.call_args.args[1], scans, model


@pytest.mark.parametrize(("saved", "flag"), [(0.75, True), (None, False)])
def test_unused_statistic(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    saved: float | None,
    flag: bool,
) -> None:
    """A fixed tabulation domain preserves saved distances without scanning."""
    with caplog.at_level(logging.WARNING):
        data, scans, model = _run_compression(
            monkeypatch, saved=saved, needs=False, flag=flag
        )
    assert ("--recompute-min-nbor-dist does not apply" in caplog.text) is flag
    assert scans == []
    assert model.min_nbor_dist == saved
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
    caplog: pytest.LogCaptureFixture,
    saved: float | None,
    flag: bool,
    training_script: str | None,
    expected: float,
    scanned: bool,
) -> None:
    """A model whose tabulation consumes the statistic is unaffected."""
    caplog.set_level(logging.INFO, logger="deepmd.utils.bibliography")
    data, scans, _ = _run_compression(
        monkeypatch,
        saved=saved,
        needs=True,
        flag=flag,
        training_script=training_script,
    )

    assert data["min_nbor_dist"] == expected
    assert bool(scans) is scanned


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
