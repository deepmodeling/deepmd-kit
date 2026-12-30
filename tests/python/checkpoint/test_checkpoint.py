# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for PyTorch checkpoint compatibility helpers."""

import logging

import pytest

from deepmd.execution.checkpoint import (
    apply_pt_checkpoint_defaults,
    select_checkpoint_head,
)


def test_checkpoint_requires_exact_case_for_ambiguous_tasks() -> None:
    """Ignore case only when all matching aliases refer to one task."""
    tasks = {"A": {"model_branch_alias": ["Water", "WATER"]}}
    state = {"_extra_state": {"model_params": {"model_dict": tasks}}}
    assert select_checkpoint_head(state, "water").params["task"] == "A"

    tasks["A"]["model_branch_alias"] = ["Water"]
    tasks["B"] = {"model_branch_alias": ["WATER"]}
    assert select_checkpoint_head(state, "Water").params["task"] == "A"
    assert select_checkpoint_head(state, "WATER").params["task"] == "B"
    with pytest.raises(ValueError, match="ambiguous"):
        select_checkpoint_head(state, "water", require_head=True)


def test_property_head_restores_only_omitted_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A selected head inherits archived defaults without changing the source."""
    script = {
        "shared_dict": {"properties": {"type": "property"}},
        "model_dict": {
            "shared": {"fitting_net": "properties:1"},
            "inline": {
                "model_branch_alias": ["water"],
                "fitting_net": {"type": "property"},
            },
            "explicit": {
                "fitting_net": {"type": "property", "distinguish_types": True}
            },
            "energy": {
                "fitting_net": {"type": "ener"},
                "info": {"fitting_net": {"type": "property"}},
            },
        },
        "models": [{"fitting_net": {"type": "property"}}],
    }
    state = {"_extra_state": {"model_params": script}}
    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        selected = select_checkpoint_head(state, "water")

    assert selected.params["task"] == "inline"
    assert selected.params["fitting_net"]["distinguish_types"] is False
    assert selected.script["shared_dict"]["properties"]["distinguish_types"] is False
    branches = selected.script["model_dict"]
    assert branches["explicit"]["fitting_net"]["distinguish_types"] is True
    assert "distinguish_types" not in branches["energy"]["fitting_net"]
    assert branches["energy"]["info"] == script["model_dict"]["energy"]["info"]
    assert selected.script["models"][0]["fitting_net"]["distinguish_types"] is False
    assert "distinguish_types" not in script["model_dict"]["inline"]["fitting_net"]
    assert len(caplog.records) == 1
    assert "distinguish_types" in caplog.text
    assert "share output statistics" in caplog.text


def test_checkpoint_defaults_preserve_explicit_config(
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpoint_params = {
        "fitting_net": {"type": "property", "property_name": "foo"},
    }
    model_params = {
        "fitting_net": {"type": "property", "property_name": "foo"},
    }

    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        apply_pt_checkpoint_defaults(model_params, checkpoint_params)

    assert model_params["fitting_net"]["distinguish_types"] is False
    assert len(caplog.records) == 1
    assert "distinguish_types" in caplog.text
    assert "share output statistics" in caplog.text

    caplog.clear()
    explicit_params = {
        "fitting_net": {
            "type": "property",
            "property_name": "foo",
            "distinguish_types": True,
        },
    }
    with caplog.at_level(logging.WARNING, logger="deepmd.execution.checkpoint"):
        apply_pt_checkpoint_defaults(explicit_params, checkpoint_params)

    assert explicit_params["fitting_net"]["distinguish_types"] is True

    # An explicit mode in a weight source does not replace fresh input defaults.
    apply_pt_checkpoint_defaults(checkpoint_params, model_params)
    assert "distinguish_types" not in checkpoint_params["fitting_net"]
    apply_pt_checkpoint_defaults(checkpoint_params, model_params, restart=True)
    assert checkpoint_params["fitting_net"]["distinguish_types"] is False
    apply_pt_checkpoint_defaults(explicit_params, model_params, restart=True)
    assert explicit_params["fitting_net"]["distinguish_types"] is True
    assert not caplog.records
