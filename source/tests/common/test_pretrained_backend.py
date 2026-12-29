# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pretrained model aliases and file suffix dispatch."""

from unittest.mock import (
    patch,
)

import pytest

from deepmd.backend.backend import (
    Backend,
)
from deepmd.backend.suffix import (
    format_model_suffix,
)
from deepmd.pretrained.registry import (
    resolve_model_source,
)


def test_pretrained_alias_dispatch() -> None:
    with patch("deepmd.pretrained.download.resolve_model_path") as resolve:
        for name in ("DPA-3.2-5M", "DPA3-Omol-Large"):
            resolve.return_value = f"cache/{name}.pt"
            for alias in (name, name.lower()):
                assert resolve_model_source(alias) == f"cache/{name}.pt"
                resolve.assert_called_once_with(name)
                resolve.reset_mock()


def test_pretrained_alias_leaves_paths_alone() -> None:
    with patch("deepmd.pretrained.download.resolve_model_path") as resolve:
        for path in ("DPA-3.2-5M.pt", "DPA-3.2-5M.pretrained", "models/DPA-3.2-5M"):
            assert resolve_model_source(path) == path
        resolve.assert_not_called()
    with pytest.raises(ValueError):
        Backend.detect_backend_by_model("DPA-3.2-5M.pretrained")


def test_savedmodel_suffix_dispatch() -> None:
    assert Backend.detect_backend_by_model("model.savedmodel").name == "JAX"
    assert Backend.detect_backend_by_model("model.savedmodeltf").name == "TensorFlow2"


def test_inference_model_suffix() -> None:
    suffix = Backend.get_backend("pytorch").suffixes[0]
    for model in ("DPA-3.2-5M", "DPA3-Omol-Large", "dpa-3.2-5m", "model.pth", "model"):
        result = format_model_suffix(
            model,
            feature=Backend.Feature.DEEP_EVAL,
            preferred_backend="pytorch",
            strict_prefer=False,
        )
        assert result == (model + suffix if model == "model" else model)


def test_pt_expt_checkpoint_is_input_only() -> None:
    backend = Backend.get_backend("pt-expt")
    with patch.dict(Backend.get_backends(), {"pt-expt": backend}, clear=True):
        model = format_model_suffix(
            "model.pt",
            feature=Backend.Feature.DEEP_EVAL,
            preferred_backend="pt-expt",
            strict_prefer=False,
        )
        assert model == "model.pt"
        with pytest.raises(ValueError, match="Unsupported output model format"):
            Backend.detect_backend_by_output(model)
    assert Backend.detect_backend_by_output(model) is Backend.get_backend("pt")
