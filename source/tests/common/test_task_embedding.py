# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditioning checks must reach nested and shared fitting configurations."""

import copy

import pytest

from deepmd.utils.argcheck import (
    validate_task_embedding_configuration,
)
from deepmd.utils.task_embedding import (
    validate_task_embedding_loading,
)


def _model(learned, layout):
    fitting = {"task_embedding": {"dim": 2} if learned else None}
    child = {"fitting_net": fitting}
    if layout == "shared":
        child["fitting_net"] = "fitting:0"
        return {
            "shared_dict": {"fitting": fitting},
            "model_dict": {
                "A": {"type": "linear_ener", "models": [child], "weights": "sum"}
            },
        }
    composition = {"type": "linear_ener", "models": [child], "weights": "sum"}
    return {"model_dict": {"A": composition}} if layout == "multi" else composition


@pytest.mark.parametrize("layout", ["single", "multi", "shared"])
@pytest.mark.parametrize("backend", ["pt", "jax", "tf", "tf2", "pd"])
def test_unsupported_backend_rejects_nested_vectors(layout, backend):
    config = {"model": _model(True, layout)}
    with pytest.raises(ValueError, match="only by the pt_expt backend"):
        validate_task_embedding_configuration(config, backend)
    validate_task_embedding_configuration(config, "pt_expt")


@pytest.mark.parametrize("layout", ["single", "multi", "shared"])
@pytest.mark.parametrize("source_learned", [False, True])
def test_nested_checkpoint_loading_refuses_conversion(layout, source_learned):
    source = _model(source_learned, layout)
    target = _model(not source_learned, layout)
    with pytest.raises(ValueError, match=r"task_embedding mode mismatch.*models\.0"):
        validate_task_embedding_loading(target, source)
    validate_task_embedding_loading(source, source)


def test_pretrained_script_can_adopt_mode_without_changing_explicit_width():
    source = {"fitting_net": {"task_embedding": {"dim": 3}}}
    target = {"fitting_net": {}}
    before = copy.deepcopy(target)
    validate_task_embedding_loading(target, source, adopt_source_config=True)
    assert target == before
    with pytest.raises(ValueError, match="mode mismatch"):
        validate_task_embedding_loading(target, source)
    target["fitting_net"]["task_embedding"] = {"dim": 4}
    with pytest.raises(ValueError, match=r"task_embedding\.dim"):
        validate_task_embedding_loading(target, source, adopt_source_config=True)
