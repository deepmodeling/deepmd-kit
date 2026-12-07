# SPDX-License-Identifier: LGPL-3.0-or-later
"""Conditioning checks must reach nested and shared fitting configurations."""

import copy

import pytest

from deepmd.utils.argcheck import (
    fitting_sezm_ener,
    validate_task_embedding_configuration,
)
from deepmd.utils.task_embedding import (
    validate_task_embedding_loading,
)


def _model(learned, layout):
    fitting = {"task_embedding": {"type": "embedding", "dim": 2} if learned else None}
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
    source = {"fitting_net": {"task_embedding": {"type": "embedding", "dim": 3}}}
    target = {"fitting_net": {}}
    before = copy.deepcopy(target)
    validate_task_embedding_loading(target, source, adopt_source_config=True)
    assert target == before
    with pytest.raises(ValueError, match="mode mismatch"):
        validate_task_embedding_loading(target, source)
    target["fitting_net"]["task_embedding"] = {"type": "embedding", "dim": 4}
    with pytest.raises(ValueError, match=r"task_embedding\.dim"):
        validate_task_embedding_loading(target, source, adopt_source_config=True)


@pytest.mark.parametrize("kind", ["one-hot", "embedding"])
def test_schema_requires_an_explicit_type_and_dimension(kind):
    from dargs import (
        Argument,
    )
    from dargs.dargs import (
        ArgumentError,
    )

    argument = Argument("fitting", dict, fitting_sezm_ener())
    config = {"task_embedding": {"type": kind, "dim": 7}}
    normalized = argument.normalize_value(config)
    argument.check_value(normalized, strict=True)
    assert normalized["task_embedding"] == config["task_embedding"]
    for invalid in (
        {"type": kind},
        {"dim": 7},
        {},
        {"type": kind, "dim": 0},
        {"type": kind, "dim": -1},
        {"type": kind, "dim": True},
        {"type": "unknown", "dim": 7},
    ):
        with pytest.raises(ArgumentError):
            value = argument.normalize_value({"task_embedding": invalid})
            argument.check_value(value, strict=True)


def test_one_hot_aliases_share_indices_and_checkpoint_mode():
    from deepmd.dpmodel.utils.multi_task import (
        get_case_embd_config,
    )

    legacy = {"fitting_net": {"dim_case_embd": 2}}
    typed = {"fitting_net": {"task_embedding": {"type": "one-hot", "dim": 2}}}
    validate_task_embedding_loading(legacy, typed)
    validate_task_embedding_loading(typed, legacy)
    for backend in ("pt", "pt_expt"):
        validate_task_embedding_configuration({"model": typed}, backend)
    assert get_case_embd_config({"model_dict": {"B": typed, "A": legacy}}) == (
        True,
        {"A": 0, "B": 1},
    )
    learned = {"fitting_net": {"task_embedding": {"type": "embedding", "dim": 2}}}
    with pytest.raises(ValueError, match="mode mismatch"):
        validate_task_embedding_loading(typed, learned, adopt_source_config=True)
