# SPDX-License-Identifier: LGPL-3.0-or-later
"""Loading and serialization contracts for backend models and plugins."""

from pathlib import (
    Path,
)
from types import (
    SimpleNamespace,
)
from unittest.mock import (
    Mock,
    patch,
)

import numpy as np
import pytest

from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.dp_model import (
    DPModel,
)
from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)
from deepmd.infer.deep_eval import (
    DeepEvalBackend,
)
from source.tests.common.stat_file import (
    energy_model_params,
    energy_stat_sample,
)


def test_registered_model_output_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered model can identify its physical output by name alone."""
    model = get_model(energy_model_params())
    path = str(tmp_path / "custom.dp")
    save_dp_model(path, {"model": model.serialize()})
    # The generic model derives the physical quantity from its fitting outputs.
    monkeypatch.setitem(BaseModel.get_plugins(), "ener", DPModel)
    sample = energy_stat_sample()[0]
    with DeepEval(path) as evaluator:
        assert isinstance(evaluator, DeepPot)
        energy, _, _, atomic, _ = evaluator.eval(
            sample["coord"],
            None,
            sample["atype"],
            atomic=True,
            mixed_type=True,
            fparam=sample["fparam"],
            aparam=sample["aparam"],
        )
        np.testing.assert_allclose(energy, atomic.sum(axis=1))


def test_default_serialize() -> None:
    backend = Mock(spec=DeepEvalBackend)
    backend.get_model.return_value = SimpleNamespace(serialize=lambda: {"type": "ener"})
    assert DeepEvalBackend.serialize(backend) == {"type": "ener"}
    backend.get_model.return_value = object()
    with pytest.raises(NotImplementedError):
        DeepEvalBackend.serialize(backend)


@pytest.mark.parametrize(("backend", "suffix"), [("pt", "pth"), ("pd", "json")])
def test_jit_model_uses_file_serializer(backend: str, suffix: str) -> None:
    module = pytest.importorskip(f"deepmd.{backend}.infer.deep_eval")
    evaluator = object.__new__(module.DeepEval)
    evaluator.model_path = f"model.{suffix}"
    evaluator.dp = (
        SimpleNamespace(model={"Default": object()}) if backend == "pt" else object()
    )
    payload = {"model": {"type": "ener"}}
    with patch(
        f"deepmd.{backend}.utils.serialization.serialize_from_file",
        return_value=payload,
    ) as serialize:
        assert evaluator.serialize() == payload["model"]
        serialize.assert_called_once_with(evaluator.model_path)


def test_savedmodel_reconstructs_tree_from_model_definition() -> None:
    module = pytest.importorskip("deepmd.jax.infer.deep_eval")
    evaluator = object.__new__(module.DeepEval)
    evaluator.model_path = "model.savedmodel"
    definition = {"type_map": ["O", "H"]}
    evaluator.get_model_def_script = lambda: definition
    with patch("deepmd.jax.model.model.get_model") as get_model:
        get_model.return_value.serialize.return_value = {"type": "ener"}
        assert evaluator.serialize() == {"type": "ener"}
        get_model.assert_called_once_with(definition)
