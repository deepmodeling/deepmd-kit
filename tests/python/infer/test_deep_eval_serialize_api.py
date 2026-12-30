# SPDX-License-Identifier: LGPL-3.0-or-later
"""Public evaluation of live and serialized NumPy models."""

from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.config.factory import (
    get_model,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.dp_model import (
    DPModel,
)
from deepmd.dpmodel.serialization import (
    save_dp_model,
)
from deepmd.infer import (
    DeepEval,
    DeepPot,
)

from ...cases.models.energy import (
    energy_model_params,
)
from ..support.stat_file import (
    energy_stat_sample,
)


def test_registered_model_output_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registered model can recover its physical output from the fitted fields."""
    model = get_model(energy_model_params())
    sample = energy_stat_sample()[0]
    args = (sample["coord"], None, sample["atype"])
    path = tmp_path / "custom.dp"
    with DeepEval(model) as live:
        assert isinstance(live, DeepPot)
        assert live.get_model_def_script() == {}
        expected = live.eval(
            *args,
            mixed_type=True,
            fparam=sample["fparam"],
            aparam=sample["aparam"],
        )[0]
        save_dp_model(str(path), {"model": {**live.serialize(), "type": "custom"}})

    # The generic model derives the physical quantity from its fitting outputs.
    monkeypatch.setattr(BaseModel, "_plugins", BaseModel._plugins.copy())
    BaseModel.register("custom")(DPModel)
    with DeepEval(path) as evaluator:
        assert isinstance(evaluator, DeepPot)
        energy, _, _, atomic, _ = evaluator.eval(
            *args,
            atomic=True,
            mixed_type=True,
            fparam=sample["fparam"],
            aparam=sample["aparam"],
        )
        np.testing.assert_allclose(energy, expected)
        np.testing.assert_allclose(energy, atomic.sum(axis=1))
