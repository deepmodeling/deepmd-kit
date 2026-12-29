# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest

from deepmd.infer.deep_eval import (
    DeepEval,
)

from .case import (
    get_cases,
)


@pytest.mark.parametrize("extension", [".pb", ".pth"])
def test_get_model_backend_specific(extension: str) -> None:
    """DeepEval exposes the same backend object throughout its lifetime."""
    case = get_cases()["se_e2_a"]
    dp = DeepEval(case.get_model(extension))
    model = dp.get_model()
    assert dp.get_model() is model
    if extension == ".pth":
        import torch

        assert isinstance(model, torch.jit.ScriptModule)
        assert model.get_type_map() == case.type_map
        assert model.get_rcut() == case.rcut
    else:
        from deepmd.tf.env import (
            tf,
        )

        assert isinstance(model, tf.Graph)
