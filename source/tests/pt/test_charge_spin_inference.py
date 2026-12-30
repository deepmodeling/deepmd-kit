# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host-side charge and multiplicity checks for PyTorch inference."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest
import torch

from deepmd.infer import (
    DeepPot,
)
from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.train.wrapper import (
    ModelWrapper,
)

from .model.test_permutation import (
    model_dpa3,
)


@pytest.fixture(scope="module")
def conditioned_model(tmp_path_factory):
    params = deepcopy(model_dpa3)
    params["descriptor"].update(add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0])
    params["descriptor"]["repflow"].update(
        nlayers=1, update_angle=False, n_dim=8, e_dim=6, a_dim=4, e_sel=8, a_sel=4
    )
    params["fitting_net"]["neuron"] = [8, 8]
    model = get_model(deepcopy(params))
    checkpoint = tmp_path_factory.mktemp("conditioned") / "model.pt"
    torch.save(ModelWrapper(model, model_params=params).state_dict(), checkpoint)
    return str(checkpoint)


@pytest.mark.parametrize("method", ["eval", "eval_embedding"])
@pytest.mark.parametrize("batch_size", [False, 3])
def test_charge_spin_before_batching(conditioned_model, method, batch_size) -> None:
    dp = DeepPot(conditioned_model, auto_batch_size=batch_size)
    evaluate = getattr(dp, method)
    coord = np.tile([[0.0, 0.0, 0.0, 0.96, 0.01, 0.0, -0.24, 0.93, 0.0]], (2, 1))
    atype = np.array([0, 1, 1])

    def run(states):
        return evaluate(coord, None, atype, charge_spin=states)[0]

    for state, field in (
        ([1.5, 2], "charge"),
        ([1, 2.7], "multiplicity"),
        ([100, 1], "charge"),
        ([0, -1], "multiplicity"),
    ):
        with pytest.raises(ValueError, match=field):
            run(np.array([[0.0, 1.0], state]))
    with pytest.raises(ValueError, match="charge_spin"):
        run(np.tile([0.0, 1.0], (3, 1)))

    expected = run(np.array([[0.0, 1.0], [1.0, 2.0]]))
    assert not np.allclose(expected[0], expected[1])
    np.testing.assert_allclose(run(np.array([0.0, 1.0, 1.0, 2.0])), expected)
    np.testing.assert_allclose(run([0.0, 1.0]), run(None))
    # Verify a non-default shared pair is repeated for every frame/batch
    # rather than falling back to the fixture's default_chg_spin.
    # Use float32-safe tolerances because model_dpa3 runs in float32 and
    # batched rows in expected vs shared-pair evaluation can differ by ~1 ULP.
    np.testing.assert_allclose(
        run([1.0, 2.0]),
        np.repeat(expected[1:2], 2, axis=0),
        rtol=1e-5,
        atol=1e-6,
    )
