# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical labels and virtual-site inputs during spin-model fine-tuning."""

from copy import (
    deepcopy,
)

import numpy as np
import pytest

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    SpinModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def _make_spin_model(default: list[float] | None = None) -> SpinModel:
    fitting = {"type": "ener", "neuron": [4], "seed": GLOBAL_SEED}
    if default is not None:
        fitting.update(numb_fparam=len(default), default_fparam=default)
    return build(
        {
            "type_map": ["Ni", "O"],
            "spin": {"use_spin": [True, False], "virtual_scale": [0.314]},
            "descriptor": {
                "type": "se_e2_a",
                "sel": [10, 10],
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "neuron": [4, 8],
                "axis_neuron": 2,
                "seed": GLOBAL_SEED,
            },
            "fitting_net": fitting,
        }
    )


@pytest.fixture
def sample() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(GLOBAL_SEED)
    return {
        "coord": rng.normal(size=(2, 3, 3)),
        "atype": np.array([[0, 0, 1], [0, 1, 1]]),
        "spin": 0.5 * rng.normal(size=(2, 3, 3)),
        "energy": np.array([[5.0], [4.0]]),
        "natoms": np.array([[3, 3, 2, 1], [3, 3, 1, 2]]),
        "find_energy": np.float32(1.0),
        "find_fparam": np.float32(0.0),
    }


@pytest.mark.parametrize("source", ["list", "callback", "statistics"])
def test_change_out_bias(sample: dict[str, np.ndarray], source: str) -> None:
    """Physical compositions determine both offsets independently of the virtual sites."""
    model = _make_spin_model()
    original = deepcopy(sample)
    if source == "statistics":
        model.compute_or_load_stat(lambda: [sample])
    else:
        model.change_out_bias(
            [sample] if source == "list" else lambda: [sample],
            bias_adjust_mode="set-by-statistic",
        )
    bias = model.get_out_bias()[0].cpu()
    np.testing.assert_allclose(bias[:2], [[2.0], [1.0]])
    np.testing.assert_array_equal(bias[2:], 0.0)
    assert sample.keys() == original.keys()
    for name, value in original.items():
        np.testing.assert_array_equal(sample[name], value)


@pytest.mark.parametrize("flat", [False, True])
def test_fparam_injected(sample: dict[str, np.ndarray], flat: bool) -> None:
    """Residual fitting without frame labels uses the explicit reference condition."""
    default = [0.5, 1.0]
    model = _make_spin_model(default)
    reference = forward_graph(
        model,
        to_torch_tensor(sample["coord"]),
        to_torch_tensor(sample["atype"]),
        spin=to_torch_tensor(sample["spin"]),
        fparam=to_torch_tensor(np.tile(default, (2, 1))),
    )
    if flat:
        for key in ("coord", "spin"):
            sample[key] = sample[key].reshape(len(sample["atype"]), -1)
    sample["energy"] = reference["energy"].detach().cpu().numpy()
    bias = model.get_out_bias().clone()
    bias[0, :2, 0] = bias.new_tensor([1.0, -2.0])
    model.set_out_bias(bias)
    model.change_out_bias(lambda: [sample])
    np.testing.assert_allclose(model.get_out_bias().cpu(), 0.0, atol=1e-12)
    assert "fparam" not in sample
