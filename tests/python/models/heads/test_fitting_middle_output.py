# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reading hidden activations preserves the prediction and the output contract."""

import numpy as np
import pytest

from deepmd.dpmodel.fitting import (
    DipoleFitting,
    InvarFitting,
    PolarFitting,
)

from ....cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("cls", "key", "shape", "mixed"),
    [
        (InvarFitting, "energy", (1,), True),
        (InvarFitting, "energy", (1,), False),
        (DipoleFitting, "dipole", (3,), True),
        (PolarFitting, "polarizability", (3, 3), True),
    ],
)
def test_middle_output(
    cls: type, key: str, shape: tuple[int, ...], mixed: bool
) -> None:
    """Each atom reads the last hidden layer of its own network."""
    rng = np.random.default_rng(GLOBAL_SEED)
    descriptor = rng.normal(size=(2, 3, 5))
    atype = np.array([[0, 0, 1], [1, 0, 0]])
    options = {"ntypes": 2, "dim_descrpt": 5, "neuron": [7, 6], "seed": GLOBAL_SEED}
    if cls is InvarFitting:
        fitting = cls(
            "energy",
            dim_out=1,
            mixed_types=mixed,
            numb_fparam=2,
            numb_aparam=3,
            **options,
        )
        fparam = rng.normal(size=(2, 2))
        aparam = rng.normal(size=(2, 3, 3))
        inputs = {"fparam": fparam, "aparam": aparam}
        columns = np.concatenate(
            [descriptor, np.repeat(fparam[:, None], 3, axis=1), aparam], axis=-1
        )
    else:
        fitting = cls(mixed_types=mixed, embedding_width=4, **options)
        inputs = {"gr": rng.normal(size=(2, 3, 4, 3))}
        columns = descriptor

    plain = fitting(descriptor, atype, **inputs)
    assert "middle_output" not in plain
    assert "middle_output" not in fitting.output_def().keys()
    fitting.set_return_middle_output(True)
    definition = fitting.output_def()["middle_output"]
    assert definition.shape == [6]
    assert not definition.reducible
    assert not definition.r_differentiable
    assert not definition.c_differentiable
    result = fitting(descriptor, atype, **inputs)
    assert result[key].shape == (*atype.shape, *shape)
    np.testing.assert_array_equal(result[key], plain[key])
    hidden = result["middle_output"]
    assert hidden.shape == (*atype.shape, 6)
    for species in (0, 1):
        net = fitting.nets[() if mixed else (species,)]
        mask = atype == species
        np.testing.assert_allclose(hidden[mask], net.call_until_last(columns)[mask])

    fitting.set_return_middle_output(False)
    once = fitting.call(descriptor, atype, return_middle_output=True, **inputs)
    np.testing.assert_array_equal(once["middle_output"], hidden)
    assert "middle_output" not in fitting(descriptor, atype, **inputs)
    assert "middle_output" not in fitting.output_def().keys()


def test_hidden_layer_required() -> None:
    fitting = InvarFitting("energy", 2, 4, 1, neuron=[], seed=GLOBAL_SEED)
    with pytest.raises(ValueError, match="at least one hidden layer"):
        fitting.set_return_middle_output(True)
