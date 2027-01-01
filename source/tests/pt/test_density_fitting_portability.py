# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting import (
    DensityFittingNet,
)
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.pt.model.task.base_fitting import BaseFitting as TorchBaseFitting
from deepmd.pt.model.task.density import DensityFittingNet as TorchDensity


def test_density_fitting_round_trip():
    head = TorchDensity(
        ntypes=2,
        dim_descrpt=3,
        neuron=[8, 8],
        numb_fparam=1,
        seed=17,
        precision="float64",
    ).cpu()
    native = BaseFitting.deserialize(head.serialize())
    assert isinstance(native, DensityFittingNet)
    serialized = native.serialize()
    assert serialized["type"] == "density"
    restored = TorchBaseFitting.deserialize(serialized).cpu()
    assert isinstance(restored, TorchDensity)
    for fitting in (head, native):
        definition = fitting.output_def()
        assert set(definition.keys()) == {"density"}
        density = definition["density"]
        assert density.shape == [1]
        assert not (
            density.reducible or density.r_differentiable or density.c_differentiable
        )
    native.set_return_middle_output(True)
    assert "middle_output" in native.output_def().keys()
    native.set_return_middle_output(False)
    rng = np.random.default_rng(23)
    descriptors = rng.normal(size=(2, 5, 3))
    types = rng.integers(2, size=(2, 5))
    frame = rng.normal(size=(2, 1))
    args = torch.from_numpy(descriptors), torch.from_numpy(types)
    expected = head(*args, fparam=torch.from_numpy(frame))["density"].detach().numpy()
    assert expected.shape == (2, 5, 1)
    result = native(descriptors, types, fparam=frame)["density"]
    assert result.shape == expected.shape
    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-12,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        restored(*args, fparam=torch.from_numpy(frame))["density"].detach().numpy(),
        expected,
        atol=1e-12,
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="atomic parameters"):
        DensityFittingNet(2, 3, numb_aparam=1)
