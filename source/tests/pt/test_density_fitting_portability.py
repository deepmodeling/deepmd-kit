# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import pytest
import torch

from deepmd.dpmodel.fitting import (
    DensityFittingNet,
)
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
    native = DensityFittingNet.deserialize(head.serialize())
    restored = TorchDensity.deserialize(native.serialize()).cpu()
    rng = np.random.default_rng(23)
    descriptors = rng.normal(size=(2, 5, 3))
    types = rng.integers(2, size=(2, 5))
    frame = rng.normal(size=(2, 1))
    args = torch.from_numpy(descriptors), torch.from_numpy(types)
    expected = head(*args, fparam=torch.from_numpy(frame))["density"].detach().numpy()
    assert expected.shape == (2, 5, 1)
    np.testing.assert_allclose(
        native(descriptors, types, fparam=frame)["density"],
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
