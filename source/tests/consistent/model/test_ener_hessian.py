# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check derivatives on a periodic water frame with atoms across a boundary."""

import numpy as np
import pytest

from deepmd.dpmodel.model.model import (
    get_model,
)
from deepmd.utils.argcheck import (
    model_args,
)

from .common import (
    _water_inputs,
)


def test_periodic_energy_derivatives() -> None:
    """Differentiate the scalar energy in local coordinates and homogeneous strain."""
    torch = pytest.importorskip("torch")
    from deepmd.execution.runtime.tensor import (
        to_torch_tensor,
    )
    from deepmd.model import (
        EnergyModel,
    )

    data = model_args().normalize_value(
        {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 0.50,
                "rcut": 6.00,
                "neuron": [
                    3,
                    6,
                ],
                "resnet_dt": False,
                "axis_neuron": 2,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "neuron": [
                    5,
                    5,
                ],
                "resnet_dt": True,
                "precision": "float64",
                "seed": 1,
            },
        }
    )
    reference = get_model(data)
    coords, types, box = _water_inputs()
    expected = reference(coords, types, box=box)
    model = EnergyModel.deserialize(reference.serialize())
    model.enable_hessian()
    coord = to_torch_tensor(coords).requires_grad_(True)
    atype = to_torch_tensor(types)
    cell = to_torch_tensor(box).reshape(1, 3, 3)
    output = model(coord, atype, box=cell)
    for key in ("energy", "atom_energy"):
        np.testing.assert_allclose(
            output[key].detach().cpu().numpy(), expected[key], rtol=1e-10, atol=1e-10
        )

    # The scalar graph differentiates through the periodic images of each local
    # coordinate. The model's Hessian instead folds the two extended axes.
    strain = torch.eye(3, device=coord.device, dtype=coord.dtype, requires_grad=True)

    def energy(position: torch.Tensor) -> torch.Tensor:
        return model(
            position @ strain,
            atype,
            box=cell @ strain,
            request=frozenset({"energy"}),
        )["energy"].sum()

    grad, stress = torch.autograd.grad(energy(coord), (coord, strain))
    hessian = torch.autograd.functional.hessian(energy, coord)
    for key, value in (("force", -grad), ("virial", -stress), ("hessian", hessian)):
        torch.testing.assert_close(
            output[key], value.reshape_as(output[key]), rtol=1e-10, atol=1e-10
        )
