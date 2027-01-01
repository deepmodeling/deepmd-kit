# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check derivatives on a periodic water frame with atoms across a boundary."""

import torch

from deepmd.device import (
    to_torch_tensor,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.options.model import (
    model_args,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)

from ....cases.data.water import (
    water_inputs,
)
from ....cases.models.periodic_water import (
    standard_model_config,
)


def test_periodic_energy_derivatives() -> None:
    """Differentiate the scalar energy in local coordinates and homogeneous strain."""
    data = model_args().normalize_value(
        standard_model_config(
            {"neuron": [5, 5]},
            {"rcut_smth": 0.5, "neuron": [3, 6], "axis_neuron": 2},
        )
    )
    model = build(data)
    coords, types, box = water_inputs()
    coord = to_torch_tensor(coords).requires_grad_(True)
    atype = to_torch_tensor(types)
    cell = to_torch_tensor(box).reshape(1, 3, 3)
    output = forward_graph(model, coord, atype, box=cell, compute_hessian=True)
    torch.testing.assert_close(
        output["energy"], output["atom_energy"].sum(dim=1), rtol=1e-10, atol=1e-10
    )

    # The scalar graph differentiates through the periodic images of each local
    # coordinate. The model's Hessian instead folds the two extended axes.
    strain = torch.eye(3, device=coord.device, dtype=coord.dtype, requires_grad=True)

    def energy(position: torch.Tensor) -> torch.Tensor:
        return forward_graph(
            model,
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
