# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.options.model.composition import (
    model_args,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.water import (
    water_inputs,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
    single_block_config,
)
from tests.python.models.outputs.reference.periodic_water import (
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


def test_graph_hessian_preserves_charge_spin() -> None:
    """The Hessian is evaluated on the explicitly conditioned energy surface."""
    config = single_block_config()
    config["descriptor"]["add_chg_spin_ebd"] = True
    model = build(config)
    data = jitter_zero_arrays(model.serialize(), np.random.default_rng(17))
    model = type(model).deserialize(data).to(default_device()).eval()
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
        requires_grad=True,
    )
    atype = torch.tensor([[0, 1]], dtype=torch.int64, device=default_device())
    box = (5.0 * torch.eye(3, dtype=torch.float64, device=default_device())).reshape(
        1, 9
    )

    def energy(positions: torch.Tensor, charge_spin: torch.Tensor) -> torch.Tensor:
        neighbors = build_neighbor_graph(positions, atype, box, model.get_rcut())
        atomic = model.atomic_model.forward_common_atomic_graph(
            neighbors, atype.reshape(-1), charge_spin=charge_spin
        )
        return atomic["energy"].sum()

    references = []
    for state in ([1.0, 2.0], [0.0, 1.0]):
        charge_spin = coord.new_tensor([state])
        graph = forward_graph(
            model, coord, atype, box, charge_spin=charge_spin, compute_hessian=True
        )
        reference = torch.autograd.functional.hessian(
            lambda positions: energy(positions, charge_spin), coord
        )
        references.append(reference)
        graph_hessian = graph["hessian"]
        assert graph_hessian.shape == (1, 6, 6)
        assert graph_hessian.abs().max().item() > 1e-6
        torch.testing.assert_close(
            graph_hessian,
            reference.reshape_as(graph_hessian),
            rtol=1e-10,
            atol=1e-10,
        )
    assert (references[0] - references[1]).abs().max() > 1e-8
