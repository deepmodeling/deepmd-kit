# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check the tabulated pair interaction against a Lennard-Jones potential."""

from pathlib import (
    Path,
)

import numpy as np
import torch
from scipy.interpolate import (
    CubicSpline,
)

from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.data.water import (
    six_atom_inputs,
)


def test_three_type_pairs() -> None:
    """Both ends of each dimer receive half its energy at the last input knot."""
    model = PairTabAtomicModel(
        tab_file=SYNTHETIC_THREE_TYPE_TABLE, rcut=4.0, sel=1, type_map=["O", "H", "B"]
    ).to(default_device())
    types = torch.triu_indices(3, 3, device=default_device()).T.contiguous()
    coord = torch.zeros((6, 2, 3), dtype=torch.float64, device=default_device())
    coord[:, 1, 0] = 1.0
    graph = build_bounded_graph(
        coord, types, None, model.get_rcut(), model.get_nnei(), edge_dtype=coord.dtype
    )
    energies = model(graph, types.flatten())["energy"].reshape(6, 2)
    reference = torch.arange(1, 7, dtype=coord.dtype, device=default_device()) * 0.5
    torch.testing.assert_close(
        energies, reference[:, None].expand(-1, 2), atol=1e-12, rtol=0
    )


def test_pairtab_lennard_jones(tmp_path: Path) -> None:
    """Distinct well depths identify both like pairs and the mixed pair."""
    table = tmp_path / "lj.txt"
    r = np.linspace(1.1, 2.0, 9001)
    v = 4 * (r**-12 - r**-6)
    np.savetxt(table, np.column_stack((r, v, 2 * v, 3 * v)))
    model = PairTabAtomicModel(
        tab_file=str(table), rcut=2.0, sel=4, type_map=["A", "B"]
    ).to(default_device())

    # Each pair contributes once at each endpoint. The last slot is vacant.
    positions = torch.tensor(
        [[0, 0, 0], [1.23456, 0, 0], [0, 1.37453, 0], [1.30302, 1.30781, 0]],
        dtype=torch.float64,
        device=default_device(),
    )
    types = torch.tensor([[0, 1, 0, 1]], device=default_device())

    def pair_energy(model: PairTabAtomicModel) -> torch.Tensor:
        graph = build_bounded_graph(
            positions[None],
            types,
            None,
            model.get_rcut(),
            model.get_nnei(),
            edge_dtype=positions.dtype,
        )
        return model(graph, types.flatten())["energy"].sum()

    before = positions.clone()
    energy = pair_energy(model)
    assert not positions.requires_grad
    torch.testing.assert_close(positions, before)

    # Sum each unordered pair once in the analytic reference.
    positions.requires_grad_()
    i, j = torch.triu_indices(4, 4, offset=1, device=default_device())
    epsilon = 1 + types[0, i] + types[0, j]
    distance = torch.linalg.vector_norm(positions[i] - positions[j], dim=1)
    expected = (4 * epsilon * (distance**-12 - distance**-6)).sum()
    actual = pair_energy(model)
    for value in (energy, actual):
        torch.testing.assert_close(value, expected, atol=1e-10, rtol=0)
    (grad,) = torch.autograd.grad(actual, positions)
    (reference,) = torch.autograd.grad(expected, positions)
    torch.testing.assert_close(grad, reference, atol=1e-9, rtol=0)

    # A checkpoint can supply different coefficients from the source file.
    state = model.state_dict()
    state["tab_data"] = 2 * state["tab_data"]
    model.load_state_dict(state)
    restored = PairTabAtomicModel.deserialize(model.serialize()).to(default_device())
    torch.testing.assert_close(pair_energy(restored), 2 * expected, atol=2e-10, rtol=0)

    # Changing precision must preserve all coefficients through reconstruction.
    restored.float()
    encoded = PairTabAtomicModel.deserialize(restored.serialize()).to(default_device())
    torch.testing.assert_close(encoded.tab_data, restored.tab_data, rtol=0, atol=0)
    torch.testing.assert_close(encoded.tab_info, restored.tab_info, rtol=0, atol=0)


def test_directed_pair_endpoints() -> None:
    """Ordered 2r and 4r potentials give unequal half-energies up to the cutoff."""
    info = np.array([0.0, 1.0, 1.0, 2.0])
    coefficients = np.zeros((2, 2, 1, 4))
    coefficients[0, 1, 0, 2] = 2
    coefficients[1, 0, 0, 2] = 4
    model = PairTabAtomicModel(
        (info, coefficients), rcut=1.0, sel=1, type_map=["O", "H"]
    ).to(default_device())
    xyz = torch.zeros((3, 2, 3), device=default_device(), dtype=torch.float64)
    xyz[:, 1, 0] = xyz.new_tensor([0.0, 0.5, 1.0])
    xyz.requires_grad_()
    types = torch.tensor([[0, 1]] * 3, device=default_device())
    graph = build_bounded_graph(xyz, types, None, 1.0, 1, edge_dtype=xyz.dtype)
    energy = model(graph, types.ravel())["energy"].view(3, 2)
    torch.testing.assert_close(energy, xyz.new_tensor([[0, 0], [0.5, 1], [0, 0]]))
    (force,) = torch.autograd.grad(-(energy * energy.new_tensor([1, 2])).sum(), xyz)
    expected = torch.zeros_like(xyz)
    expected[1, :, 0] = xyz.new_tensor([5, -5])
    torch.testing.assert_close(force, expected)


def test_periodic_pair_response() -> None:
    """Check weighted forces and all strain components against spline derivatives."""
    positions, box, species = six_atom_inputs()
    order = [0, 3, 1, 2, 4, 5]
    x = positions.reshape(6, 3)[order]
    types = np.asarray(species)[order]
    # The directed water reference samples sin(r + (i+j)π/4) at 0.5 Å intervals.
    knots = np.arange(20) * 0.5
    offsets = np.array([[0, 1], [1, 2]]) * (np.pi / 4)
    spline = CubicSpline(knots, np.sin(knots[:, None, None] + offsets))
    coefficients = spline.c.transpose(2, 3, 1, 0) * [0.125, 0.25, 0.5, 1]
    model = PairTabAtomicModel(
        (np.array([0.0, 0.5, 19.0, 2.0]), coefficients),
        rcut=6.0,
        sel=5,
        type_map=["O", "H"],
    ).to(default_device())
    atype = torch.tensor(types[None], device=default_device())
    weights = np.array([0.3, 0.7, 0.2, 1.2, -0.5, 0.1])
    i, j = np.triu_indices(6, 1)
    for tilt in (0.0, 0.3):
        cell = box.reshape(3, 3).copy()
        cell[0, 1] = tilt
        xyz = torch.tensor(x, device=default_device(), requires_grad=True)
        strain = torch.eye(
            3, dtype=xyz.dtype, device=default_device(), requires_grad=True
        )
        graph = build_bounded_graph(
            (xyz @ strain.T)[None],
            atype,
            (xyz.new_tensor(cell) @ strain.T)[None],
            6.0,
            5,
            edge_dtype=xyz.dtype,
        )
        energies = model(graph, atype[0])["energy"].flatten()
        if not tilt:
            # Atomic energies in eV for the unstrained cubic water fixture.
            expected = [
                -0.1306167788188060,
                -0.0255597250848064,
                0.1587325724681873,
                -0.6817885971798407,
                -0.5510062343672764,
                0.0991809936197377,
            ]
            torch.testing.assert_close(
                energies, xyz.new_tensor(expected), rtol=0, atol=1e-8
            )
        force, virial = torch.autograd.grad(
            -energies @ xyz.new_tensor(weights), (xyz, strain)
        )
        # All fifteen nearest images are strictly inside the cutoff. Each
        # undirected pair receives the mean of its two endpoint weights.
        delta = x[j] - x[i]
        delta -= np.rint(delta @ np.linalg.inv(cell)) @ cell
        r = np.linalg.norm(delta, axis=1)
        slope = spline(r, 1)[np.arange(len(r)), types[i], types[j]]
        g = (0.5 * (weights[i] + weights[j]) * slope / r)[:, None] * delta
        expected_force = np.zeros_like(x)
        np.add.at(expected_force, i, g)
        np.add.at(expected_force, j, -g)
        torch.testing.assert_close(
            force, xyz.new_tensor(expected_force), rtol=0, atol=1e-12
        )
        torch.testing.assert_close(
            virial, xyz.new_tensor(-g.T @ delta), rtol=0, atol=1e-12
        )
