# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-atom subtraction with ranked and full neighborhoods."""

import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.vacuum_reference import (
    BIAS,
    PRESET,
    TYPE_MAP,
)


@pytest.mark.parametrize(
    "descriptor",
    [
        {"type": "se_e2_a", "sel": [10, 10], "neuron": [4, 8]},
        {"type": "dpa1", "sel": [20], "neuron": [6, 12], "attn_layer": 0},
    ],
    ids=["se-e2-a", "dpa1"],
)
def test_isolated_atoms_and_reference_subtraction(descriptor: dict) -> None:
    """Reference subtraction and bias folding agree for isolated atoms and clusters."""

    def model(vacuum_ref: bool, preset: bool = True) -> EnergyModel:
        potential = build(
            {
                "type_map": TYPE_MAP,
                "descriptor": {
                    **descriptor,
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "axis_neuron": 2,
                    "seed": 1,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [8, 8],
                    "vacuum_ref": vacuum_ref,
                    "seed": 1,
                },
                "preset_out_bias": PRESET if preset else None,
            }
        )
        bias = potential.get_fitting_net().bias_atom_e
        bias.copy_(torch.as_tensor(BIAS, device=bias.device))
        return potential.eval()

    vacuum = model(True)
    plain = model(False)
    bias = torch.as_tensor(BIAS, device=vacuum.get_out_bias().device)
    coord = bias.new_tensor([[[0, 0, 0], [0, 1, 0], [0.8, 0.6, 0]]])
    types = torch.tensor([[0, 1, 1]], device=coord.device)
    isolated = (coord.new_zeros((2, 1, 3)), types[:, :2].T)
    request = frozenset({"atom_energy"})
    direct = forward_graph(plain, coord, types, request=request)["atom_energy"]
    reference = (
        forward_graph(plain, *isolated, request=request)["atom_energy"][:, 0] - bias
    )
    assert reference.abs().max() > 1e-8
    expected = direct - reference[types]
    # A nonmagnetic descriptor ignores spin in the statistics graph.
    for potential, target in ((plain, direct), (vacuum, expected)):
        result = forward_graph(
            potential, coord, types, spin=torch.ones_like(coord), request=request
        )
        torch.testing.assert_close(
            result["atom_energy"], target, rtol=1e-10, atol=1e-10
        )
    for folded in (False, True):
        if folded:
            vacuum.fold_vacuum_reference()
            assert not vacuum.get_fitting_net().vacuum_ref
        actual = forward_graph(vacuum, coord, types, request=request)["atom_energy"]
        single = forward_graph(vacuum, *isolated, request=request)["atom_energy"][:, 0]
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(single, bias, rtol=1e-10, atol=1e-10)

    # The same fitted bias without a preset supplies no isolated reference.
    unreferenced = model(True, preset=False)
    assert not unreferenced.get_fitting_net().needs_vacuum_descriptor()
    unreferenced.fold_vacuum_reference()
    torch.testing.assert_close(unreferenced.get_fitting_net().bias_atom_e, bias)
    torch.testing.assert_close(
        forward_graph(unreferenced, coord, types, request=request)["atom_energy"],
        direct,
        rtol=1e-12,
        atol=1e-12,
    )
