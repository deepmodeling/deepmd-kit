# SPDX-License-Identifier: LGPL-3.0-or-later
"""Isolated-atom reference at the model level on the dpmodel routes.

With ``vacuum_ref`` in the fitting, an isolated atom contributes exactly the
bias of its type, and the energy of a cluster equals the energy of the same
model without the reference minus, for every atom, the network output of an
isolated atom of its type. The graph contains one reference node per type
for both bounded and full neighborhoods.
"""

import numpy as np
import pytest

from deepmd.dpmodel.descriptor.dpa1 import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    InvarFitting,
)
from deepmd.dpmodel.model.ener_model import (
    EnergyModel,
)

from ...cases.models.vacuum_reference import (
    BIAS,
    TYPE_MAP,
)


def make_model(kind: str, vacuum_ref: bool, preset: bool = True) -> EnergyModel:
    if kind == "se_e2_a":
        ds = DescrptSeA(
            rcut=4.0, rcut_smth=0.5, sel=[10, 10], neuron=[4, 8], axis_neuron=2, seed=1
        )
    else:
        ds = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[20],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[6, 12],
            seed=1,
        )
    ft = InvarFitting(
        "energy",
        2,
        ds.get_dim_out(),
        1,
        neuron=[8, 8],
        mixed_types=ds.mixed_types(),
        vacuum_ref=vacuum_ref,
        seed=1,
    )
    ft["bias_atom_e"] = BIAS.copy()
    preset_out_bias = {"energy": BIAS.tolist()} if preset else None
    return EnergyModel(ds, ft, type_map=TYPE_MAP, preset_out_bias=preset_out_bias)


def atom_energies(
    model: EnergyModel, coord: np.ndarray, atype: np.ndarray, method: str | None
) -> np.ndarray:
    ret = model.call_common(coord, atype, None, neighbor_graph_method=method)
    return ret["energy"][..., 0]


@pytest.mark.parametrize(("kind", "method"), [("se_e2_a", None), ("dpa1", "dense")])
def test_isolated_atoms_and_reference_subtraction(
    kind: str, method: str | None
) -> None:
    """Reference subtraction and bias folding agree for isolated atoms and clusters."""
    rng = np.random.default_rng(0)
    coord = rng.normal(size=(2, 6, 3)) * 1.2
    atype = np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]])
    iso_coord = np.zeros((2, 1, 3))
    iso_atype = np.array([[0], [1]])
    vac = make_model(kind, True)
    plain = make_model(kind, False)
    direct = atom_energies(plain, coord, atype, method)
    isolated = atom_energies(plain, iso_coord, iso_atype, method)
    expected = direct - (isolated[:, 0] - BIAS[:, 0])[atype]
    energy = atom_energies(vac, coord, atype, method)
    np.testing.assert_allclose(energy, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        atom_energies(vac, iso_coord, iso_atype, method), BIAS, rtol=1e-10, atol=1e-10
    )

    if kind == "dpa1":
        for model, reference in ((plain, direct), (vac, energy)):
            actual = model.call_common(
                coord,
                atype,
                None,
                spin=np.ones_like(coord),
                neighbor_graph_method=method,
            )
            np.testing.assert_array_equal(actual["energy"][..., 0], reference)

    vac.fold_vacuum_reference()
    assert not vac.atomic_model.fitting_net.vacuum_ref
    assert vac.serialize()["fitting"]["vacuum_ref"] is False
    np.testing.assert_allclose(
        atom_energies(vac, coord, atype, method), energy, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        atom_energies(vac, iso_coord, iso_atype, method), BIAS, rtol=1e-10, atol=1e-10
    )

    # A fitted bias alone supplies no reference for an isolated atom.
    unreferenced = make_model(kind, True, preset=False)
    fitting = unreferenced.atomic_model.fitting_net
    assert not fitting.vacuum_ref and not fitting.needs_vacuum_descriptor()
    np.testing.assert_allclose(
        atom_energies(unreferenced, coord, atype, method),
        direct,
        rtol=1e-12,
        atol=1e-12,
    )
    unreferenced.fold_vacuum_reference()
    np.testing.assert_array_equal(fitting["bias_atom_e"], BIAS)
