# SPDX-License-Identifier: LGPL-3.0-or-later
"""Energy models for neighbor search dispatch and numerical comparisons."""

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.tensors.device import (
    default_device,
)

GLOBAL_SEED = 20240101


def _make_model() -> EnergyModel:
    rcut, rcut_smth, sel, nt = 6.0, 2.0, 20, 2
    ds = DescrptDPA1(
        rcut,
        rcut_smth,
        sel,
        nt,
        neuron=[3, 6],
        axis_neuron=2,
        attn=4,
        attn_layer=0,
        attn_dotr=True,
        attn_mask=False,
        activation_function="tanh",
        set_davg_zero=False,
        type_one_side=True,
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(default_device())
    return _energy_model(ds)


def _energy_model(ds: DescrptDPA1 | DescrptSeA) -> EnergyModel:
    ft = InvarFitting(
        "energy",
        ds.get_ntypes(),
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        precision="float64",
        seed=GLOBAL_SEED,
    ).to(default_device())
    return EnergyModel(ds, ft, type_map=["O", "H"]).to(default_device())
