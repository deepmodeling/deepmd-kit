# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learned and tabulated terms for composed models."""

import numpy as np

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)

TABLE = np.array(
    [
        [0.005, 1.0, 2.0, 3.0],
        [0.010, 0.8, 1.6, 2.4],
        [0.015, 0.5, 1.0, 1.5],
        [0.020, 0.25, 0.4, 0.75],
    ]
)


def learned_term(type_map: list[str], seed: int) -> DPAtomicModel:
    ds = DescrptDPA1(
        rcut_smth=0.5,
        rcut=4.0,
        sel=20,
        ntypes=len(type_map),
        neuron=[3, 6],
        axis_neuron=2,
        attn=4,
        attn_layer=2,
        attn_dotr=True,
        attn_mask=False,
        activation_function="tanh",
        set_davg_zero=True,
        type_one_side=True,
        seed=seed,
    )
    ft = InvarFitting(
        "energy",
        len(type_map),
        ds.get_dim_out(),
        1,
        mixed_types=ds.mixed_types(),
        seed=seed,
    )
    return DPAtomicModel(ds, ft, type_map=type_map)
