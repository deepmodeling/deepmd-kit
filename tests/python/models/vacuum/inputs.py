# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np
import torch

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.dpa4.network.descriptor import (
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from tests.cases.model_inputs.dpa4 import (
    jitter_zero_arrays,
)

TYPE_MAP = ["O", "H"]


BIAS = [[-3.0], [0.5]]


def make_model(
    kind: str,
    charge: bool = False,
    spin: bool = False,
    precision: str = "float64",
    numb_fparam: int = 0,
    numb_aparam: int = 0,
) -> DPAtomicModel:
    """Activate learned condition heads so missing inputs cannot pass by chance."""
    if kind == "dpa1":
        descriptor = DescrptDPA1(
            rcut=4.0,
            rcut_smth=0.5,
            sel=[2],
            ntypes=2,
            attn_layer=0,
            axis_neuron=2,
            neuron=[4, 8],
            precision=precision,
            seed=3,
        )
    elif kind == "dpa2":
        descriptor = DescrptDPA2(
            ntypes=2,
            repinit={
                "rcut": 4.0,
                "rcut_smth": 0.5,
                "nsel": 2,
                "neuron": [4, 8],
                "axis_neuron": 2,
            },
            repformer={
                "rcut": 3.0,
                "rcut_smth": 0.5,
                "nsel": 1,
                "nlayers": 1,
                "g1_dim": 8,
                "g2_dim": 4,
                "axis_neuron": 2,
                "update_g1_has_attn": False,
            },
            precision=precision,
            seed=3,
        )
    elif kind in ("dpa4", "dpa4c"):
        cls = DescrptDPA4 if kind == "dpa4" else DescrptDPA4C
        kwargs = {
            "ntypes": 2,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 2,
            "precision": precision,
            "seed": 3,
            "add_chg_spin_ebd": charge,
            "default_chg_spin": [0, 1] if charge else None,
            "use_spin": [True, False] if spin else None,
        }
        if kind == "dpa4":
            kwargs.update(sel=8, mmax=1, n_blocks=1)
        descriptor = cls(**kwargs)
        descriptor = cls.deserialize(
            jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(7))
        )
        if kind == "dpa4c" and spin:
            with torch.no_grad():
                descriptor.spin.spin_gate.fill_(1.0)
    else:
        raise ValueError(f"Unknown vacuum descriptor {kind!r}")
    fitting = InvarFitting(
        "energy",
        2,
        descriptor.get_dim_out(),
        1,
        neuron=[8],
        mixed_types=descriptor.mixed_types(),
        precision=precision,
        vacuum_ref=True,
        numb_fparam=numb_fparam,
        numb_aparam=numb_aparam,
        seed=1,
    )
    preset = {"energy": BIAS}
    if charge:
        preset["@charge_spin"] = [[0.0, 3.0], [0.0, 2.0]]
    return DPAtomicModel(
        descriptor,
        fitting,
        type_map=TYPE_MAP,
        preset_out_bias=preset,
    )


def make_model_with_nonzero_mean(
    kind: str, *, numb_fparam: int = 0, numb_aparam: int = 0
) -> DPAtomicModel:
    """Distinguish bounded vacuum descriptors from empty full-neighbor graphs."""
    model = make_model(kind, numb_fparam=numb_fparam, numb_aparam=numb_aparam)
    descriptor = model.descriptor
    blocks = (
        [descriptor.se_atten]
        if kind == "dpa1"
        else [descriptor.repinit, descriptor.repformers]
    )
    for block in blocks:
        block.mean[...] = 0.3
    return model
