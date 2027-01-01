# SPDX-License-Identifier: LGPL-3.0-or-later
"""Metadata and masked site outputs of restored atomic models."""

from collections.abc import (
    Callable,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.composition.terms.switch import (
    DPZBLLinearEnergyAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.dos import (
    DOSFittingNet,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction.descriptor_inputs import (
    dpa1,
    dpa2,
    hybrid,
    se_pair,
)
from tests.python.models.assembly.construction.fitting_inputs import (
    make_components,
)


@pytest.mark.parametrize(
    ("descriptor", "params", "head", "width", "exclude", "zbl"),
    [
        (DescrptSeA, se_pair, EnergyFittingNet, 2, [0], False),
        (DescrptHybrid, hybrid, EnergyFittingNet, 0, [], False),
        (DescrptDPA1, dpa1, DOSFittingNet, 2, [0], False),
        (DescrptSeA, se_pair, DipoleFitting, 0, [], False),
        (DescrptDPA2, dpa2, PolarFitting, 2, [0], False),
        (DescrptDPA1, dpa1, PropertyFittingNet, 2, [0], False),
        (DescrptDPA2, dpa2, EnergyFittingNet, 2, [], True),
    ],
    ids=["energy", "hybrid", "dos", "dipole", "polar", "property", "zbl"],
)
def test_atomic_model_roundtrip(
    descriptor: type,
    params: Callable[..., dict],
    head: type,
    width: int,
    exclude: list[int],
    zbl: bool,
) -> None:
    """Preserve graph requirements and zero only the excluded atom rows."""
    elements = ["O", "H", "B"] if zbl else ["O", "H"]
    sel = [46, 92, 10] if zbl else [46, 92]
    rcut = 5.0
    ds, ft = make_components(
        descriptor, params, head, rcut, sel, elements, numb_param=width
    )
    model = DPAtomicModel(ds, ft, type_map=elements, atom_exclude_types=exclude)
    if zbl:
        table = PairTabAtomicModel(
            SYNTHETIC_THREE_TYPE_TABLE, rcut, sel, type_map=elements
        )
        model = DPZBLLinearEnergyAtomicModel(
            model, table, sw_rmin=0.2, sw_rmax=4.0, smin_alpha=0.1, type_map=elements
        )
    model.to(default_device())
    restored = type(model).deserialize(model.serialize()).to(default_device())
    selected = [i for i in range(len(elements)) if i not in exclude]
    for module in (model, restored):
        assert module.get_type_map() == elements
        assert module.get_rcut() == rcut
        assert module.get_dim_fparam() == module.get_dim_aparam() == width
        assert module.get_sel_type() == ([] if zbl else selected)
        assert not module.is_aparam_nall()
        assert module.get_nnei() == sum(sel)
        assert module.get_ntypes() == len(elements)
        assert module.has_message_passing() == ds.has_message_passing()

    positions = np.array([[0, 0, 0, 0, 1, 0, 0, 0, 1]], dtype=np.float64)
    types = np.array([[0, 0, 1]])
    xyz, species, owners, slots = extend_input_and_build_neighbor_list(
        positions,
        types,
        rcut,
        sel,
        mixed_types=model.mixed_types(),
        box=6.0 * np.eye(3).reshape(1, 9),
    )
    neighbors = FixedNeighbors(xyz, species, slots, owners)
    graph, nodes = neighbors.graph(
        model, lambda x: torch.as_tensor(x, device=default_device())
    )
    conditions = {}
    if width:
        rng = torch.Generator(device=default_device()).manual_seed(GLOBAL_SEED)
        conditions = {
            name: torch.rand(
                count,
                width,
                generator=rng,
                dtype=torch.float64,
                device=default_device(),
            )
            for name, count in (("fparam", 1), ("aparam", types.size))
        }
    result = model(graph, nodes, **conditions)
    torch.testing.assert_close(
        restored(graph, nodes, **conditions), result, rtol=1e-7, atol=0
    )
    mask = torch.tensor(np.isin(types.ravel(), selected), device=default_device())
    torch.testing.assert_close(result["mask"], mask.to(result["mask"]))
    for value in result.values():
        assert value.shape[0] == types.size
        assert torch.isfinite(value).all()
        assert not value[~mask].count_nonzero()
