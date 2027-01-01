# SPDX-License-Identifier: LGPL-3.0-or-later
"""Precision of graph geometry, atomic predictions and frame reductions."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.geometry.batch import (
    build_batch_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


class TestCaseSingleFrameWithoutNlist:
    def setUp(self) -> None:
        self.nloc = 3
        self.nf, self.nt = 1, 2
        self.coord = np.array(
            [
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.float64,
        ).reshape([1, self.nloc * 3])
        self.atype = np.array([0, 0, 1], dtype=int).reshape([1, self.nloc])
        self.cell = 2.0 * np.eye(3).reshape([1, 9])
        self.sel = [16, 8]
        self.sel_mix = [24]
        self.rcut = 2.2
        self.rcut_smth = 0.4
        self.atol = 1e-12


@pytest.mark.parametrize(
    ("external", "precision"),
    [(False, "float64"), (True, "float64"), (False, "float32")],
    ids=["periodic", "external-images", "single-precision-edges"],
)
@pytest.mark.usefixtures("deterministic_reductions")
def test_model_precision_and_roundtrip(external: bool, precision: str) -> None:
    """Frame energy and virial retain double precision on either input interface."""
    if external:
        case = TestCaseSingleFrameWithNlist()
        case.setUp()
        positions = case.coord_ext.reshape(case.nf, case.nall, 3)
        provider = FixedNeighbors(positions, case.atype_ext, case.nlist, case.mapping)
        coord = to_torch_tensor(positions[:, : case.nloc])
        types = to_torch_tensor(case.atype_ext[:, : case.nloc])
        box = None
    else:
        case = TestCaseSingleFrameWithoutNlist()
        case.setUp()
        coord = to_torch_tensor(case.coord.reshape(case.nf, case.nloc, 3))
        types = to_torch_tensor(case.atype)
        box = to_torch_tensor(case.cell)
        provider = None
    descriptor = DescrptSeA(
        case.rcut, case.rcut_smth, case.sel, precision=precision, seed=GLOBAL_SEED
    )
    fitting = EnergyFittingNet(
        case.nt,
        descriptor.get_dim_out(),
        mixed_types=descriptor.mixed_types(),
        numb_fparam=2,
        numb_aparam=3,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    model = EnergyModel(descriptor, fitting, type_map=["O", "H"]).eval()

    # Binary fractions separate output rounding from rounding of the inputs.
    frame = (
        torch.arange(case.nf * 2, device=coord.device, dtype=coord.dtype).reshape(
            case.nf, 2
        )
        / 8
    )
    site = (
        torch.arange(coord.numel(), device=coord.device, dtype=coord.dtype).reshape_as(
            coord
        )
        / 8
    )
    params = {"fparam": frame, "aparam": site}
    double = forward_graph(model, coord, types, box, neighbor_list=provider, **params)
    single = forward_graph(
        model, coord.float(), types, box, neighbor_list=provider, **params
    )
    restored = EnergyModel.deserialize(model.serialize()).eval()
    recovered = forward_graph(
        restored, coord, types, box, neighbor_list=provider, **params
    )
    torch.testing.assert_close(recovered, double, rtol=1e-7, atol=0)
    assert (
        set(double)
        == set(single)
        == {"mask", "energy", "atom_energy", "force", "virial"}
    )
    for key, value in double.items():
        assert value.dtype == (torch.int32 if key == "mask" else torch.float64)
        expected = value.float() if key in {"atom_energy", "force"} else value
        torch.testing.assert_close(single[key], expected, rtol=1e-7, atol=0)

    if external:
        return
    with pytest.raises(ValueError, match="fparam"):
        forward_graph(
            model, coord, types, box, fparam=torch.vstack((frame, -frame)), aparam=site
        )

    batch = build_batch_graph(model, None, coord, types, box, None)
    assert batch.graph.edge_vec.dtype == getattr(torch, precision)
    graph = GraphInputs(
        batch.graph, batch.atype, fparam=frame, aparam=site.flatten(0, 1)
    )
    prepared = graph.evaluate(model, {}, input_precision=coord.dtype)
    flat = forward_graph(model, coord, types, box, fparam=frame, aparam=site.flatten(1))
    for key in ("atom_energy", "energy"):
        expected = double[key]
        torch.testing.assert_close(
            prepared[key].reshape_as(expected), expected, rtol=0, atol=0
        )
        torch.testing.assert_close(flat[key], expected, rtol=0, atol=0)
