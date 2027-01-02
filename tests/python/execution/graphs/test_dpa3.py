# SPDX-License-Identifier: LGPL-3.0-or-later
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
    RepFlowArgs,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.execution.graph_inputs.slots import (
    _assert_bounded_physics,
    _energy_model,
)


@pytest.mark.parametrize(
    ("dynamic", "periodic", "update_angle", "a_sel"),
    [
        pytest.param(False, False, True, 2, id="static"),
        pytest.param(True, True, True, 2, id="dynamic-periodic"),
        pytest.param(False, True, False, 2, id="edges-periodic"),
        pytest.param(False, False, True, 0, id="empty-static-angle-prefix"),
        pytest.param(True, False, True, 0, id="empty-dynamic-angle-prefix"),
    ],
)
@pytest.mark.usefixtures("deterministic_reductions")
def test_dpa3_graph_energy(
    dynamic: bool, periodic: bool, update_angle: bool, a_sel: int
) -> None:
    """Preserve edge and angle prefixes across multiple message-passing layers."""
    # Without images, center zero selects B, A, C, C. Removing A at the
    # model level shifts both C neighbors forward. Excluding B inside the
    # descriptor leaves just the first C in the two-slot angle prefix.
    # The second frame has a pair exactly at the angle cutoff and, under
    # periodic boundaries, a closer image of the same neighbor.
    coord = torch.tensor(
        [
            [0, 0, 0],
            [1.75, 0, 0],
            [0.6, 0.2, 0.1],
            [0.15, 0.9, 0.2],
            [1.1, 0.35, 0.2],
            [0.4, 1.25, 0.1],
            [0, 4.6, 0],
        ],
        dtype=torch.float64,
        device=default_device(),
    ).repeat(2, 1, 1)
    atype = torch.tensor(
        [[0, 2, 1, 0, 2, 2, 2], [0, 2, -1, -1, -1, -1, -1]], device=default_device()
    )
    box = None
    if periodic:
        box = torch.diag(coord.new_tensor([2.5, 9.0, 9.0])).repeat(2, 1, 1)
        # Atomic virials use the center coordinates in the primary cell.
        coord[0, 4] -= box[0, 0]
    charge_spin = coord.new_tensor([[-1, 2], [1, 3]])
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=3,
        e_rcut=2.75,
        e_rcut_smth=1.0,
        e_sel=4,
        a_rcut=1.75,
        a_rcut_smth=0.75,
        a_sel=a_sel,
        update_angle=update_angle,
        use_dynamic_sel=dynamic,
        smooth_edge_update=dynamic or a_sel == 0,
        sequential_update=dynamic,
        sel_reduce_factor=2.5,
    )
    descriptor = DescrptDPA3(
        3,
        repflow=repflow,
        exclude_types=[(0, 1)],
        use_loc_mapping=not dynamic,
        add_chg_spin_ebd=True,
        concat_output_tebd=True,
        precision="float64",
        seed=GLOBAL_SEED,
    )
    # Distinct scales expose any reindexing after descriptor exclusions.
    mean, stddev = descriptor.get_stat_mean_and_stddev()
    scale = coord.new_tensor([1.0, 1.25, 1.5, 1.75])
    descriptor.set_stat_mean_and_stddev(mean, [stddev[0] * scale[:, None]])
    model = _energy_model(descriptor, ["A", "B", "C"], [[0, 0]])
    _assert_bounded_physics(model, coord, atype, box, charge_spin)


def test_dpa3_angle_cutoff_precision() -> None:
    """Select angles in descriptor precision and use physical distances for virial."""
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=3,
        e_rcut=3.0,
        e_rcut_smth=2.5,
        e_sel=4,
        a_rcut=2.0,
        a_rcut_smth=1.0,
        a_sel=2,
    )
    descriptor = DescrptDPA3(1, repflow=repflow, precision="float32", seed=GLOBAL_SEED)
    model = _energy_model(descriptor, ["A"], []).eval()
    # The FP32 endpoints are exactly 4 and 6. Casting the difference
    # instead would admit the neighbor at a distance of 2 - 2**-23.
    coord = torch.tensor(
        [[[4 + 2**-23, 0, 0], [6, 0, 0]]], dtype=torch.float64, device=default_device()
    )
    atype = torch.zeros((1, 2), dtype=torch.long, device=default_device())
    graph = forward_graph(model, coord, atype)
    exact = forward_graph(model, coord.float().double(), atype)
    torch.testing.assert_close(graph["force"], exact["force"], rtol=0, atol=0)
    assert graph["force"].abs().max() > 0
    virial = graph["force"].transpose(1, 2) @ coord
    torch.testing.assert_close(
        graph["virial"], virial.flatten(1), rtol=1e-12, atol=1e-12
    )


def test_dpa3_exponential_cutoff_force() -> None:
    """A distant edge inside the cutoff has zero weight and finite derivatives."""
    repflow = RepFlowArgs(
        n_dim=8,
        e_dim=6,
        a_dim=4,
        nlayers=2,
        e_rcut=4.0,
        e_rcut_smth=0.5,
        e_sel=2,
        a_rcut=2.0,
        a_rcut_smth=1.0,
        a_sel=1,
        use_exp_switch=True,
    )
    descriptor = DescrptDPA3(1, repflow=repflow, precision="float32", seed=GLOBAL_SEED)
    model = _energy_model(descriptor, ["A"], [])
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]],
        dtype=torch.float64,
        device=default_device(),
    )
    atype = torch.zeros((1, 2), dtype=torch.long, device=default_device())
    result = forward_graph(model, coord, atype)
    torch.testing.assert_close(result["force"], torch.zeros_like(coord))
    result["force"].square().sum().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
