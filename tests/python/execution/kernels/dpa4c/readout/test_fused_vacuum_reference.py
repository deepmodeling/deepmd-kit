# SPDX-License-Identifier: LGPL-3.0-or-later
"""The fused inference operators serve the isolated-atom reference through the bias.

On a fitting without conditioning the reference output of every type is a
constant, so the model-level fused energy/force route hands the operators the
bias minus that constant and reproduces the autograd route exactly: an
isolated atom gives its bias and a cluster gives the referenced energies.
"""

from unittest.mock import (
    patch,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.binding.outputs import (
    evaluate_graph_outputs,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
    forward_graph,
)
from deepmd.execution.kernels.device.nv.readout import dpa4c as graph_compress
from deepmd.execution.kernels.dpa4c import (
    selection,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from deepmd.tensors.device import (
    default_device,
)

RCUT = 4.0
BIAS = np.array([[-3.0], [0.5]])


pytestmark = pytest.mark.usefixtures("kernel_device")


def make_dpa4c(numb_fparam: int = 0) -> EnergyModel:
    descriptor = DescrptDPA4C(
        rcut=RCUT,
        ntypes=2,
        channels=32,
        lmax=2,
        n_radial=8,
        precision="float32",
        seed=17,
    )
    fitting = EnergyFittingNet(
        2,
        descriptor.get_dim_out(),
        neuron=[32, 32],
        mixed_types=True,
        precision="float32",
        resnet_dt=False,
        activation_function="tanh",
        vacuum_ref=True,
        numb_fparam=numb_fparam,
        seed=1,
    )
    fitting["bias_atom_e"] = BIAS.copy()
    return (
        EnergyModel(
            descriptor,
            fitting,
            type_map=["O", "H"],
            preset_out_bias={"energy": BIAS.tolist()},
        )
        .to(default_device())
        .eval()
    )


def fused_and_autograd(
    model: EnergyModel, coord: np.ndarray, atype: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coord_t = torch.as_tensor(coord, dtype=torch.float64, device=default_device())
    atype_t = torch.as_tensor(atype, dtype=torch.long, device=default_device())
    graph = build_neighbor_graph(
        coord_t, atype_t, None, RCUT, with_csr=True, canonicalize=True
    )
    with patch.object(
        graph_compress,
        "dpa4c_graph_compress_energy_force",
        wraps=graph_compress.dpa4c_graph_compress_energy_force,
    ) as operator:
        fused = evaluate_graph_outputs(model, GraphInputs(graph, atype_t.reshape(-1)))
        operator.assert_called_once()
    autograd = model.atomic_model.forward_common_atomic_graph(
        graph, atype_t.reshape(-1)
    )
    return (
        fused["energy"][:, 0].detach().cpu().numpy(),
        autograd["energy"][:, 0].detach().cpu().numpy(),
    )


@pytest.mark.native_ci
@pytest.mark.skipif(
    not graph_compress.ef_op_available(),
    reason="Requires native DPA4C energy and forces",
)
def test_fused_route_matches_autograd_with_vacuum_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = make_dpa4c()
    model.get_descriptor().enable_compression(0.5)
    rng = np.random.default_rng(0)
    coord = rng.normal(size=(2, 6, 3)) * 1.2
    atype = np.array([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 1, 0]])
    fused, autograd = fused_and_autograd(model, coord, atype)
    np.testing.assert_allclose(fused, autograd, rtol=1e-6, atol=1e-6)
    fused_iso, _ = fused_and_autograd(model, np.zeros((2, 1, 3)), np.array([[0], [1]]))
    np.testing.assert_allclose(fused_iso, BIAS[:, 0], rtol=1e-6, atol=1e-6)


def test_fused_route_yields_to_autograd_with_fparam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equal structures with distinct frame conditions need distinct references."""
    monkeypatch.setenv("DP_CUDA_INFER", "2")
    model = make_dpa4c(numb_fparam=1)
    descriptor = model.get_descriptor()
    descriptor.enable_compression(0.5)
    coords = torch.tensor(
        [[[0, 0, 0], [1, 0, 0]]], dtype=torch.float64, device=default_device()
    )
    types = torch.tensor([[0, 1]], device=default_device())
    condition = coords.new_tensor([[0.0], [2.0]])
    with patch.object(
        selection,
        "resolve_fused_energy_force",
        wraps=selection.resolve_fused_energy_force,
    ) as fused:
        result = forward_graph(
            model, coords.repeat(2, 1, 1), types.repeat(2, 1), fparam=condition
        )
        fused.assert_not_called()
    assert not torch.equal(result["energy"][0], result["energy"][1])
    for i, row in enumerate(condition):
        single = forward_graph(model, coords, types, fparam=row[None])
        for field in ("energy", "force"):
            torch.testing.assert_close(result[field][i], single[field][0])
    # Both atoms are isolated, so each condition must subtract its own
    # vacuum contribution and leave just the element bias.
    isolated = coords.repeat(2, 1, 1)
    isolated[:, 1, 0] = 2 * RCUT
    result = forward_graph(model, isolated, types.repeat(2, 1), fparam=condition)
    expected = result["atom_energy"].new_tensor(BIAS).expand(2, -1, -1)
    torch.testing.assert_close(result["atom_energy"], expected, rtol=1e-6, atol=1e-6)
    assert not result["force"].any()
