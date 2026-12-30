# SPDX-License-Identifier: LGPL-3.0-or-later
"""The fused inference operators serve the isolated-atom reference through the bias.

On a fitting without conditioning the reference output of every type is a
constant, so the model-level fused energy/force route hands the operators the
bias minus that constant and reproduces the autograd route exactly: an
isolated atom gives its bias and a cluster gives the referenced energies.
"""

from unittest.mock import (
    Mock,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.neighbor.graph import (
    build_neighbor_graph,
)
from deepmd.execution.bindings.forward import (
    _fused_energy_force_graph,
)
from deepmd.execution.bindings.models import (
    EnergyModel,
)
from deepmd.execution.descriptors.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.heads.ener_fitting import (
    EnergyFittingNet,
)
from deepmd.execution.kernels.dpa4c.graph_compress import (
    ef_op_available,
)
from deepmd.execution.runtime import (
    env,
)

RCUT = 4.0
BIAS = np.array([[-3.0], [0.5]])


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
        .to(env.DEVICE)
        .eval()
    )


def fused_and_autograd(
    model: EnergyModel, coord: np.ndarray, atype: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    coord_t = torch.as_tensor(coord, dtype=torch.float64, device=env.DEVICE)
    atype_t = torch.as_tensor(atype, dtype=torch.long, device=env.DEVICE)
    graph = build_neighbor_graph(
        coord_t, atype_t, None, RCUT, with_csr=True, canonicalize=True
    )
    fields = model.atomic_output_def().request(None, model.output_kind)
    fused = _fused_energy_force_graph(model, graph, atype_t.reshape(-1), fields)
    assert fused is not None, "the fused energy/force route was not taken"
    autograd = model.atomic_model.forward_common_atomic_graph(
        graph, atype_t.reshape(-1)
    )
    return (
        fused["energy"][:, 0].detach().cpu().numpy(),
        autograd["energy"][:, 0].detach().cpu().numpy(),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused operators need CUDA"
)
def test_fused_route_matches_autograd_with_vacuum_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not ef_op_available():
        pytest.skip("the fused operator library is unavailable")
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
    """A variable reference precludes fusion before any device-specific checks."""
    model = make_dpa4c(numb_fparam=1)
    fused = Mock(return_value=None)
    monkeypatch.setattr(model.get_descriptor(), "fused_energy_force_graph", fused)
    coord_t = torch.zeros((1, 1, 3), dtype=torch.float64, device=env.DEVICE)
    atype_t = torch.zeros((1, 1), dtype=torch.long, device=env.DEVICE)
    graph = build_neighbor_graph(
        coord_t, atype_t, None, RCUT, with_csr=True, canonicalize=True
    )
    fields = model.atomic_output_def().request(None, model.output_kind)
    assert _fused_energy_force_graph(model, graph, atype_t.reshape(-1), fields) is None
    fused.assert_not_called()
