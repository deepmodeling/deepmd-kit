# SPDX-License-Identifier: LGPL-3.0-or-later
"""Composition of short and long-range contributions in the deployment program."""

from pathlib import (
    Path,
)

import pytest
import torch

from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.compositions.long_range import (
    _batch,
    _fused_config,
    _periodic_model,
)
from tests.cases.data.periodic import (
    _periodic_case,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.python.deploy.entries.frames import (
    freeze_frames,
)
from tests.support.deployment.artifacts.responses import (
    assert_energy_response,
)

pytestmark = pytest.mark.cpu_ci


def test_composed_energy_readout(tmp_path: Path) -> None:
    """A double-precision head retains child and parent biases on owned sites."""
    child = _fused_config("les", False)
    child["fitting_net"]["precision"] = "float64"
    child["long_range"]["charge_net"]["precision"] = "float32"
    config = {
        "type": "linear_ener",
        "type_map": child["type_map"],
        "models": [child],
        "weights": "sum",
    }
    model = build(config).cpu().eval()
    coord, types = _batch(seed=12)
    coord, types = coord.cpu(), types.cpu()
    original = forward_graph(model, coord, types)
    atomic = model.atomic_model
    learned = atomic.models[0]
    with torch.no_grad():
        atomic.out_bias.fill_(1.5)
        learned.out_bias.fill_(-0.25)
        learned.fitting_net.bias_atom_e.fill_(0.2)
    reference = forward_graph(model, coord, types, do_atomic_virial=True)
    assert (reference["energy"] - original["energy"]).abs().min() > 1
    frozen = freeze_frames(model, tmp_path / "energy.pt2", compression="required")
    actual = frozen(AtomicFrames(coord, types))
    assert_energy_response(actual, reference, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual.valid("atom_energy"), types >= 0)


def test_dpa4_mesh_and_cluster(tmp_path: Path) -> None:
    """A DPA4 readout shares geometry-sensitive features with the charge network."""
    model = _periodic_model("les", "ragged", descriptor="dpa4").cpu()
    perturb_parameters(model, 103)
    xyz, types, cell = (torch.from_numpy(value) for value in _periodic_case())
    direct = forward_graph(model, xyz, types, box=cell)
    expected = forward_graph(model, xyz, types, do_atomic_virial=True)
    assert direct["force"].abs().max() > 1e-6
    frozen = freeze_frames(model, tmp_path / "periodic.pt2", periodic="pme")
    assert model.atomic_model.long_range.k_grid_mode == "ragged"
    restored = forward_graph(model, xyz, types, box=cell)
    for name in ("energy", "force", "virial"):
        torch.testing.assert_close(restored[name], direct[name], rtol=0, atol=0)
    assert_energy_response(frozen(AtomicFrames(xyz, types)), expected)
    model.atomic_model.long_range.use_mesh_evaluation()
    mesh = forward_graph(model, xyz, types, box=cell, do_atomic_virial=True)
    actual = frozen(AtomicFrames(xyz, types, cell=cell, pbc=True))
    assert_energy_response(actual, mesh)
    assert_energy_response(frozen(AtomicFrames(xyz, types)), expected)
    torch.testing.assert_close(
        actual["energy"],
        direct["energy"].reshape_as(actual["energy"]),
        rtol=1e-5,
        atol=0,
    )
