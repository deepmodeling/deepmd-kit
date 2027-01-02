# SPDX-License-Identifier: LGPL-3.0-or-later
"""Named property and tensor outputs, reductions and response axes."""

from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    deploy,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.definition.presets import (
    expand_model_preset,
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
from tests.cases.model_inputs.dpa4c import (
    activate_charge_projection,
)
from tests.cases.model_inputs.se_a import (
    model_params,
)


@pytest.mark.parametrize("kind", ["dipole", "polar"])
def test_tensor_checkpoint_outputs(kind: str, tmp_path: Path) -> None:
    """Atomic responses use the original slot axis even after a component axis."""
    params = model_params()
    params["fitting_net"] = {"type": kind, "neuron": [8, 8], "seed": GLOBAL_SEED}
    model = build(params).to(default_device()).eval()
    path = tmp_path / f"{kind}.pt"
    checkpoint.write(path, model)
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0, 2, (2, 4, 3))
    types = np.array([[0, 0, 1, 0], [1, -1, 0, 0]], dtype=np.int64)
    frames = AtomicFrames(coords, types)
    reference = forward_graph(
        model,
        torch.as_tensor(coords, device=default_device()),
        torch.as_tensor(types, device=default_device()),
        do_atomic_virial=True,
    )
    frame = f"global_{kind}"
    with infer.open_session(path) as session:
        result = session.predict(frames, outputs=(frame, kind))
        np.testing.assert_array_equal(result.valid(kind), types >= 0)
        for key, actual in result.items():
            expected = reference[key].detach().cpu().numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        if kind == "polar":
            assert result[frame].shape == (2, 3, 3)
            return

        names = ("dipole_force", "dipole_virial", "dipole_atom_virial")
        response = session.predict(frames, outputs=names, batch_size=1)
        forces = response["dipole_force"]
        assert forces.shape == (2, 3, 4, 3)
        np.testing.assert_array_equal(response.valid("dipole_force"), types >= 0)
        np.testing.assert_allclose(
            response["dipole_atom_virial"].sum(2),
            response["dipole_virial"],
            rtol=1e-10,
            atol=1e-10,
        )
        shift = np.zeros_like(coords)
        shift[:, 0, 0] = 1e-5
        minus, plus = (
            session.predict(AtomicFrames(x, types), outputs=(frame,))[frame]
            for x in (coords - shift, coords + shift)
        )
        np.testing.assert_allclose(
            forces[:, :, 0, 0], (minus - plus) / 2e-5, rtol=1e-7, atol=1e-8
        )


@pytest.mark.parametrize("kind", ["property", "dos"])
def test_deployed_reduction(kind: str, tmp_path: Path) -> None:
    """Intensive properties average contributors while spectra sum each channel."""
    params = model_params()
    settings = (
        {"property_name": "gap", "task_dim": 3, "intensive": True}
        if kind == "property"
        else {"numb_dos": 2}
    )
    params["fitting_net"] = {
        "type": kind,
        "neuron": [8],
        "seed": GLOBAL_SEED,
        **settings,
    }
    model = build(params).eval()
    name = settings.get("property_name", "dos")
    atom = f"atom_{name}"
    frames = AtomicFrames(np.arange(12, dtype=float).reshape(4, 3) * 0.3, [0, 1, -1, 1])
    with infer.open_session(model) as session:
        reference = session.predict(frames, outputs=(atom, name))
    path = deploy.freeze(model, tmp_path / f"{kind}.pt2").path
    sparse = AtomicFrames(np.zeros((2, 1, 3)), [[0], [-1]])
    with infer.open_session(path) as deployed:
        assert deployed.output_kind == kind
        result = deployed.predict(frames, outputs=(atom, name))
        single = deployed.predict(frames, outputs=(name,))
        reduced = deployed.predict(sparse, outputs=(name,))
    # An empty sum is zero, while an empty mean is undefined.
    np.testing.assert_array_equal(reduced.valid(name), [True, kind == "dos"])
    np.testing.assert_array_equal(reduced[name][1], 0.0)
    np.testing.assert_array_equal(result.valid(atom), [[True, True, False, True]])
    np.testing.assert_array_equal(result.contributions(name), result.valid(atom))
    np.testing.assert_allclose(result[atom], reference[atom], rtol=1e-10, atol=1e-10)
    values = reference[atom][reference.valid(atom)]
    expected = values.mean(0) if kind == "property" else values.sum(0)
    for actual in (single, result):
        np.testing.assert_allclose(actual[name], expected[None], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("preset", ["dpa4.5-nano", "dpa4c-mini"])
def test_property_checkpoint_graph(preset: str, tmp_path: Path) -> None:
    """The checkpoint preserves every neighbor and excludes padded atoms."""
    descriptor = {"seed": GLOBAL_SEED, "add_chg_spin_ebd": True}
    if preset == "dpa4.5-nano":
        descriptor.update(sel=4, random_gamma=False)
    params = expand_model_preset(
        {
            "preset": f"{preset}-v20261111",
            "type": "standard",
            "type_map": ["O", "H"],
            "descriptor": descriptor,
            "fitting_net": {
                "type": "property",
                "property_name": "gap",
                "task_dim": 2,
                "intensive": True,
                "seed": GLOBAL_SEED,
            },
        }
    )
    model = build(params).to(default_device()).eval()
    model.atomic_model.out_bias[0, 1].fill_(0.5)
    if preset == "dpa4c-mini":
        activate_charge_projection(model)
    path = tmp_path / "property.pt"
    coords = np.random.default_rng(GLOBAL_SEED).uniform(0, 3, (2, 8, 3))
    types = np.tile(np.arange(8) % 2, (2, 1))
    types[1, 2:] = -1
    states = np.array([[0.0, 1.0], [1.0, 2.0]])
    inputs = (
        torch.as_tensor(coords, device=default_device()),
        torch.as_tensor(types, device=default_device()),
    )
    conditions = torch.as_tensor(states, device=default_device())
    with torch.no_grad():
        reference = forward_graph(model, *inputs, charge_spin=conditions)
        neutral = forward_graph(
            model, *inputs, charge_spin=conditions[:1].expand_as(conditions)
        )
    assert not torch.allclose(reference["gap"][1], neutral["gap"][1])
    checkpoint.write(path, model)
    frames = AtomicFrames(coords, types, conditions={"charge_spin": states})
    with infer.open_session(path) as session:
        result = session.predict(frames, outputs=("gap", "atom_gap"))
    for key, value in result.items():
        np.testing.assert_allclose(
            value, reference[key].detach().cpu().numpy(), atol=2e-6, rtol=2e-5
        )
