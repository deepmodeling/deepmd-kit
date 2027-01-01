# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame order, normalized vacancies and full neighborhoods in deployed models."""

from copy import (
    deepcopy,
)
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd import (
    checkpoint,
    infer,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.spin import (
    four_atom_spin_inputs,
)
from tests.cases.model_inputs.dpa1 import (
    DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa4 import (
    dpa4_model_config,
)
from tests.cases.model_inputs.parameters import (
    perturb_parameters,
)
from tests.python.deploy.entries.frames import (
    ENERGY,
    freeze_frames,
)
from tests.support.execution.atomic_energy import (
    atomic_energy_reference,
)

pytestmark = pytest.mark.cpu_ci


def test_dpa1_preserves_vacant_slots(tmp_path: Path) -> None:
    """A nonzero descriptor mean makes vacant neighbor slots observable."""
    config = deepcopy(DPA1_CONFIG)
    config["pair_exclude_types"] = [[0, 1]]
    reference = build(config).cpu().eval()
    mean, _ = reference.get_descriptor().get_stat_mean_and_stddev()
    mean.fill_(0.01)
    # An excluded nearest neighbor leaves the surviving pair in a later slot.
    mean[:, 0, :] *= 2
    # Each frame supplies its own first atom's type to vacant concat slots.
    order = np.array([[0, 1, 2, 3], [1, 0, 2, 3]])
    coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.2, 0.1],
            [0.3, 1.4, 0.2],
            [1.2, 1.1, 0.8],
        ],
        dtype=np.float64,
    )[order]
    atype = np.array([0, 1, 0, 1], dtype=np.int32)[order]
    positions = torch.from_numpy(coord)
    types = torch.from_numpy(atype).long()
    expected_energy = atomic_energy_reference(reference, positions, types, None)[
        "energy_redu"
    ].numpy(force=True)
    assert abs(expected_energy[0, 0] - expected_energy[1, 0]) > 1e-6
    # Dropping vacant slots changes the energy well beyond the parity tolerance.
    full_energy = forward_graph(reference, positions, types)["energy"].numpy(force=True)
    assert np.max(np.abs(expected_energy - full_energy)) > 1e-6

    step = 5e-5
    shifts = np.eye(coord[0].size).reshape(-1, *coord.shape[1:])
    delta = np.concatenate([shifts, -shifts]) * step
    displaced = (coord[:, None] + delta).reshape(-1, *coord.shape[1:])
    displaced_energy = (
        atomic_energy_reference(
            reference,
            torch.from_numpy(displaced),
            types.repeat_interleave(len(delta), dim=0),
            None,
        )["energy_redu"]
        .numpy(force=True)
        .reshape(len(coord), 2, -1)
    )
    expected_force = (
        (displaced_energy[:, 1] - displaced_energy[:, 0]) / (2.0 * step)
    ).reshape(coord.shape)

    reference.restore_neighborhood(True)
    frozen = freeze_frames(reference, tmp_path / "slots.pt2", ENERGY[:3])
    actual = frozen(AtomicFrames(positions, types))
    np.testing.assert_allclose(
        actual["energy"], expected_energy[:, 0], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(actual["force"], expected_force, rtol=1e-10, atol=1e-10)
    expected_virial = expected_force.transpose(0, 2, 1) @ coord
    np.testing.assert_allclose(
        actual["virial"], expected_virial, rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(("family", "width"), [("dpa1", 2), ("dpa4", 2), ("dpa4.5", 1)])
def test_property_neighborhood(tmp_path: Path, family: str, width: int) -> None:
    """Only the selected property is present, including its singleton channel."""
    config = deepcopy(DPA1_CONFIG) if family == "dpa1" else dpa4_model_config()
    config.pop("type", None)
    config["fitting_net"] = {
        "type": "property",
        "task_dim": width,
        "property_name": "gap",
        "neuron": [16],
        "precision": "float64",
        "seed": 1,
    }
    config["descriptor"]["sel"] = 1
    if family == "dpa4.5":
        from deepmd.dpmodel.definition.presets import (
            expand_model_preset,
        )

        config["preset"] = "dpa4.5-nano-v20261111"
        config["descriptor"] = {"sel": 1, "precision": "float64", "seed": 1}
        config = expand_model_preset(config)

    model = build(config).cpu().eval()
    if family == "dpa1":
        model.restore_neighborhood(True)
    else:
        perturb_parameters(model, 99)
    source = tmp_path / "property.pt"
    checkpoint.write(source, model)
    coord, atype, *_ = four_atom_spin_inputs()
    positions, types = torch.from_numpy(coord), torch.from_numpy(atype)
    expected = forward_graph(model, positions, types)
    isolated = forward_graph(model, positions * 20, types)
    names = ("gap", "atom_gap")
    for name in names:
        assert not torch.allclose(expected[name], isolated[name])
    deployed = freeze_frames(source, tmp_path / "property.pt2", names)
    assert set(deployed.entry(False).output_specs) == set(names)
    result = deployed(AtomicFrames(positions, types))
    assert result["gap"].shape == (1, width)
    assert result["atom_gap"].shape == (1, 4, width)
    torch.testing.assert_close(
        dict(result), {name: expected[name] for name in names}, rtol=1e-10, atol=1e-10
    )
    with infer.open_session(source, device="cpu") as session:
        actual = session.predict(AtomicFrames(coord, atype), outputs=names)
    for name in names:
        np.testing.assert_allclose(
            actual[name], expected[name].numpy(force=True), rtol=1e-10, atol=1e-10
        )
