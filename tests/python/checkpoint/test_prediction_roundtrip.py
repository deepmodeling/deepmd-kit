# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reopen saved weights and compare full and per-site predictions."""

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
from tests.cases.data.water import (
    water_inputs,
)
from tests.cases.model_inputs.se_a import (
    model_params,
)


@pytest.mark.parametrize("case", ["energy", "conditioned", "excluded", "property"])
def test_reopened_predictions(tmp_path: Path, case: str) -> None:
    """Stored parameters, pair exclusions and readout axes survive a round trip."""
    positions, types, cell = water_inputs()
    definition = model_params(rcut=6.0, seed=1)
    definition["type_map"] = ["O", "H"]
    conditions = {}
    if case == "conditioned":
        definition["fitting_net"].update(numb_fparam=2, numb_aparam=2)
        conditions = {
            "fparam": np.array([[1.0, 2.0]]),
            "aparam": np.arange(2 * types.size, dtype=np.float64).reshape(1, -1, 2),
        }
    elif case == "excluded":
        definition["pair_exclude_types"] = [[0, 1]]
    elif case == "property":
        definition["fitting_net"].update(
            type="property",
            property_name="spectrum",
            task_dim=3,
            distinguish_types=True,
        )

    model = build(definition).cpu().eval()
    # The serialized offset cannot be reconstructed from the component seeds.
    with torch.no_grad():
        model.atomic_model.out_bias[:, 1].add_(0.25)
    if case == "property":
        totals = ("spectrum",)
        shapes = {"spectrum": (1, 3), "atom_spectrum": (1, types.size, 3)}
    else:
        totals = ("energy", "force", "virial")
        shapes = {
            "energy": (1,),
            "force": positions.shape,
            "virial": (1, 3, 3),
            "atom_energy": types.shape,
            "atom_virial": (*types.shape, 3, 3),
        }

    # The first water molecule crosses the periodic boundary.
    references = []
    for box in (cell.reshape(3, 3), None):
        frames = AtomicFrames(
            positions,
            types,
            type_map=("O", "H"),
            pbc=box is not None,
            cell=box,
            conditions=conditions,
        )
        direct = forward_graph(
            model,
            torch.from_numpy(positions),
            torch.from_numpy(types),
            box=None if box is None else torch.from_numpy(box[None]),
            do_atomic_virial=True,
            **{name: torch.from_numpy(values) for name, values in conditions.items()},
        )
        values = {
            name: direct[name].detach().numpy().reshape(shape)
            for name, shape in shapes.items()
        }
        references.append((frames, values))

    path = tmp_path / "model.pt"
    checkpoint.write(path, model)
    stored = checkpoint.read(path)
    torch.testing.assert_close(
        stored.restore().cpu().state_dict(), model.state_dict(), rtol=0, atol=0
    )
    assert stored.definition == model.definition
    with infer.open_session(stored, device="cpu") as session:
        for frames, expected in references:
            full = session.predict(frames, outputs=tuple(shapes))
            subset = session.predict(frames, outputs=totals)
            assert full.keys() == expected.keys()
            assert set(subset) == set(totals)
            for name, value in full.items():
                assert full.valid(name).all() and np.isfinite(value).all()
                np.testing.assert_allclose(
                    value, expected[name], rtol=1e-12, atol=1e-12
                )
            for name in totals:
                np.testing.assert_allclose(
                    full[name], subset[name], rtol=1e-12, atol=1e-12
                )
            if case != "property":
                np.testing.assert_allclose(full["force"].sum(axis=1), 0.0, atol=1e-12)
                np.testing.assert_allclose(
                    full["atom_virial"].sum(axis=1),
                    full["virial"],
                    rtol=1e-12,
                    atol=1e-12,
                )
