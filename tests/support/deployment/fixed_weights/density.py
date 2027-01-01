# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze CPU density programs and compare packed predictions with isolated queries."""

import numpy as np
import torch

from deepmd import (
    execution,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.deploy import (
    freeze,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.infer import (
    open_session,
)
from tests.support.deployment.artifacts.expected import (
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)


def main() -> None:
    directory = model_dir(create=True)
    definition = {
        "type_map": ["O", "H", "X"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [2, 2, 0],
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "env_protection": 0.1,
            "neuron": [3],
            "axis_neuron": 2,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "density",
            "neuron": [4],
            "precision": "float64",
            "seed": 17,
        },
    }
    # Both frames start at the same query. The second also includes an
    # isolated query and a vacant atom slot at a distinct row index.
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 0]])
    types = np.array([0, 1, 1, 0, -1])
    grid = np.array([[0.3, 0, 0], [0.3, 0, 0], [0, 1.5, 0], [8, 0, 0], [0, 2.2, 0]])
    frames = AtomicFrames(
        xyz,
        types,
        conditions={"grid": grid},
        slot_offsets=np.array([0, 2, 5]),
        point_offsets=np.array([0, 1, 5]),
    )
    model = build(definition).eval()
    # Omit the vacancy and evaluate each point alone in the source model.
    expected = np.empty(5)
    with open_session(model, device="cpu") as session:
        for i, point in enumerate(grid):
            atoms = slice(0, 2) if i == 0 else slice(2, 4)
            single = AtomicFrames(
                xyz[atoms], types[atoms], conditions={"grid": point[None]}
            )
            result = session.predict(single, outputs=("density",))
            assert result.valid("density").item()
            expected[i] = result["density"].item()
    assert np.all(np.diff(np.sort(expected)) > 1e-10)

    request = execution.Request(outputs=("density",))
    cpu = execution.Target(torch.device("cpu"), geometry_dtype=torch.float64)
    for name, excluded in (("density", False), ("density_excluded", True)):
        if excluded:
            model.atomic_model.reinit_atom_exclude([2])
        target = directory / f"{name}.pt2"
        freeze(model, target, entries=((request, cpu),))
        with open_session(target, device="cpu") as session:
            for batch, order in (
                (frames, [0, 1, 2, 3, 4]),
                (frames.take(np.array([1, 0])), [1, 2, 3, 4, 0]),
            ):
                packed = session.predict(batch, outputs=("density",))
                np.testing.assert_array_equal(packed.slot_offsets, batch.slot_offsets)
                np.testing.assert_array_equal(packed.point_offsets, batch.point_offsets)
                np.testing.assert_array_equal(
                    packed.valid("density"), np.full(5, not excluded)
                )
                if not excluded:
                    np.testing.assert_allclose(
                        packed["density"], expected[order], atol=1e-10, rtol=0
                    )
    write_expected_ref(
        directory / "density.expected",
        {"open": {"xyz": xyz, "types": types, "grid": grid, "density": expected}},
        __file__,
    )


if __name__ == "__main__":
    main()
