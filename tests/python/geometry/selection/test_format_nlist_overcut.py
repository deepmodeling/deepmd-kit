# SPDX-License-Identifier: LGPL-3.0-or-later
"""Padded neighbor lists exclude neighbors beyond the model cutoff.

A simulator may supply an unfiltered neighbor list built at ``rcut + 2``.
In either order, the total and atomic energies from external lists must
match the evaluation with the list built at ``rcut``.
"""

import numpy as np
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)

from ....cases.data.graphs import (
    FixedNeighbors,
)
from .neighbor_models import (
    model_config,
)


def test_overcut_matches_canonical() -> None:
    config = model_config("se_r")
    config["descriptor"]["sel"] = [46, 92, 4]
    model = build(config).cpu().eval()
    coord = 5.5 * np.random.default_rng(20240131).random((1, 6, 3))
    atype = np.array([[0, 0, 1, 1, 2, 2]])
    cell = 6.0 * np.eye(3)[None]
    rcut = model.get_rcut()

    def candidates(radius: float) -> FixedNeighbors:
        positions, types, owners, rows = extend_input_and_build_neighbor_list(
            coord, atype, radius, sum(model.get_sel()), mixed_types=True, box=cell
        )
        return FixedNeighbors(positions, types, rows, owners)

    inputs = tuple(map(torch.from_numpy, (coord, atype, cell)))
    reference = forward_graph(model, *inputs, neighbor_list=candidates(rcut))
    extended = candidates(rcut + 2.0)
    center, slot = np.nonzero(extended.slots[0] >= 0)
    image = extended.slots[0, center, slot]
    displacement = extended.positions.reshape(-1, 3)[image] - coord[0, center]
    assert (np.linalg.norm(displacement, axis=1) > rcut).any()
    for rows in (extended.slots, extended.slots[..., ::-1]):
        provider = FixedNeighbors(
            extended.positions, extended.types, rows, extended.owners, selected=False
        )
        actual = forward_graph(model, *inputs, neighbor_list=provider)
        for key in ("energy", "atom_energy"):
            torch.testing.assert_close(
                actual[key], reference[key], rtol=1e-10, atol=1e-10
            )
