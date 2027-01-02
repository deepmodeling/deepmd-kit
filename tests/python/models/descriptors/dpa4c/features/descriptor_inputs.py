# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared inputs and active descriptor configurations for DPA4C."""

from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.local.dense import (
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.execution.search.dense import (
    extend_input_and_build_neighbor_list,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.cases.model_inputs.dpa4c import (
    activate_blocks,
)

CONFIG = {
    "rcut": 3.0,
    "ntypes": 2,
    "channels": 8,
    "lmax": 2,
    "n_radial": 4,
    "precision": "float64",
    "seed": 17,
}
BLOCK_CONFIG = {
    "ntypes": 2,
    "channels": 32,
    "lmax": 3,
    "precision": "float64",
    "seed": 61,
}
SPIN_CONFIG = {**CONFIG, "seed": 23, "use_spin": [True, False]}

# With this edge in Å, the five-atom cluster has four frozen bonds, four
# bonds in the transition zone and two beyond the contact edge.
CLAMP_EDGE = 1.8
CLAMP = {"contact_clamp": 0.75, "type_map": ["O", "H"]}


def tensor_cluster() -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the coordinates and types to the selected device."""
    positions, site_types = five_atom_cluster()
    return torch.tensor(positions, device=default_device()), torch.tensor(
        site_types, device=default_device()
    )


def active_descriptor(**structure: Any) -> DescrptDPA4C:
    """Set the contact distances and open all message-passing paths."""
    descriptor = DescrptDPA4C(**{**CONFIG, "channels": 16, **structure}).to(
        default_device()
    )
    if descriptor.contact_clamp is not None:
        descriptor.contact_clamp.edges.fill_(CLAMP_EDGE)
    activate_blocks(descriptor)
    return descriptor


def dense_inputs(
    descriptor: DescrptDPA4C,
    coord: torch.Tensor | np.ndarray | None = None,
    atype: torch.Tensor | np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a complete bounded neighbor list for a small test system."""
    if coord is None or atype is None:
        positions, types = five_atom_cluster()
        if coord is None:
            coord = positions
        if atype is None:
            atype = types
    return extend_input_and_build_neighbor_list(
        torch.as_tensor(coord, device=descriptor.mean.device),
        torch.as_tensor(atype, device=descriptor.mean.device),
        descriptor.get_rcut(),
        [8],
        mixed_types=True,
        box=None,
    )


def evaluate(
    descriptor: DescrptDPA4C,
    coord: torch.Tensor | np.ndarray | None = None,
    atype: torch.Tensor | np.ndarray | None = None,
) -> torch.Tensor:
    """Evaluate a small cluster through the dense descriptor interface."""
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, coord, atype)
    return descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0]


def build_graph(
    descriptor: DescrptDPA4C,
    coord: torch.Tensor | np.ndarray | None = None,
    atype: torch.Tensor | np.ndarray | None = None,
) -> tuple[NeighborGraph, torch.Tensor]:
    """Build the flat neighbor graph consumed by the graph-native equations."""
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, coord, atype)
    return graph_from_dense_quartet(coord_ext, atype_ext, nlist, mapping)


def edge_features(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype_local: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the masked edge amplitudes, harmonics, and cutoff envelope."""
    return descriptor.build_edge_features(
        graph,
        atype_local,
        descriptor.pair_film.pair_latent(descriptor.type_embedding()),
    )[:3]


def orthogonal_matrix(rng: np.random.Generator, determinant: float) -> np.ndarray:
    """Draw an orthogonal transformation with the requested orientation."""
    rotation, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.diag(upper))
    if np.linalg.det(rotation) * determinant < 0.0:
        rotation[:, 0] *= -1.0
    np.testing.assert_allclose(np.linalg.det(rotation), determinant, rtol=1e-12)
    return rotation


@torch.no_grad()
def make_spin_descriptor(**overrides: object) -> DescrptDPA4C:
    """Open the spin gate so the magnetic terms contribute to the output."""
    descriptor = DescrptDPA4C(**{**SPIN_CONFIG, **overrides})
    if descriptor.spin is not None:
        descriptor.spin.spin_gate.fill_(1.0)
    return descriptor


@torch.no_grad()
def make_charge_descriptor(
    *,
    activate: bool = True,
    **overrides: object,
) -> DescrptDPA4C:
    """Activate the initially zero condition head with reproducible weights."""
    descriptor = DescrptDPA4C(
        **{**CONFIG, "default_chg_spin": [0.0, 1.0], **overrides},
        add_chg_spin_ebd=True,
    )
    if activate:
        head = descriptor.charge_spin_embedding.network.layers[-1]
        values = np.random.default_rng(17).normal(0.0, 0.5, size=head.w.shape)
        head.w.copy_(head.w.new_tensor(values))
    return descriptor
