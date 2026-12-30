# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared inputs and active descriptor configurations for DPA4C."""

import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.nlist import (
    extend_input_and_build_neighbor_list,
)

from .....cases.models.dpa4c import (
    attention_weights,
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

COORD = np.array(
    [
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.2, -0.1],
            [-0.4, 0.9, 0.3],
            [0.2, -0.5, 1.2],
            [-0.7, -0.3, -0.8],
        ]
    ],
    dtype=np.float64,
)
ATYPE = np.array([[0, 1, 0, 1, 0]], dtype=np.int64)


def dense_inputs(
    descriptor: DescrptDPA4C,
    coord: Array = COORD,
    atype: Array = ATYPE,
) -> tuple[Array, Array, Array, Array]:
    """Build a complete bounded neighbor list for a small test system."""
    return extend_input_and_build_neighbor_list(
        coord,
        atype,
        descriptor.get_rcut(),
        [8],
        mixed_types=True,
        box=None,
    )


def evaluate(
    descriptor: DescrptDPA4C,
    coord: Array = COORD,
    atype: Array = ATYPE,
) -> Array:
    """Evaluate a small cluster through the dense descriptor interface."""
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, coord, atype)
    return descriptor(coord_ext, atype_ext, nlist, mapping=mapping)[0]


def build_graph(
    descriptor: DescrptDPA4C,
    coord: Array = COORD,
    atype: Array = ATYPE,
) -> tuple[NeighborGraph, Array]:
    """Build the flat neighbor graph consumed by the graph-native equations."""
    coord_ext, atype_ext, mapping, nlist = dense_inputs(descriptor, coord, atype)
    return graph_from_dense_quartet(coord_ext, atype_ext, nlist, mapping)


def edge_features(
    descriptor: DescrptDPA4C,
    graph: NeighborGraph,
    atype_local: Array,
) -> tuple[Array, Array, Array]:
    """Return the masked edge amplitudes, harmonics, and cutoff envelope."""
    return descriptor.build_edge_features(
        graph,
        atype_local,
        descriptor.pair_film.pair_latent(descriptor.type_embedding.call()),
    )[:3]


def randomize_attentions(descriptor: DescrptDPA4C) -> DescrptDPA4C:
    """Draw every zero-initialized map of every further block.

    The output maps start at zero, which makes every block the identity, so a
    contract tested at initialization would not reach the blocks.
    """
    rng = np.random.default_rng(97)
    for block in descriptor.attentions:
        for weight in attention_weights(block):
            weight[...] = rng.normal(size=weight.shape)
    return descriptor


def orthogonal_matrix(rng: np.random.Generator, determinant: float) -> np.ndarray:
    """Draw an orthogonal transformation with the requested orientation."""
    rotation, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.diag(upper))
    if np.linalg.det(rotation) * determinant < 0.0:
        rotation[:, 0] *= -1.0
    np.testing.assert_allclose(np.linalg.det(rotation), determinant, rtol=1e-12)
    return rotation


def make_spin_descriptor(**overrides: object) -> DescrptDPA4C:
    """Open the spin gate so the magnetic terms contribute to the output."""
    descriptor = DescrptDPA4C(**{**SPIN_CONFIG, **overrides})
    if descriptor.spin is not None:
        descriptor.spin.spin_gate[...] = 1.0
    return descriptor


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
        head.w = np.random.default_rng(17).normal(0.0, 0.5, size=head.w.shape)
    return descriptor
