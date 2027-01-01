# SPDX-License-Identifier: LGPL-3.0-or-later
"""Topologies an atomic model declares beside its neighbor graph.

An interaction that the short-range neighbor graph cannot describe reads a
topology of its own, declared by name (see
:meth:`~deepmd.dpmodel.composition.terms.site.BaseAtomicModel.required_topologies`):

- :data:`~.all_pairs.ALL_PAIRS`, the pairs of the non-periodic frames;
- :data:`~.reciprocal.K_GRID` and :data:`~.reciprocal.PME_MESH`,
  the reciprocal space of the periodic frames.

Each topology declares whether its active entries require a periodic cell
(``PERIODIC``), the geometry fields (``GEOMETRY``), the energy's autograd leaves
(``LEAVES``) and the dynamic axes of each field (``AXES``). These declarations
determine the boundary conditions, precision and input layout of a graph.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
    KGrid,
    MeshGrid,
    UniformMesh,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    Topology = PairGraph | KGrid | MeshGrid

TOPOLOGY_TYPES: dict[str, type] = {
    ALL_PAIRS: PairGraph,
    K_GRID: KGrid,
    PME_MESH: UniformMesh,
}
"""The dataclass of every topology name."""


def has_periodic_topology(names: Iterable[str]) -> bool:
    """Validate the declarations and identify terms active on periodic cells."""
    periodic = False
    for name in names:
        if name not in TOPOLOGY_TYPES:
            raise ValueError(
                f"unknown topology {name!r}; expected one of {tuple(TOPOLOGY_TYPES)}"
            )
        periodic |= TOPOLOGY_TYPES[name].PERIODIC
    return periodic
