# SPDX-License-Identifier: LGPL-3.0-or-later
"""Flatten and restore the topologies declared by a model."""

from __future__ import (
    annotations,
)

import dataclasses
from typing import (
    TYPE_CHECKING,
)

from deepmd.dpmodel.neighbor.topology.reciprocal import (
    PME_MESH,
    GroupedMesh,
    MeshGrid,
    MeshGroup,
    MeshPlan,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    TOPOLOGY_TYPES,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def topology_flat_fields(topology: Topology) -> tuple[Array, ...]:
    """The tensor fields in declaration order, with one block per FFT group."""
    if isinstance(topology, GroupedMesh):
        return (
            *(getattr(topology, field.name) for field in dataclasses.fields(MeshGrid)),
            *(value for group in topology.groups for value in group),
        )
    return tuple(
        getattr(topology, field.name) for field in dataclasses.fields(topology)
    )


def flatten_topologies(topologies: dict[str, Topology]) -> tuple[Array, ...]:
    """Lay topologies out as positional inputs of a graph lower.

    A compiled or exported graph lower receives the fields of every topology,
    in the order of the dict and of the declaration of each dataclass, after
    its other inputs; :func:`unflatten_topologies` restores them.

    Parameters
    ----------
    topologies
        The topologies by name.

    Returns
    -------
    tuple
        The fields of every topology, concatenated.
    """
    return tuple(
        value
        for topology in topologies.values()
        for value in topology_flat_fields(topology)
    )


def unflatten_topologies(
    names: Sequence[str], values: Sequence[Array], *, mesh_groups: int | None = 1
) -> dict[str, Topology]:
    """Restore topologies laid out by :func:`flatten_topologies`.

    Parameters
    ----------
    names
        The topology names, in the order they were laid out.
    values
        The fields of every topology, concatenated.
    mesh_groups
        Number of FFT groups, or None for a tensor-supplied group layout.

    Returns
    -------
    dict[str, PairGraph | KGrid | MeshGrid]
        The topologies by name.

    Raises
    ------
    ValueError
        If a name is unknown, or the number of values does not match the
        layout of the names.
    """
    topologies = {}
    offset = 0
    for name in names:
        if name not in TOPOLOGY_TYPES:
            raise ValueError(f"unknown topology {name!r}")
        if name == PME_MESH and mesh_groups is not None and mesh_groups > 1:
            start = offset + len(dataclasses.fields(MeshGrid))
            width = len(MeshGroup._fields)
            end = start + width * mesh_groups
            if end > len(values):
                break
            groups = tuple(
                MeshGroup(*values[i : i + width]) for i in range(start, end, width)
            )
            topologies[name] = GroupedMesh(*values[offset:start], groups)
            offset = end
            continue
        cls = (
            MeshPlan
            if name == PME_MESH and mesh_groups is None
            else TOPOLOGY_TYPES[name]
        )
        arity = len(dataclasses.fields(cls))
        if offset + arity > len(values):
            break
        topologies[name] = cls(*values[offset : offset + arity])
        offset += arity
    if len(topologies) != len(names) or offset != len(values):
        raise ValueError(
            f"{len(values)} flattened values given, which do not lay out the "
            f"topologies {tuple(names)}"
        )
    return topologies
