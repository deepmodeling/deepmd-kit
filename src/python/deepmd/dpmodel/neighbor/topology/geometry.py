# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometry for the long-range interactions of one batch."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    DomainPairs,
    build_pair_graph,
    check_complete_frames,
    empty_pair_graph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
    KGrid,
    MeshGrid,
    build_fixed_k_grid,
    build_k_grid,
    build_mesh_grid,
    empty_k_grid,
    empty_mesh_grid,
)
from deepmd.dpmodel.neighbor.topology.requirements import (
    has_periodic_topology,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

    from deepmd.dpmodel.neighbor.local.exclusions import (
        PairExclusions,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        FrameExchange,
    )
    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def _build_reciprocal(
    name: str,
    box: Array,
    coord: Array,
    n_node: Array,
    params: dict[str, Any],
    packed_mesh: bool,
) -> KGrid | MeshGrid:
    """Build a reciprocal-space topology of periodic frames from its parameters."""
    if "builder" in params:
        return params["builder"](box, coord)
    required = {K_GRID: "k_max", PME_MESH: "spacing"}[name]
    if required not in params:
        raise ValueError(
            f"the {name!r} topology requires its `{required}` build parameter"
        )
    if name == PME_MESH:
        return build_mesh_grid(
            box,
            params["spacing"],
            coord,
            n_node,
            packed=packed_mesh,
            channels=params.get("channels", 1),
            full_fft=params.get("full_fft", False),
        )
    if "bounds" in params:
        return build_fixed_k_grid(box, params["bounds"], params["k_max"], coord, n_node)
    return build_k_grid(box, params["k_max"], coord, n_node)


def build_topologies(
    names: Iterable[str],
    coord: Array,
    n_node: Array,
    box: Array | None = None,
    node_mask: Array | None = None,
    *,
    atype: Array,
    pair_excl: PairExclusions | None = None,
    topology_params: dict[str, dict[str, Any]] | None = None,
    exchange: FrameExchange | None = None,
    packed_mesh: bool = False,
) -> dict[str, Topology | DomainPairs]:
    """Build the topologies an atomic model declares, beside its neighbor graph.

    A batch is periodic when it carries cells. A declaration of the pairs
    alone serves non-periodic batches only. Beside a reciprocal-space
    topology, the pairs of a periodic batch come back guard-only and the
    reciprocal-space topology of a non-periodic batch masked, so that one
    model serves both.

    Parameters
    ----------
    names
        The declared topology names.
    coord
        Node coordinates with shape ``(N, 3)``, frame-major over ``n_node``.
    n_node
        Per-frame node counts with shape ``(nf,)``.
    box
        Simulation cells with shape ``(nf, 9)`` or ``(nf, 3, 3)``, or
        ``None`` for non-periodic systems.
    node_mask
        Validity of the nodes with shape ``(N,)``, or ``None`` when every
        node is valid.
    atype
        Node types with shape ``(N,)``; invalid nodes carry any type.
    pair_excl
        The model-level pair exclusion, or ``None``.
    topology_params
        Build parameters by name: ``{"k_max": ...}`` for the k grid, with
        ``"bounds"`` for a fixed integer grid (see
        :func:`~.reciprocal.build_fixed_k_grid`), and
        ``{"spacing": ...}`` for the mesh.
    exchange
        Source exchange for a partition of one open frame.
    packed_mesh
        Pack all PME groups into one fixed-length tensor signature.

    Returns
    -------
    dict[str, PairGraph | DomainPairs | KGrid | MeshGrid]
        Each declared topology under its name, or an empty mapping for no
        declarations. A partition receives only the open pair interaction.

    Raises
    ------
    NotImplementedError
        If cells are given for a declaration of the pairs alone, or a pair
        exclusion for a periodic batch, whose reciprocal-space sum is global.
    ValueError
        If a name is unknown, a build parameter is missing, or a cell spans
        no lattice. A partition requires one open frame and a declaration
        of the all-pairs interaction.
    """
    names = tuple(names)
    if not names:
        return {}
    periodic = has_periodic_topology(names)
    if exchange is not None:
        if box is not None or n_node.shape[0] != 1:
            raise ValueError("Distributed long-range sums require one open frame")
        if ALL_PAIRS not in names:
            raise ValueError(
                "Distributed long-range sums require an all_pairs topology"
            )
        return {ALL_PAIRS: DomainPairs(coord, exchange, pair_excl)}
    if box is None:
        nf = n_node.shape[0]
        return {
            name: (
                build_pair_graph(coord, n_node, atype, node_mask, pair_excl)
                if name == ALL_PAIRS
                else empty_k_grid(nf, coord)
                if name == K_GRID
                else empty_mesh_grid(nf, coord, packed=packed_mesh)
            )
            for name in names
        }
    if not periodic:
        check_complete_frames(box)
        return {}
    if pair_excl is not None:
        raise NotImplementedError(
            "the reciprocal-space sum of a periodic system is global; "
            "`pair_exclude_types` cannot exclude pairs from it"
        )
    params = topology_params or {}
    return {
        name: (
            empty_pair_graph(coord)
            if name == ALL_PAIRS
            else _build_reciprocal(
                name, box, coord, n_node, params.get(name, {}), packed_mesh
            )
        )
        for name in names
    }
