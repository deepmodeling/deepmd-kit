# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit derivatives of pair and reciprocal-space topologies."""

import dataclasses
from collections.abc import (
    Sequence,
)

import torch

from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
    node_ownership_mask,
    node_validity_mask,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    KGrid,
    MeshGrid,
)
from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.response.edges import (
    pair_force_virial,
)
from deepmd.tensors.segments import (
    segment_sum,
)


def releaf_topologies(
    topologies: dict[str, PairGraph | KGrid | MeshGrid],
    *,
    link_inputs: bool = False,
) -> dict[str, PairGraph | KGrid | MeshGrid]:
    """Expose independent partial derivatives for every topology.

    A pair displacement and a reciprocal coordinate can originate at
    the same position. Distinct views isolate their partial derivatives.
    Link these views to the input geometry for a simultaneous total force
    or virial. A lower with explicit endpoint assembly takes detached leaves.

    The leaves are made from the inputs of a traced graph lower, so that the
    backward roots at its inputs: a leaf created inside a ``make_fx`` trace
    has a NaN gradient under inductor.
    """

    def make_leaf(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_inference():
            tensor = tensor.clone()
        value = tensor.view_as(tensor) if link_inputs else stop_gradient(tensor)
        return value.requires_grad_(True)

    return {
        name: dataclasses.replace(
            topology,
            **{leaf: make_leaf(getattr(topology, leaf)) for leaf in topology.LEAVES},
        )
        for name, topology in topologies.items()
    }


def _cell_force_virial(
    g_coord: torch.Tensor,
    g_strain: torch.Tensor | None,
    coord: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor | None,
    node_mask: torch.Tensor | None,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Force and virial of a reciprocal-space energy from its geometry leaves.

    The gradient with respect to the node positions is the negative force,
    and that with respect to the zero strain of every frame the negative
    virial. Each valid owned node takes ``F_i (x) r_i``, the force index
    first as for the edge virial. These nodes share the remaining cell
    contribution evenly so that their atomic virials sum to the frame virial.

    Parameters
    ----------
    g_coord
        (N, 3) gradient of the energy with respect to the positions.
    g_strain
        (nf, 3, 3) gradient of the energy with respect to the strain, or
        ``None`` for a coordinate-only derivative.
    coord
        (N, 3) node positions.
    n_node
        (nf,) per-frame node counts.
    n_local
        Owned prefix lengths with shape (nf,). If omitted, all valid nodes
        are owned.
    node_mask
        (N,) mask of nodes included in the reciprocal sum, or ``None``
        when all owned nodes participate.
    do_atomic_virial
        Whether to return the per-node virial.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial, or ``None``.
    virial
        (nf, 3, 3) per-frame virial, or ``None``.
    """
    force = -g_coord
    if g_strain is None:
        return force, None, None
    virial = -g_strain
    if not do_atomic_virial:
        return force, None, virial
    n_total = force.shape[0]
    frame_id = frame_id_from_n_node(n_node, n_total)
    if n_local is None:
        owned = node_validity_mask(n_node, n_total)
        count = n_node
    else:
        owned = node_ownership_mask(n_node, n_local, n_total, frame_id=frame_id)
        count = n_local
    if node_mask is not None:
        owned = owned & node_mask.bool()
        count = segment_sum(owned.to(n_node.dtype), frame_id, n_node.shape[0])
    # A zero force cannot suppress a nonfinite position in the outer product.
    coord = torch.where(owned[:, None], coord, 0.0)
    atom_virial = force[:, :, None] * coord.to(force.dtype)[:, None, :]
    remainder = virial - segment_sum(atom_virial, frame_id, n_node.shape[0])
    share = owned.to(force.dtype) / count.to(force.dtype).clamp_min(1)[frame_id]
    atom_virial = atom_virial + remainder[frame_id] * share[:, None, None]
    return force, atom_virial, virial


def _leaf_names(
    topology: PairGraph | KGrid | MeshGrid, compute_virial: bool
) -> tuple[str, ...]:
    """Select the geometry fields in their declared differentiation order."""
    if compute_virial:
        return topology.LEAVES
    return tuple(name for name in topology.LEAVES if name != "strain")


def topology_force_virial(
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    g_leaves: Sequence[torch.Tensor],
    n_node: torch.Tensor,
    node_capacity: int,
    *,
    n_local: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None,
    compute_virial: bool = True,
    do_atomic_virial: bool = False,
    force: torch.Tensor | None = None,
    atom_virial: torch.Tensor | None = None,
    virial: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Accumulate topology pullbacks in leaf order, optionally onto local forces."""
    fields = [_leaf_names(topology, compute_virial) for topology in topologies]
    expected = sum(len(names) for names in fields)
    if len(g_leaves) != expected:
        raise ValueError(
            f"Expected {expected} topology gradients, got {len(g_leaves)}."
        )
    gradients = iter(g_leaves)
    for topology, names in zip(topologies, fields, strict=True):
        grad = {name: next(gradients) for name in names}
        if isinstance(topology, PairGraph):
            leaf_force, leaf_atom_virial, leaf_virial = pair_force_virial(
                grad["vec"],
                topology.vec,
                topology.index,
                topology.mask,
                n_node,
                node_capacity=node_capacity,
                compute_virial=compute_virial,
            )
        else:
            leaf_force, leaf_atom_virial, leaf_virial = _cell_force_virial(
                grad["coord"],
                grad.get("strain"),
                topology.coord,
                n_node,
                n_local,
                node_mask,
                do_atomic_virial,
            )
        if force is None:
            force, atom_virial, virial = leaf_force, leaf_atom_virial, leaf_virial
            continue
        force = force + leaf_force.to(force.dtype)
        if compute_virial:
            assert virial is not None and leaf_virial is not None
            virial = virial + leaf_virial.to(virial.dtype)
        if do_atomic_virial:
            assert atom_virial is not None and leaf_atom_virial is not None
            atom_virial = atom_virial + leaf_atom_virial.to(atom_virial.dtype)
    assert force is not None
    return force, atom_virial if do_atomic_virial else None, virial


def active_topology_leaves(
    topologies: Sequence[PairGraph | KGrid | MeshGrid],
    *,
    compute_virial: bool,
) -> tuple[tuple[PairGraph | KGrid | MeshGrid, ...], tuple[torch.Tensor, ...]]:
    """Select topologies with explicit geometry derivatives and their leaves.

    A PME mesh without spectral modes contributes only its self correction,
    which has no explicit coordinate or cell derivative; its dependence on
    the fitted sources remains in the descriptor and edge pullbacks.
    """
    active = tuple(
        topology
        for topology in topologies
        if not isinstance(topology, MeshGrid) or topology.needs_geometry_gradients()
    )
    leaves = tuple(
        getattr(topology, name)
        for topology in active
        for name in _leaf_names(topology, compute_virial)
    )
    return active, leaves
