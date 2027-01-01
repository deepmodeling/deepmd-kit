# SPDX-License-Identifier: LGPL-3.0-or-later
"""Site-centered atomic virials for Cartesian and relative coordinates.

A fixed center supplies the upstream weight of a first-moment pullback.
The pullback remains differentiable whenever a later loss depends on the
resulting site contribution.
"""

import math
from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)

import torch

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    expand_node_values,
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    KGrid,
    MeshGrid,
)
from deepmd.execution.response.edges import (
    edge_force_virial,
)
from deepmd.execution.response.topology import (
    active_topology_leaves,
    releaf_topologies,
    topology_force_virial,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.tensors.segments import (
    segment_sum,
)


def center_gradient(
    atomic: torch.Tensor,
    leaf: torch.Tensor,
    centers: torch.Tensor,
    *,
    create_graph: bool,
) -> torch.Tensor:
    """Differentiate the three first moments of atomic energies at fixed centers.

    The scalar atomic values and their centers share the site axis.
    Each Cartesian component seeds a separate backward
    pass on the same energy graph. The result appends the moment axis to
    the shape of the geometry leaf, including extended or ghost rows.
    """
    weights = centers.to(atomic.dtype)
    return torch.stack(
        [
            torch.autograd.grad(
                atomic,
                leaf,
                grad_outputs=weights[..., b],
                create_graph=create_graph,
                retain_graph=True,
            )[0]
            for b in range(3)
        ],
        dim=-1,
    )


def coordinate_force_virial(
    energy: torch.Tensor,
    coord: torch.Tensor,
    n_node: torch.Tensor,
    *,
    atomic: torch.Tensor | None,
    compute_virial: bool,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Differentiate complete molecules on their compact Cartesian node axis.

    Supplying the atomic energies requests a site-centered decomposition.
    A fixed external origin can break translation invariance, so only the
    projection of the center gradient onto relative motion redistributes
    the virial. Its frame mean vanishes for translation-invariant energies.

    Parameters
    ----------
    energy
        Frame energies with shape (nf,).
    coord
        Cartesian leaf with shape (N, 3), containing the physical atoms
        of each molecule in frame order.
    n_node
        Atom counts with shape (nf,).
    atomic
        Atomic energies with shape (N,), or None to omit atomic virials.
    compute_virial
        Whether to differentiate the energy under uniform strain.
    create_graph
        Retain the force derivatives for training or Hessian products.

    Returns
    -------
    force
        Cartesian forces with shape (N, 3).
    atom_virial
        Atomic virials with shape (N, 3, 3), or None.
    virial
        Frame virials with shape (nf, 3, 3), or None.
    """
    (gradient,) = torch.autograd.grad(
        energy.sum(), coord, create_graph=create_graph, retain_graph=True
    )
    force = -gradient
    if not compute_virial:
        return force, None, None
    frame = frame_id_from_n_node(n_node, coord.shape[0])
    outer = force[:, :, None] * coord[:, None, :]
    virial = segment_sum(
        outer.to(env.GLOBAL_PT_ENER_FLOAT_PRECISION), frame, n_node.shape[0]
    )
    if atomic is None:
        return force, None, virial
    correction = molecular_correction(
        atomic, coord, n_node, frame, create_graph=create_graph
    )
    return force, outer + correction, virial


def molecular_correction(
    atomic: torch.Tensor,
    coord: torch.Tensor,
    n_node: torch.Tensor,
    frame: torch.Tensor,
    *,
    create_graph: bool,
) -> torch.Tensor:
    """Remove the common translational moment within each molecule."""
    correction = center_gradient(atomic, coord, coord, create_graph=create_graph)
    count = n_node.clamp_min(1)[:, None, None]
    mean = segment_sum(correction, frame, n_node.shape[0]) / count
    return correction - mean[frame]


@dataclass(frozen=True)
class CoordinateVirial:
    """Assign virials using the centers of the atomic energies.

    The energy centers have shape (N, 3). An independently wrapped site
    can use another periodic image of its owner as the target of an edge.
    In that case, ``edge_centers`` supplies the target images with shape (E, 3).
    """

    centers: torch.Tensor
    multihop: bool
    edge_centers: torch.Tensor | None = None

    @property
    def active(self) -> bool:
        """Whether atomic virials require site-centered edge redistribution."""
        return self.multihop or self.edge_centers is not None

    def component(
        self,
        graph: NeighborGraph,
        values: torch.Tensor,
        column: int,
        *,
        create_graph: bool = False,
    ) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Bind the energy component whose sites define the projection."""
        # For single-hop relative graphs with target centers at dst, each edge
        # gradient belongs solely to its destination energy, so
        # H_e == outer(g_e, x_dst) identically and no redistribution is needed.
        if not self.active:
            return None
        atoms = values.flatten(start_dim=1)[:, column]

        def project(gradient: torch.Tensor) -> torch.Tensor:
            return self._redistribute(graph, gradient, atoms, create_graph=create_graph)

        return project

    def _redistribute(
        self,
        graph: NeighborGraph,
        gradient: torch.Tensor,
        atomic: torch.Tensor,
        *,
        create_graph: bool,
    ) -> torch.Tensor:
        """Redistribute the edge virial with zero net change per frame.

        For edge e, H_e[:, b] differentiates sum_i E_i x_i[b] with fixed
        centers x_i. Add H_e - outer(g_e, x_dst) to the source and subtract
        it from the destination. The source term includes the periodic image.
        """
        coord = self.centers
        n = coord.shape[0]
        weighted = center_gradient(
            atomic, graph.edge_vec, coord, create_graph=create_graph
        ).to(gradient.dtype)

        # Every rank participates in the moment pullbacks, including a rank
        # where all edges are guards and no center can be indexed.
        if isinstance(n, int) and n == 0:
            return gradient[:0, :, None].expand(0, 3, 3)
        src, dst = torch.where(graph.edge_mask[None].bool(), graph.edge_index, 0)
        target = (
            coord.index_select(0, dst)
            if self.edge_centers is None
            else self.edge_centers
        )
        local = gradient[:, :, None] * target[:, None, :]
        # Transfers between images of one owner cancel before reduction.
        # Masked endpoints coincide, so guard rows also transfer nothing.
        delta = torch.where((src != dst)[:, None, None], weighted - local, 0.0)
        return segment_sum(delta, src, n) - segment_sum(delta, dst, n)


class SiteVirial:
    """Distribute the partial derivatives of a single frame quantity to its atoms.

    The physical graph and the differentiated graph have identical edge order.
    They may differ in ownership and in the vectors that follow a deformation
    when a magnetic moment places a second site on each atom.
    """

    def __init__(
        self,
        graph: NeighborGraph,
        centers: torch.Tensor | None,
        edge_centers: torch.Tensor | None,
        *,
        index: torch.Tensor,
        shape: tuple[int, int],
    ) -> None:
        self.graph = graph
        self.centers = (
            CoordinateVirial(centers, True, edge_centers)
            if centers is not None
            else None
        )
        self.index = index
        self.shape = shape
        self.leaves = (graph.edge_vec if graph.coord is None else graph.coord,)
        self.topologies = ()

    @property
    def needs_moments(self) -> bool:
        return self.graph.coord is not None or self.centers is not None

    def bind_topologies(
        self, interactions: dict[str, PairGraph | KGrid | MeshGrid]
    ) -> dict[str, PairGraph | KGrid | MeshGrid]:
        """Include the explicit position, strain and pair dependence of each term."""
        interactions = releaf_topologies(interactions, link_inputs=True)
        self.topologies, leaves = active_topology_leaves(
            tuple(interactions.values()), compute_virial=True
        )
        self.leaves += leaves
        return interactions

    def distribute(
        self,
        gradients: tuple[torch.Tensor, ...],
        values: torch.Tensor,
        valid: torch.Tensor,
        column: int,
        *,
        create_graph: bool,
    ) -> torch.Tensor:
        """Assemble one Cartesian component in source slot order."""
        graph = self.graph
        n = self.index.shape[0]
        nf, width = self.shape
        if self.needs_moments:
            rows = values.reshape(nf * width, math.prod(values.shape[2:]))[self.index]
        gradient = gradients[0]
        if graph.coord is not None:
            frame = frame_id_from_n_node(graph.n_node, n)
            correction = molecular_correction(
                rows[:, column],
                graph.coord,
                graph.n_node,
                frame,
                create_graph=create_graph,
            )
            result = -gradient[:, :, None] * graph.coord[:, None, :] + correction
        else:
            vector = graph.edge_vec
            if (
                graph.selection is not None
                and graph.selection.displacements is not None
            ):
                vector = graph.selection.displacements
                gradient = gradient.to(vector.dtype)
            _, result, _ = edge_force_virial(
                gradient,
                vector,
                graph.edge_index,
                graph.edge_mask,
                graph.n_node,
                node_capacity=n,
            )
            if self.centers is not None:
                project = self.centers.component(
                    graph, rows, column, create_graph=create_graph
                )
                result = result + project(gradient).to(result.dtype)
        if self.topologies:
            _, direct, _ = topology_force_virial(
                self.topologies,
                gradients[1:],
                graph.n_node,
                n,
                node_mask=valid.reshape(-1)[self.index],
                do_atomic_virial=True,
            )
            result = result + direct.to(result.dtype)
        if n != nf * width:
            result = expand_node_values(result, self.index, nf * width)
        return result.reshape(nf, width, 3, 3)
