# SPDX-License-Identifier: LGPL-3.0-or-later
"""Site-centered atomic virials for Cartesian and relative coordinates.

Single-hop relative graphs already assign each edge virial to its source
without redistribution, so their atomic virials and all geometric and
parameter derivatives are exact and translation invariant. Cartesian and
multihop decompositions hold the first energy moments constant during
differentiation to avoid three extra second-order pullbacks; their
atomic virial gradients can depend on the coordinate origin, so training
should use the frame virial where the redistribution cancels.
"""

from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
)

import torch

from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    frame_id_from_n_node,
    segment_sum,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.fx import (
    stop_gradient,
)


def center_gradient(
    atomic: torch.Tensor,
    leaf: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    """Differentiate the three first moments of atomic energies at fixed centers.

    The scalar atomic values and their centers share the site axis.
    Each Cartesian component seeds a separate backward
    pass on the same energy graph. The result appends the moment axis to
    the shape of the geometry leaf, including extended or ghost rows.
    """
    weights = centers.to(atomic.dtype)
    gradient = torch.stack(
        [
            torch.autograd.grad(
                atomic,
                leaf,
                grad_outputs=weights[..., b],
                create_graph=False,
                retain_graph=True,
            )[0]
            for b in range(3)
        ],
        dim=-1,
    )
    # The moment contributes its value but has no parameter pullback.
    return stop_gradient(gradient)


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
    correction = center_gradient(atomic, coord, coord.detach())
    count = n_node.clamp_min(1)[:, None, None]
    mean = segment_sum(correction, frame, n_node.shape[0]) / count
    return force, outer + (correction - mean[frame]), virial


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
    ) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Bind the energy component whose sites define the projection."""
        # For single-hop relative graphs with target centers at dst, each edge
        # gradient belongs solely to its destination energy, so
        # H_e == outer(g_e, x_dst) identically and no redistribution is needed.
        if not self.active:
            return None
        atoms = values.flatten(start_dim=1)[:, column]

        def project(gradient: torch.Tensor) -> torch.Tensor:
            return self._redistribute(graph, gradient, atoms)

        return project

    def _redistribute(
        self,
        graph: NeighborGraph,
        gradient: torch.Tensor,
        atomic: torch.Tensor,
    ) -> torch.Tensor:
        """Redistribute the edge virial with zero net change per frame.

        For edge e, H_e[:, b] differentiates sum_i E_i x_i[b] with fixed
        centers x_i. Add H_e - outer(g_e, x_dst) to the source and subtract
        it from the destination. The source term includes the periodic image.
        """
        coord = self.centers
        n = coord.shape[0]
        weighted = center_gradient(atomic, graph.edge_vec, coord.detach()).to(
            gradient.dtype
        )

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
