# SPDX-License-Identifier: LGPL-3.0-or-later
"""Site-centered atomic virials for Cartesian and relative coordinates."""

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
    node_ownership_mask,
    segment_sum,
)
from deepmd.pt_expt.execution.compat import (
    stop_gradient,
)
from deepmd.pt_expt.runtime import (
    env,
)


def center_gradient(
    atomic: torch.Tensor,
    leaf: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    """Differentiate the three first moments of atomic energies at fixed centers.

    The scalar atomic values and their centers share all site axes, either
    (nf, nloc) or (N,). Each Cartesian component seeds a separate backward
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


def relative_virial_correction(
    correction: torch.Tensor,
    n_node: torch.Tensor,
    frame: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remove the translation mode of each complete molecule's first moment.

    A fixed origin can make the sum of coordinate gradients nonzero. Only
    the relative part of the center gradient redistributes atomic virials
    without changing the strain derivative. For rectangular inputs the
    caller excludes padding from both the sum and the returned correction.
    """
    total = (
        correction.sum(dim=1)
        if frame is None
        else segment_sum(correction, frame, n_node.shape[0])
    )
    mean = total / n_node.clamp_min(1)[:, None, None]
    return correction - (mean[:, None] if frame is None else mean[frame])


def cartesian_force(
    energy: torch.Tensor, coord: torch.Tensor, *, create_graph: bool
) -> torch.Tensor:
    """Differentiate the sum of frame energies on the Cartesian input axis."""
    (gradient,) = torch.autograd.grad(
        energy.sum(), coord, create_graph=create_graph, retain_graph=True
    )
    return -gradient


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
    force = cartesian_force(energy, coord, create_graph=create_graph)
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
    return force, outer + relative_virial_correction(correction, n_node, frame), virial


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

    def component(
        self,
        graph: NeighborGraph,
        values: torch.Tensor,
        column: int,
        *,
        intensive: bool,
        create_graph: bool,
        n_local: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor] | None:
        """Bind the energy component whose sites define the projection."""
        weighted = self.multihop or intensive or self.edge_centers is not None
        if not weighted and not create_graph:
            return None
        atoms = values.flatten(start_dim=1)[:, column] if weighted else None
        owners = graph.n_local if n_local is None else n_local

        def project(gradient: torch.Tensor) -> torch.Tensor:
            return self._redistribute(graph, gradient, atoms, owners)

        return project

    def _redistribute(
        self,
        graph: NeighborGraph,
        gradient: torch.Tensor,
        atomic: torch.Tensor | None,
        n_local: torch.Tensor | None,
    ) -> torch.Tensor:
        """Redistribute the edge virial with zero net change per frame.

        For edge e, H_e[:, b] differentiates sum_i E_i x_i[b] with fixed
        centers x_i. Add H_e - outer(g_e, x_dst) to the source and subtract
        it from the destination. The source term includes the periodic image.
        """
        coord = self.centers.detach()
        n = coord.shape[0]
        weighted = None
        if atomic is not None:
            weights = coord
            if n_local is not None:
                owned = node_ownership_mask(graph.n_node, n_local, n)
                weights = torch.where(owned[:, None], weights, 0.0)
            weighted = center_gradient(atomic, graph.edge_vec, weights).to(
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
            else self.edge_centers.detach()
        )
        local = gradient[:, :, None] * target[:, None, :]
        if weighted is None:
            # For local energies H equals the center term in value. Only H
            # is constant under differentiation with respect to parameters.
            weighted = stop_gradient(local)
        # Transfers between images of one owner cancel before reduction.
        # Masked endpoints coincide, so guard rows also transfer nothing.
        delta = torch.where((src != dst)[:, None, None], weighted - local, 0.0)
        return segment_sum(delta, src, n) - segment_sum(delta, dst, n)
