# SPDX-License-Identifier: LGPL-3.0-or-later
"""Representative graph inputs for symbolic tracing of live and frozen models."""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.dpmodel.composition.evaluation.model import (
    model_uses_bounded_neighbors,
)
from deepmd.dpmodel.composition.terms.linear import (
    learned_atomic_models,
)
from deepmd.dpmodel.neighbor.local.graph import (
    GraphLayout,
    pad_and_guard_edges,
)
from deepmd.dpmodel.neighbor.local.selection import (
    needs_ranked_view,
    ordered_edge_view,
)
from deepmd.dpmodel.neighbor.topology.all_pairs import (
    ALL_PAIRS,
    PairGraph,
)
from deepmd.dpmodel.neighbor.topology.reciprocal import (
    K_GRID,
    PME_MESH,
    GroupedMesh,
    KGrid,
    MeshGroup,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_batch_graph,
)
from deepmd.execution.geometry.csr import (
    canonicalize_neighbor_graph,
)
from deepmd.execution.geometry.frames import (
    GraphInputs,
)
from deepmd.execution.geometry.reciprocal import (
    mesh_grid_of_dims,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.neighbor.topology.requirements import (
        Topology,
    )


@dataclass(frozen=True)
class GraphSample:
    """A graph and its geometry before packing the inputs of a specific lower."""

    inputs: GraphInputs
    topologies: dict[str, Topology]
    coord: torch.Tensor
    box: torch.Tensor | None
    nloc: int
    border_sizes: tuple[int, int]


def forbidden_dims_from_model(
    model: torch.nn.Module,
    task_state: tuple[torch.Tensor, ...] = (),
) -> set[int]:
    """Collect fixed parameter, buffer and condition widths before tracing.

    The example axes must differ from each of these widths or symbolic
    tracing can associate a dynamic axis with a fixed internal dimension.
    """
    forbidden = {
        int(dim)
        for tensor in chain(model.parameters(), model.buffers(), task_state)
        for dim in tensor.shape
        if dim > 1
    }
    forbidden.update(
        dim
        for dim in (model.get_dim_fparam(), model.get_dim_aparam(), model.get_ntypes())
        if dim > 1
    )
    for learned in learned_atomic_models(getattr(model, "atomic_model", None)):
        dim = learned.descriptor.get_dim_out()
        if dim > 1:
            forbidden.add(dim)
    return forbidden


def next_safe_prime(start: int, forbidden: set[int]) -> int:
    """Select a trace dimension independent of model widths and Cartesian axes.

    Distinct primes above three avoid unit axes, Cartesian components and
    their products during symbolic shape unification.
    """
    n = max(start, 5)
    while n in forbidden or any(n % d == 0 for d in range(2, math.isqrt(n) + 1)):
        n += 1
    return n


def sample_geometry(
    model: torch.nn.Module,
    *,
    nframes: int,
    nloc: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a periodic system with sparse and connected neighborhoods.

    Returns
    -------
    coord, atype, box
        Positions with shape (nf, nloc, 3), types with shape (nf, nloc)
        and cells with shape (nf, 9).
    """
    rcut = model.get_rcut()
    ntypes = len(model.get_type_map())
    size = 3.0 * rcut
    rng = np.random.default_rng(42)
    coord = rng.random((nframes, nloc, 3)) * (0.5 * size) + 0.25 * size
    if nloc >= 4:
        # Nodes 0, 2 and 3 form a cluster. The remaining random positions
        # lie in [0.75, 2.25]^3 in cutoff units, so node 1 at the origin is
        # isolated even under the minimum-image convention.
        coord[:, [0, 2, 3]] = rcut * np.array(
            [[1.5, 1.5, 1.5], [1.6, 1.5, 1.5], [1.5, 1.65, 1.5]]
        )
        coord[:, 1] = 0.0
    # Exercise the highest type index even for type maps larger than the sample.
    atype = np.arange(nloc, dtype=np.int64) % ntypes
    atype[0] = ntypes - 1
    box = torch.eye(3, dtype=dtype, device=device) * size
    return (
        torch.tensor(coord, dtype=dtype, device=device),
        torch.tensor(atype, dtype=torch.int64, device=device).repeat(nframes, 1),
        box.reshape(1, 9).repeat(nframes, 1),
    )


def _bounded_batch(
    model: torch.nn.Module,
    coord: torch.Tensor,
    atype: torch.Tensor,
    box: torch.Tensor | None,
    spin: torch.Tensor | None,
    *,
    single_frame: bool,
) -> BatchGraph:
    """Construct ranked rows for complete frames or one partition with a halo."""
    nodes = atype.numel()
    owned = nodes - 2
    if single_frame and spin is not None and model.site_offsets is not None:
        from deepmd.execution.geometry.spin import (
            build_spin_graph,
        )

        # Displace sites before truncating the physical candidate set. The
        # owned prefix and halo each contain their own paired site blocks.
        atom = torch.arange(nodes, device=atype.device, dtype=torch.int64)
        dst, src = torch.where(atom[:owned, None] != atom[None, :])
        return build_spin_graph(
            model,
            coord.reshape(nodes, 3),
            atype.reshape(-1),
            spin,
            atype.new_tensor([nodes]),
            atype.new_tensor([owned]),
            torch.stack((src, dst)),
            torch.ones_like(src, dtype=torch.bool),
        )

    moments = None if spin is None else spin.reshape_as(coord)
    grid = None
    if model.has_grid():
        # Use the final two centers as queries. Only real elements may
        # supply neighbors, and at least one query samples the cluster.
        coord[:, -1] = (coord[:, 0] + coord[:, 2]) * 0.5
        coord, grid = coord[:, :-2], coord[:, -2:]
        atype = atype[:, :-2] % (model.get_ntypes() - 1)
    batch = build_batch_graph(
        model, "dense", coord, atype, box, None, spin=moments, grid=grid
    )
    if not single_frame:
        return batch
    graph = batch.graph
    (rows,) = torch.where(graph.edge_index[1] < owned)
    graph = ordered_edge_view(graph, rows)
    graph.n_local = graph.n_node.new_tensor([owned])
    return batch._replace(graph=graph)


def _sample_sizes(
    width: int,
    taken: set[int],
    *,
    single_frame: bool,
    molecule: torch.nn.Module | None,
) -> Iterator[tuple[int, int]]:
    """Vary atom count, or frame count when token heads constrain the width."""
    if molecule is not None:
        if single_frame:
            raise ValueError("A molecular frame cannot be partitioned.")
        minimum = molecule.min_frame_size()
        maximum = molecule.max_frame_size()
        # Two special tokens extend the atom axis. A fixed-width distance
        # head can also require padding after the last token.
        width = next_safe_prime(max(width, minimum + 1) + 2, taken) - 2
        if maximum is not None:
            taken.add(maximum + 2)
            width = min(width, maximum)
            while width > minimum + 1 and width + 2 in taken:
                width -= 1
        taken.add(width + 2)
    frames = 1 if single_frame else next_safe_prime(5, taken)
    while True:
        taken.add(frames)
        yield frames, width
        if molecule is not None:
            frames = next_safe_prime(frames + 1, taken)
        else:
            width += 1


def build_graph_sample(
    model: torch.nn.Module,
    *,
    dtype: torch.dtype,
    device: torch.device,
    edge_dtype: torch.dtype | None = None,
    nloc: int = 7,
    single_frame: bool = False,
    canonicalize: bool = True,
    want_fparam: bool = True,
    want_aparam: bool = True,
    want_charge_spin: bool = True,
    want_spin: bool = False,
    topology_names: tuple[str, ...] = (),
    task_state: tuple[torch.Tensor, ...] = (),
    num_probes: int = 0,
    mesh_regimes: tuple[str, ...] = (),
) -> GraphSample:
    """Build one graph with independent frame, node, edge and topology axes.

    Parameters
    ----------
    model
        Model whose static dimensions the trace must avoid.
    dtype, device
        Precision and device of the geometry search and conditioning inputs.
    edge_dtype
        Precision of full-neighborhood displacements and topology geometry.
        Bounded neighborhoods use the model's endpoint precision.
    nloc
        Minimum physical rows per frame, including the halo, subject to
        the maximum sequence length of a molecular head.
    single_frame
        Use the fixed single-frame layout with two halo nodes for exchange.
    canonicalize
        Supply deployment ownership counts and both CSR views for full
        neighborhoods. Ranked graphs retain center order, including exclusions.
    want_fparam, want_aparam, want_charge_spin
        Include each conditioning input if the model has the corresponding width.
    want_spin
        Include nonzero physical moments and build any displaced sites.
    topology_names
        Ordered topologies read directly by the lower.
    task_state, num_probes
        Additional fixed dimensions of a compiled training call.
    mesh_regimes
        Mesh evaluation selected by the physical batch.

    Returns
    -------
    GraphSample
        Physical graph inputs, declared topologies, the underlying node positions
        and cells, the node count per frame and the extents of a border plan.
    """
    # FX assigns equal sample dimensions the same symbol. The CSR offsets
    # depend on the node count and need a free length of their own.
    taken = forbidden_dims_from_model(model, task_state)
    charge_width = model.get_dim_chg_spin()
    taken.update((1, 2, 3, 9, charge_width, num_probes))
    bounded = model_uses_bounded_neighbors(model)
    if canonicalize and not bounded:
        taken.add(5)  # Static width of the border-swap table.
    molecule = None
    limit = None
    if bounded and model.atomic_model.requires_complete_frames():
        molecule = model.atomic_model
    if bounded and needs_ranked_view(model.atomic_model):
        limit = model.atomic_model.get_nsel()
        taken.update((*model.atomic_model.get_sel(), limit))
        # Four owned rows include a connected triplet and an isolated atom.
        nloc = max(nloc, 6 if single_frame else 4)
    for nframes, width in _sample_sizes(
        nloc, taken, single_frame=single_frame, molecule=molecule
    ):
        nodes = nframes * width
        if molecule is None and (
            nodes in taken or (not bounded and canonicalize and nodes + 1 in taken)
        ):
            continue
        coord, atype, box = sample_geometry(
            model, nframes=nframes, nloc=width, dtype=dtype, device=device
        )
        spin = None
        if want_spin:
            # The search radius of displaced sites grows with the largest
            # moment. Keep that bound independent of the number of frames.
            spin = torch.linspace(
                0.1, 1.0, nodes * 3, dtype=dtype, device=device
            ).reshape(nodes, 3)
        if not bounded:
            break
        if molecule is not None:
            box = None
            if width > molecule.min_frame_size():
                atype[-1, -1] = -1
            # A molecule's nominal cutoff represents an unbounded radius.
            # Use molecular distances while retaining one sparse frame for
            # any local descriptor that shares the parent selection.
            first = 1 if molecule.uses_ranked_neighbors() else 0
            coord[first:] /= model.get_rcut()
        if want_spin and not single_frame and limit == 1:
            # Even an isolated spin can select its own partner. A padded
            # physical row keeps the site and edge axes independent.
            atype[-1, -1] = -1
        batch = _bounded_batch(
            model, coord, atype, box, spin, single_frame=single_frame
        )
        graph, atype = batch.graph, batch.atype
        if graph.coord is not None:
            coord = graph.coord
            nodes = coord.shape[0]
        edges = graph.edge_vec.shape[0]
        # A ranked graph has no guard edges. Choose the geometry from its
        # actual edge count, including the slots masked by exclusions.
        sites = atype.numel()
        if sites in taken or (edges and edges in taken | {nodes, sites}):
            continue
        taken.add(sites)
        break

    taken.update((nodes, nodes + 1))
    if not bounded:
        # Pad the full cutoff search before constructing its CSR permutations.
        graph = build_neighbor_graph(
            coord, atype, box, model.get_rcut(), layout=GraphLayout(min_edges=0)
        )
        real = graph.edge_vec.shape[0]
        # Training needs two guard rows. Deployment also exercises a masked
        # tail of at least one quarter of the physical edge count.
        minimum = real + 2
        if canonicalize:
            minimum = max(minimum, math.ceil(1.25 * real))
        edges = next_safe_prime(minimum, taken)
        graph.edge_index, graph.edge_vec, graph.edge_mask = pad_and_guard_edges(
            graph.edge_index, graph.edge_vec, edges
        )
        if canonicalize:
            graph = canonicalize_neighbor_graph(graph, nodes)
        graph.edge_vec = graph.edge_vec.to(edge_dtype or dtype)
        if single_frame:
            graph.n_local = graph.n_node - 2
    taken.add(edges)

    def condition(enabled: bool, rows: int, width: int) -> torch.Tensor | None:
        if enabled and width > 0:
            return torch.zeros(rows, width, dtype=dtype, device=device)
        return None

    conditions = {
        "fparam": condition(want_fparam, nframes, model.get_dim_fparam()),
        "aparam": condition(want_aparam, nodes, model.get_dim_aparam()),
        "charge_spin": condition(want_charge_spin, nframes, charge_width),
        "spin": spin,
    }
    if bounded and not (canonicalize or single_frame):
        inputs = GraphInputs.from_batch(model, batch, coord, **conditions)
    else:
        # Complete frames own every node, including during compiler trials.
        # Keep the two count inputs independent for partitioned calls.
        n_local = graph.n_local if single_frame else graph.n_node.clone()
        inputs = GraphInputs.from_graph(
            graph, atype.reshape(-1), n_local=n_local, **conditions
        )
    send = next_safe_prime(edges + 3, taken)
    swaps = next_safe_prime(5, taken | {send, width})
    taken.update((send, swaps))
    topologies = build_synthetic_topologies(
        topology_names,
        nodes,
        next_safe_prime(edges + 2, taken),
        dtype=graph.edge_vec.dtype,
        device=device,
        nframes=nframes,
        forbidden=taken,
        mesh_regimes=mesh_regimes,
    )
    return GraphSample(
        inputs, topologies, coord.reshape(nodes, 3), box, width, (send, swaps)
    )


def _topology_axes(taken: set[int], step: int) -> tuple[int, int, int]:
    """Choose three independent lengths above the index and vector widths."""
    sizes = []
    size = 4
    while len(sizes) < 3:
        if size not in taken:
            sizes.append(size)
        size += step
    return sizes[0], sizes[1], sizes[2]


def build_synthetic_topologies(
    names: tuple[str, ...],
    n_node_total: int,
    n_entry: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    nframes: int,
    forbidden: set[int] | frozenset[int] = frozenset(),
    mesh_regimes: tuple[str, ...] = (),
) -> dict[str, Topology]:
    """Build shape samples in the same order as the model's topology inputs.

    The mesh takes three independent even dimensions unless the PME regime
    fixes one or all of them at two. The k-grid slot, block and point axes
    are independent of each other, the mesh and the graph.

    Parameters
    ----------
    names
        Topologies declared by the lower in positional input order.
    n_node_total, n_entry
        Flat node count and independent pair count.
    dtype, device
        Precision and device of the geometry inputs.
    nframes
        Frame count of the graph.
    forbidden
        Widths already in use by the model and other trace inputs.
    mesh_regimes
        PME evaluation mode. The default uses three dynamic spectral axes.
    """
    taken = set(forbidden) | {nframes, n_node_total, n_node_total + 1, n_entry}
    topologies: dict[str, Topology] = {}
    for name in names:
        if name == ALL_PAIRS:
            index = torch.arange(2 * n_entry, dtype=torch.int64, device=device)
            topologies[name] = PairGraph(
                index=index.reshape(2, n_entry) % n_node_total,
                vec=torch.ones(n_entry, 3, dtype=dtype, device=device),
                mask=torch.ones(n_entry, dtype=torch.bool, device=device),
            )
        elif name == K_GRID:
            n_slot, n_block, n_point = _topology_axes(taken, 1)
            taken.update((n_slot, n_block, n_point))
            slot = torch.arange(nframes * n_slot, dtype=torch.int64, device=device)
            blocks = (nframes, n_block, n_point)
            topologies[name] = KGrid(
                # The kernel transform contains 1/k^2 and requires nonzero modes.
                vec=torch.ones(*blocks, 3, dtype=dtype, device=device),
                mask=torch.ones(*blocks, dtype=torch.bool, device=device),
                slot=(slot % n_node_total).reshape(nframes, n_slot),
                volume=torch.ones(nframes, dtype=dtype, device=device),
                coord=torch.ones(n_node_total, 3, dtype=dtype, device=device),
                strain=torch.zeros(nframes, 3, 3, dtype=dtype, device=device),
            )
        elif name == PME_MESH:
            box = torch.eye(3, dtype=dtype, device=device).repeat(nframes, 1, 1)
            coord = torch.ones(n_node_total, 3, dtype=dtype, device=device)
            mask = torch.ones(nframes, dtype=torch.bool, device=device)
            groups = []
            for regime in mesh_regimes or ("spectral",):
                dims = _topology_axes(taken, 2)
                if regime == "contact":
                    dims = (2, 2, 2)
                elif regime == "full_fft":
                    dims = (dims[0], dims[1], 2)
                taken.update(dims)
                grid = mesh_grid_of_dims(box, coord, dims, mask)
                if len(mesh_regimes) <= 1:
                    topologies[name] = grid
                    break
                frames, nodes, _ = _topology_axes(taken, 1)
                taken.update((frames, nodes))
                rows = torch.arange(nodes, dtype=torch.int64, device=device)
                groups.append(
                    MeshGroup(
                        torch.arange(frames, dtype=torch.int64, device=device)
                        % nframes,
                        rows % n_node_total,
                        rows % frames,
                        grid.mode_1,
                        grid.mode_2,
                        grid.mode_3,
                    )
                )
            if groups:
                topologies[name] = GroupedMesh(
                    box, grid.volume, coord, grid.strain, mask, tuple(groups)
                )
        else:
            raise ValueError(f"Unknown trace topology {name!r}")
    return topologies


def synthetic_border_plan(
    n_node_total: int,
    border_sizes: tuple[int, int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Represent a single domain with distinct symbolic send and swap axes.

    Each zero-row swap receives past the last node. The communicator and
    swap table stay on the CPU while the send list follows the graph device.
    """
    send_count, swap_count = border_sizes
    swaps = torch.zeros(swap_count, 5, dtype=torch.int32, device="cpu")
    swaps[:, 4] = n_node_total
    return {
        "communicator": torch.zeros(1, dtype=torch.int64, device="cpu"),
        "halo_send": torch.zeros(send_count, dtype=torch.int32, device=device),
        "halo_swaps": swaps,
    }
