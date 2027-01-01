# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame conditions, topologies and tensor bindings for graph programs."""

from __future__ import (
    annotations,
)

from functools import (
    cached_property,
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.dpmodel.neighbor.graph import (
    PME_MESH,
    NeighborGraph,
    build_topologies,
    check_complete_frames,
    check_periodic_cells,
    flatten_topologies,
    has_periodic_topology,
)
from deepmd.dpmodel.serialization import (
    CANONICAL_LOWER_KIND,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
)
from deepmd.execution.programs.graph import (
    GraphInputs,
)
from deepmd.execution.programs.layout import (
    CanonicalInputs,
    graph_tail,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.communication import (
    BorderPlan,
    Domain,
)
from deepmd.execution.runtime.tensor import (
    host_tensor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )
    from deepmd.infer.graph.neighbors import (
        NeighborSearch,
    )
    from deepmd.infer.graph.replay import (
        GraphSession,
    )


def graph_inputs(
    inputs: GraphInputs,
    tail: tuple,
    *,
    eager: bool,
) -> tuple:
    """Keep the named graph live until the boundary of an exported program."""
    if eager:
        return (inputs, *tail)
    return (*inputs.tensor_args(magnetic=inputs.spin is not None), *tail)


class InputBuilder:
    """Bind one model's graph layout to frame inputs and a neighbor search."""

    def __init__(
        self, search: NeighborSearch, *, model: torch.nn.Module | None = None
    ) -> None:
        self.search = search
        self.metadata = metadata = search.metadata
        self.device = search.device
        self.pair_excl = search.pair_excl
        self.eager = model is not None
        self.canonical = metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        self._moment_dtype = torch.float32 if self.canonical else torch.float64
        self._topologies = tuple(metadata.get("topologies", ()))
        self.reads_positions = (
            metadata["canonical_has_long_range"]
            if self.canonical
            else bool(self._topologies)
        )
        self._periodic = has_periodic_topology(self._topologies)
        self._validated_cells: bytes | None = None
        self._model = model
        self._default_values: list[float] | None = None
        self._default_row: torch.Tensor | None = None

    @property
    def requires_native_exchange(self) -> bool:
        """Whether a partitioned frame requires a native halo program."""
        # Only a live ordinary graph accepts a caller's row-exchange callback.
        if self.eager and not self.canonical:
            return False
        return self.metadata["has_message_passing"]

    def _topology_params(self, boxes: np.ndarray | None) -> dict[str, dict[str, Any]]:
        """Resolve the grid from the current model or the frozen program."""
        if boxes is not None and self._periodic and self._model is not None:
            return self._model.atomic_model.topology_params()
        return self.metadata.get("topology_params", {})

    @cached_property
    def _border(self) -> BorderPlan:
        return BorderPlan.single_domain(self.device)

    def charge_spin(
        self, value: np.ndarray | None, session: GraphSession | None = None
    ) -> torch.Tensor | None:
        """Upload validated frame conditions, retaining a stable address for replay."""
        if value is None:
            return None
        if session is not None:
            return session.condition(value)
        return host_tensor(value, dtype=torch.float64, device=self.device)

    def wants_source_csr(self, do_atomic_virial: bool) -> bool:
        """The frozen program declares whether it reads the source ordering."""
        if self.canonical:
            return do_atomic_virial or bool(
                self.metadata["canonical_requires_source_csr"]
            )
        return bool(
            self.metadata.get(
                "graph_source_csr", not self.metadata["bounded_neighbors"]
            )
        )

    def default_fparam(self) -> torch.Tensor | None:
        """Materialize one immutable row per declaration on the program device."""
        default = self.metadata["default_fparam"]
        if default is not self._default_values:
            self._default_row = (
                None
                if default is None
                else torch.tensor([default], dtype=torch.float64, device=self.device)
            )
            self._default_values = default
        return self._default_row

    def parameters(
        self,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        nframes: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Stage normalized frame and atomic parameters for the selected model."""
        fparam_t = None
        if fparam is not None:
            fparam_t = host_tensor(fparam, dtype=torch.float64, device=device)
        elif self.metadata["dim_fparam"]:
            fparam_t = self.default_fparam()
            if fparam_t is not None and nframes != 1:
                fparam_t = fparam_t.expand(nframes, -1).contiguous()

        aparam_t = None
        if aparam is not None:
            aparam_t = host_tensor(aparam, dtype=torch.float64, device=device)
        return fparam_t, aparam_t

    def prepare_batch(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        *,
        spins: np.ndarray | None = None,
        grid: np.ndarray | None = None,
        positions: torch.Tensor | None = None,
        descriptor_only: bool = False,
    ) -> tuple[BatchGraph, GraphInputs]:
        """Bind predictions and hidden features to the same physical nodes."""
        moments = (
            host_tensor(spins, dtype=torch.float64, device=self.device).reshape(-1, 3)
            if spins is not None
            else None
        )
        if self.metadata["bounded_neighbors"]:
            batch = self.search.bounded_batch(
                coords,
                cells,
                atom_types,
                spins,
                positions=positions,
                moments=moments,
                grid=grid,
            )
        else:
            graph, types = self.search.full_graph(
                coords,
                cells,
                atom_types,
                canonical=False,
                device_coords=positions,
            )
            batch = BatchGraph(graph, types, None)

        graph = batch.graph
        nframes = graph.n_node.numel()
        fp = ap = None
        if graph.selection is not None or not descriptor_only:
            fp, ap = self.parameters(fparam, aparam, nframes, self.device)
            if ap is not None:
                ap = batch.nodes(ap.flatten(0, 1))
        cs = self.charge_spin(charge_spin)
        if self.metadata["bounded_neighbors"]:
            fp, ap, cs, moments = (
                value.to(self.search.ranked_coord_dtype) if value is not None else None
                for value in (fp, ap, cs, moments)
            )
        # A selected live batch has no halo. A deployment binds ownership
        # explicitly even for a single domain.
        local = None if self.eager and graph.selection is not None else graph.n_node
        return batch, GraphInputs.from_graph(
            graph,
            batch.atype,
            n_local=local,
            fparam=fp,
            aparam=ap,
            charge_spin=cs,
            spin=moments,
        )

    def prepare(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        *,
        spins: np.ndarray | None = None,
        grid: np.ndarray | None = None,
        do_atomic_virial: bool = True,
    ) -> tuple[tuple, BatchGraph | None]:
        """Bind the graph and keep its batch map for rectangular restoration."""
        device_coords = (
            host_tensor(coords, dtype=torch.float64, device=self.device).reshape(
                coords.shape[0], -1, 3
            )
            if self.reads_positions
            else None
        )
        if self.metadata["bounded_neighbors"]:
            batch, inputs = self.prepare_batch(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                spins=spins,
                grid=grid,
                positions=device_coords,
            )
            owners = None
            if not self.eager and self.metadata.get("graph_reads_owner"):
                # The owner map indexes physical rows. A virtual pair shares
                # one owner, while every query center has its own row.
                owners = batch.node_index
                if owners is None:
                    owners = torch.arange(
                        batch.atype.numel(), dtype=torch.int64, device=self.device
                    )
            tail = self._graph_tail(
                batch.atype,
                batch.counts,
                device_coords,
                cells,
                None,
                atom_types=atom_types,
                owner_index=owners,
            )
            return graph_inputs(inputs, tail, eager=self.eager), batch

        nframes = coords.shape[0]
        graph, atype_t = self.search.full_graph(
            coords,
            cells,
            atom_types,
            canonical=self.canonical,
            with_source_csr=self.wants_source_csr(do_atomic_virial),
            device_coords=device_coords,
        )
        bind = self.graph_arguments(
            atype_t,
            graph.n_node,
            *self.host_parameters(nframes, fparam, aparam, spins),
            charge_spin=charge_spin,
            positions=device_coords,
            cells=cells,
            atom_types=atom_types,
        )
        return bind(graph), None

    def _global_count(
        self,
        counts: torch.Tensor,
        atom_types: np.ndarray | None,
        domain: Domain | None,
        session: GraphSession | None,
    ) -> torch.Tensor | None:
        """Reuse full frame counts unless the host supplied padded atom types."""
        if not self.metadata.get("graph_reads_n_global"):
            return None
        if domain is not None:
            if session is not None:
                return session.frame_counts("n_global", counts.numel()).fill_(
                    domain.n_global
                )
            return counts.new_full(counts.shape, domain.n_global)
        if atom_types is None or not (atom_types < 0).any():
            return counts
        if atom_types.ndim == 1:
            physical = np.full(
                counts.numel(), int(np.count_nonzero(atom_types >= 0)), dtype=np.int64
            )
        else:
            physical = np.count_nonzero(atom_types >= 0, axis=1)
        return torch.as_tensor(physical, dtype=torch.int64, device=self.device)

    def host_parameters(
        self,
        frames: int,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        spins: np.ndarray | None,
        *,
        session: GraphSession | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Transfer host fields directly or leave their upload to replay storage."""
        device = self.device if session is None else torch.device("cpu")
        moments = (
            host_tensor(
                spins,
                device=device,
                dtype=self._moment_dtype if session is None else None,
            ).reshape(-1, 3)
            if spins is not None
            else None
        )
        if self.canonical:
            return None, None, moments
        fp, ap = self.parameters(fparam, aparam, frames, device)
        return fp, None if ap is None else ap.flatten(0, 1), moments

    def graph_arguments(
        self,
        atype: torch.Tensor,
        counts: torch.Tensor,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        moments: torch.Tensor | None = None,
        *,
        charge_spin: np.ndarray | None = None,
        positions: torch.Tensor | None = None,
        cells: np.ndarray | None = None,
        atom_types: np.ndarray | None = None,
        session: GraphSession | None = None,
        domain: Domain | None = None,
    ) -> Callable[[NeighborGraph | CanonicalGraph], tuple]:
        """Bind frame or domain inputs to a graph carrying neighbor-image displacements.

        The graph supplies all short-range geometry. Long-range topologies
        additionally read the physical coordinates and any periodic cells.
        Direct calls supply tensor fields on the model device. A replay
        session stages mutable host or device fields at stable addresses.
        """
        if self.reads_positions and positions is None:
            raise ValueError("Long-range graph evaluation requires atom positions.")
        if moments is not None:
            if session is not None:
                moments = session.upload("spin", moments, dtype=self._moment_dtype)
            else:
                # Eager magnetic forces differentiate with respect to moments.
                moments = moments.to(
                    dtype=self._moment_dtype, copy=self.eager and moments.is_inference()
                ).contiguous()

        condition = self.charge_spin(charge_spin, session)
        if self.canonical:
            coord = box = None
            if self.reads_positions:
                assert positions is not None
                coord = positions.reshape(-1, 3)
                box = self._canonical_cell(counts.numel(), cells, session)
            halo = self.metadata.get("graph_main_halo")
            return partial(
                CanonicalInputs.from_graph,
                atype=atype,
                spin=moments,
                charge_spin=condition,
                coord=coord,
                box=box,
                communicator=self._border.communicator
                if coord is not None or halo
                else None,
                halo_send=self._border.send_nodes if halo else None,
                halo_swaps=self._border.swaps if halo else None,
                n_global=self._global_count(counts, atom_types, domain, session),
            )

        if session is not None:
            if fparam is not None:
                fparam = session.frame_parameters(
                    fparam, default=fparam is self._default_row
                )
            if aparam is not None:
                aparam = session.upload("aparam", aparam)
        tail = self._graph_tail(
            atype,
            counts,
            positions,
            cells,
            session,
            atom_types=atom_types,
            domain=domain,
        )

        def bind(graph: NeighborGraph | CanonicalGraph) -> tuple:
            assert isinstance(graph, NeighborGraph)
            inputs = GraphInputs(
                graph,
                atype,
                spin=moments,
                fparam=fparam,
                aparam=aparam,
                charge_spin=condition,
            )
            return graph_inputs(inputs, tail, eager=self.eager)

        return bind

    def _canonical_cell(
        self, frames: int, cells: np.ndarray | None, session: GraphSession | None
    ) -> torch.Tensor | None:
        """Supply host cells to a compact readout, with zeros for isolated frames."""
        boxes = cells.reshape(frames, 9) if cells is not None else None
        if not self._periodic:
            check_complete_frames(boxes)
            if self.eager:
                return None
        if session is not None:
            spacing = (
                self._topology_params(boxes)[PME_MESH]["spacing"]
                if PME_MESH in self._topologies
                else None
            )
            return session.long_range_cell(frames, boxes, spacing)
        if boxes is None:
            return torch.zeros(frames, 9, dtype=torch.float64, device="cpu")
        # Each row has nine FP64 entries in the validation precision. The
        # snapshot includes every frame and survives edits to the host array.
        snapshot = np.asarray(boxes, dtype=np.float64).tobytes()
        if snapshot != self._validated_cells:
            check_periodic_cells(boxes)
            self._validated_cells = snapshot
        return host_tensor(boxes, dtype=torch.float64, device="cpu")

    def _graph_tail(
        self,
        atype: torch.Tensor,
        counts: torch.Tensor,
        positions: torch.Tensor | None,
        cells: np.ndarray | None,
        session: GraphSession | None,
        *,
        atom_types: np.ndarray | None,
        owner_index: torch.Tensor | None = None,
        domain: Domain | None = None,
    ) -> tuple:
        """Preserve named topologies until the ordinary program needs flat inputs."""
        n_global = self._global_count(counts, atom_types, domain, session)
        topologies = {}
        if self._topologies:
            assert positions is not None
            boxes = cells.reshape(counts.numel(), 9) if cells is not None else None
            topologies = self._long_range_inputs(
                positions.reshape(-1, 3), boxes, atype, counts, session
            )
        if self.eager:
            return topologies, n_global, domain
        halo = self._border if self.metadata.get("graph_main_halo") else None
        return graph_tail(
            owner_index=owner_index,
            communicator=halo.communicator if halo else None,
            topologies=flatten_topologies(topologies) if topologies else (),
            halo=(halo.send_nodes, halo.swaps) if halo else (),
            n_global=n_global,
        )

    def _long_range_inputs(
        self,
        coord: torch.Tensor,
        box_input: np.ndarray | None,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        session: GraphSession | None,
    ) -> dict[str, Topology]:
        """Build the long-range topology using only physical sites."""
        nframes = n_node.shape[0]
        edge_dtype = self.search.edge_dtype
        device = self.device
        params = self._topology_params(box_input)
        pme = PME_MESH in self._topologies
        if session is not None and self.pair_excl is None and pme:
            mesh = session.mesh_inputs(
                coord, box_input, edge_dtype, params[PME_MESH]["spacing"]
            )
            if mesh is not None:
                return mesh
        # PME sizes its mesh on the host from the original lattice. The
        # compressed edge precision applies only to the resulting geometry.
        box_t = (
            host_tensor(
                box_input,
                dtype=torch.float64 if pme else edge_dtype,
                device="cpu" if pme else device,
            ).reshape(nframes, 3, 3)
            if box_input is not None
            else None
        )
        return build_topologies(
            self._topologies,
            torch.as_tensor(coord, dtype=edge_dtype, device=device),
            n_node,
            box_t,
            node_mask=atype >= 0,
            atype=atype,
            pair_excl=self.pair_excl,
            topology_params=params,
        )
