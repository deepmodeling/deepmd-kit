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
)

import numpy as np
import torch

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
from deepmd.execution.graph import (
    GraphInputs,
)
from deepmd.execution.neighbor import (
    canonical_graph,
)
from deepmd.execution.neighbor.canonical_graph import (
    BorderPlan,
    CanonicalGraph,
    canonical_index_bytes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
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


def full_graph_inputs(
    graph: CanonicalGraph | NeighborGraph,
    *,
    types: torch.Tensor,
    spin: torch.Tensor | None,
    fparam: torch.Tensor | None,
    aparam: torch.Tensor | None,
    charge_spin: torch.Tensor | None,
    tail: tuple,
    eager: bool,
) -> tuple:
    """Bind a complete neighborhood to its staged frame and node conditions."""
    if isinstance(graph, NeighborGraph):
        inputs = GraphInputs.from_graph(
            graph,
            types,
            n_local=graph.n_local,
            spin=spin,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
        )
        return graph_inputs(inputs, tail, eager=eager)
    return (
        types,
        graph.n_node,
        graph.n_local,
        canonical_index_bytes(graph.source),
        graph.edge_vec,
        graph.destination_row_ptr,
        graph.source_row_ptr,
        graph.source_order,
        *(value for value in (spin, charge_spin) if value is not None),
        *tail,
    )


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
        self._topologies = tuple(metadata.get("topologies", ()))
        self._periodic = has_periodic_topology(self._topologies)
        self._topology_params = (
            model.atomic_model.topology_params
            if self._periodic and model is not None
            else None
        )
        if self.canonical and (
            metadata.get("canonical_index_dtype") != "auto"
            or metadata.get("canonical_index_storage") != "byte_words"
        ):
            raise ValueError(
                "Compact canonical graph artifacts require automatic-width byte "
                "indices; re-freeze the model with the current DeePMD-kit version."
            )
        if self.canonical and (metadata["dim_fparam"] or metadata["dim_aparam"]):
            raise ValueError(
                "Compact canonical archives cannot require fparam or aparam."
            )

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
        return torch.tensor(value, dtype=torch.float64, device=self.device)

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

    def parameters(
        self,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        nframes: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Stage normalized frame and atomic parameters for the selected model."""
        dim_fparam = self.metadata["dim_fparam"]
        dim_aparam = self.metadata["dim_aparam"]
        if fparam is not None:
            fparam_t = torch.as_tensor(
                np.require(fparam, requirements=("C", "W")),
                dtype=torch.float64,
                device=device,
            )
        elif dim_fparam > 0:
            # Compiled lower interfaces require a tensor for frame parameters;
            # omitted values use the defaults stored in the model metadata.
            default_fp = self.metadata.get("default_fparam")
            if default_fp is None:
                raise ValueError(
                    f"fparam is required for this model (dim_fparam={dim_fparam}) "
                    "but was not provided, and no default_fparam is stored in the model."
                )
            fparam_t = (
                torch.tensor(default_fp, dtype=torch.float64, device=device)
                .unsqueeze(0)
                .expand(nframes, -1)
                .contiguous()
            )
        else:
            fparam_t = None

        if aparam is not None:
            aparam_t = torch.as_tensor(
                np.require(aparam, requirements=("C", "W")),
                dtype=torch.float64,
                device=device,
            )
        elif dim_aparam > 0:
            # Atomic parameters have no model-level default.
            raise ValueError(
                f"aparam is required for this model (dim_aparam={dim_aparam}) "
                "but was not provided."
            )
        else:
            aparam_t = None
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
        with_source_csr: bool = True,
    ) -> tuple[BatchGraph, GraphInputs]:
        """Bind predictions and hidden features to the same physical nodes."""
        moments = (
            torch.as_tensor(spins, dtype=torch.float64, device=self.device).reshape(
                -1, 3
            )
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
                with_source_csr=with_source_csr,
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
            torch.as_tensor(coords, dtype=torch.float64, device=self.device).reshape(
                coords.shape[0], -1, 3
            )
            if self._topologies
            else None
        )
        if not self.canonical:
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
                with_source_csr=self.wants_source_csr(do_atomic_virial),
            )
            tail = self._graph_tail(
                batch.atype,
                batch.counts,
                device_coords,
                cells,
                None,
                atom_types=atom_types,
            )
            if self.metadata.get("graph_reads_owner"):
                # The owner map indexes physical rows. A virtual pair shares
                # one owner, while every query center has its own row.
                owners = batch.node_index
                if owners is None:
                    owners = torch.arange(
                        batch.atype.numel(), dtype=torch.int64, device=self.device
                    )
                tail = (owners, *tail)
            return graph_inputs(inputs, tail, eager=self.eager), batch

        nframes = coords.shape[0]
        graph, atype_t = self.search.full_graph(
            coords,
            cells,
            atom_types,
            canonical=True,
            with_source_csr=self.wants_source_csr(do_atomic_virial),
            device_coords=device_coords,
        )
        if self.metadata["canonical_requires_reciprocal"]:
            # Dense ghost subtraction can round one member of a pair across
            # the cutoff in a skew cell. Exclusions also require validation.
            if (
                self.search.builder(nframes) not in ("vesin", "nv", "cell", "ase")
                or self.pair_excl is not None
            ):
                canonical_graph.validate_reciprocal_canonical_graph(graph)
        fp, ap, moments = self.host_parameters(nframes, fparam, aparam, spins)
        bind = self.graph_arguments(
            atype_t,
            graph.n_node,
            device_coords,
            cells,
            fp,
            ap,
            charge_spin,
            moments,
            None,
            atom_types=atom_types,
        )
        return bind(graph), None

    @staticmethod
    def _physical_frame_counts(
        atom_types: np.ndarray, nframes: int, device: torch.device
    ) -> torch.Tensor | None:
        """Return per-frame physical atom counts when host types carry padding."""
        if not (atom_types < 0).any():
            return None
        if atom_types.ndim == 1:
            counts = np.full(
                nframes, int(np.count_nonzero(atom_types >= 0)), dtype=np.int64
            )
        else:
            counts = np.count_nonzero(atom_types >= 0, axis=1).astype(
                np.int64, copy=False
            )
        return torch.as_tensor(counts, dtype=torch.int64, device=device)

    def host_parameters(
        self,
        frames: int,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        spins: np.ndarray | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Flatten the node axes of the rectangular host inputs."""
        moments = (
            None
            if spins is None
            else torch.from_numpy(np.ascontiguousarray(spins.reshape(-1, 3)))
        )
        if self.canonical:
            return None, None, moments
        fp, ap = self.parameters(fparam, aparam, frames, torch.device("cpu"))
        return fp, None if ap is None else ap.flatten(0, 1), moments

    def graph_arguments(
        self,
        atype: torch.Tensor,
        counts: torch.Tensor,
        positions: torch.Tensor | None,
        cells: np.ndarray | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        charge_spin: np.ndarray | None,
        moments: torch.Tensor | None,
        session: GraphSession | None,
        *,
        atom_types: np.ndarray | None = None,
    ) -> Callable[[NeighborGraph | CanonicalGraph], tuple]:
        """Stage frame and atom inputs once for each search or replay attempt."""
        if moments is not None:
            dtype = torch.float32 if self.canonical else torch.float64
            if session is not None:
                moments = session.upload("spin", moments, dtype=dtype)
            else:
                # Eager magnetic forces differentiate with respect to moments.
                moments = moments.to(
                    device=self.device, dtype=dtype, copy=moments.is_inference()
                ).contiguous()

        def stage(name: str, value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            if session is None:
                return value.to(self.device)
            return session.upload(name, value)

        return partial(
            full_graph_inputs,
            types=atype,
            spin=moments,
            fparam=stage("fparam", fparam),
            aparam=stage("aparam", aparam),
            charge_spin=self.charge_spin(charge_spin, session),
            tail=self._graph_tail(
                atype, counts, positions, cells, session, atom_types=atom_types
            ),
            eager=self.eager,
        )

    def _graph_tail(
        self,
        atype: torch.Tensor,
        counts: torch.Tensor,
        positions: torch.Tensor | None,
        cells: np.ndarray | None,
        session: GraphSession | None,
        *,
        atom_types: np.ndarray | None,
    ) -> tuple:
        """Preserve the named topology until a deployment needs its flat ABI."""
        frames = counts.numel()
        n_global = None
        if self.metadata.get("graph_reads_n_global"):
            if atom_types is not None:
                n_global = self._physical_frame_counts(atom_types, frames, self.device)
            if n_global is None:
                n_global = counts

        topologies = {}
        tail = []
        if self._topologies:
            assert positions is not None
            coordinates = positions.reshape(-1, 3)
            boxes = cells.reshape(frames, 9) if cells is not None else None
            if self.canonical:
                if not self._periodic:
                    check_complete_frames(boxes)
                if session is not None:
                    box = session.long_range_cell(frames, boxes)
                elif boxes is None:
                    box = torch.zeros(frames, 9, dtype=torch.float64, device="cpu")
                else:
                    check_periodic_cells(boxes)
                    box = torch.as_tensor(boxes, dtype=torch.float64, device="cpu")
                tail.extend((coordinates, self._border.communicator, box))
            else:
                topologies = self._long_range_inputs(
                    coordinates, boxes, atype, counts, session
                )
        if self.eager:
            return topologies, n_global
        if topologies:
            tail.extend(flatten_topologies(topologies))
        if self.metadata.get("graph_main_halo"):
            # The long-range topology already supplies the communicator.
            if not self.metadata.get("canonical_has_long_range"):
                tail.append(self._border.communicator)
            tail.extend((self._border.send_nodes, self._border.swaps))
        if n_global is not None:
            tail.append(n_global)
        return tuple(tail)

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
        if box_input is not None and self._topology_params is not None:
            self.metadata["topology_params"] = self._topology_params()
        params = self.metadata.get("topology_params")
        if (
            session is not None
            and self.pair_excl is None
            and PME_MESH in self._topologies
        ):
            mesh = session.mesh_inputs(
                coord, box_input, edge_dtype, params[PME_MESH]["spacing"]
            )
            if mesh is not None:
                return mesh
        # Build topology leaves on the coordinate device and exclude padded
        # slots from the physical pairs of each frame.
        box_t = (
            torch.as_tensor(
                np.asarray(box_input).reshape(nframes, 3, 3),
                dtype=edge_dtype,
                device=device,
            )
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
