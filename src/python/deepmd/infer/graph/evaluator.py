# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate one bound graph program on independent batches or reusable frames."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.execution.geometry.batch import (
    BatchGraph,
)
from deepmd.execution.neighbor.graph_builder import (
    compact_rectangular_graph,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    torch,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.execution.runtime.tensor import (
    host_tensor,
)
from deepmd.infer.frames import (
    frame_types,
)
from deepmd.infer.graph.inputs import (
    InputBuilder,
)
from deepmd.infer.graph.neighbors import (
    NeighborSearch,
)
from deepmd.infer.graph.program import (
    GraphProgram,
    GraphRequest,
    LiveGraph,
    submit_program,
)
from deepmd.infer.graph.replay import (
    GraphSession,
    GraphSource,
)

if TYPE_CHECKING:
    import ase.neighborlist

    from deepmd.batch_size import (
        AutoBatchSize,
    )
    from deepmd.dpmodel.output_def import (
        ModelOutputDef,
        OutputVariableDef,
    )
    from deepmd.execution.runtime.communication import (
        Domain,
    )


class GraphEvaluator:
    """Own the neighbor search, requests and replay storage of one program."""

    def __init__(
        self,
        runner: GraphProgram,
        metadata: dict[str, Any],
        device: torch.device,
        *,
        output_def: ModelOutputDef,
        outputs: dict[str, OutputVariableDef],
        ntypes: int,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None,
        nlist_backend: str,
        neighbor_graph_method: str,
        neighbor_skin: float,
    ) -> None:
        self.runner = runner
        self.precision = MatmulPrecisionPolicy(False, device=device)
        if isinstance(runner, LiveGraph) and runner.route is not None:
            runner.bind_weights(runner.route, self.precision)
        self.device = device
        self.output_def = output_def
        self._output_kind: str = metadata["output_kind"]
        self.outputs = outputs
        self._requests: dict[tuple[str, ...], GraphRequest] = {}
        self._session: GraphSession | None = None
        search = NeighborSearch(
            metadata,
            device,
            ntypes=ntypes,
            # Frozen programs apply their own slot policy to masked ranks.
            # Compacting excluded neighbors here would lose their positions.
            sort_neighbors=(
                isinstance(runner, LiveGraph)
                and metadata["bounded_neighbors"]
                and runner.model.need_sorted_nlist_for_lower()
            ),
            neighbor_list=neighbor_list,
            nlist_backend=nlist_backend,
            neighbor_graph_method=neighbor_graph_method,
            neighbor_skin=neighbor_skin,
        )
        self.inputs = InputBuilder(
            search, model=runner.model if isinstance(runner, LiveGraph) else None
        )
        self.edge_dtype = search.edge_dtype
        # The submission operator and native session are registered together
        # by the NVIDIA implementation, independently of PyTorch's device key.
        self._native_session = is_nvidia(device) and hasattr(
            torch.ops.deepmd, "_graph_submit"
        )
        self._bind_tally = (
            self._native_session
            and self.inputs.canonical
            and metadata.get("canonical_evaluator") != "graph"
        )

    def close(self) -> None:
        """Release all captured inputs, candidate shells and request bindings."""
        self._release_graph()
        self.inputs.search.clear()
        self._requests.clear()

    def invalidate(self) -> None:
        """Retire captured constants before a condition changes the model."""
        if self._session is not None:
            self._session.invalidate()

    def _release_graph(self) -> None:
        """Retire replay storage before changing the producer or batch layout."""
        if self._session is not None:
            self._session.release()
            self._session = None
        verlet = self.inputs.search.verlet
        if verlet is not None:
            verlet.release_pairs()

    def _refresh_weights(self) -> None:
        """Refresh live canonical weights when an exposed model mutates."""
        if isinstance(self.runner, LiveGraph):
            self.runner.refresh_weights(self.precision, self.invalidate)

    def acquire_replay_session(self, *, device_outputs: bool) -> GraphSession | None:
        """Bind a graph source to the evaluator's persistent CUDA storage."""
        if not self._native_session:
            return None
        if self._session is not None and self._session.device_outputs != device_outputs:
            self._release_graph()
        if self._session is None:
            self._session = GraphSession(
                self.runner,
                self.inputs.metadata,
                self.device,
                precision=self.precision,
                device_outputs=device_outputs,
                bind_tally=self._bind_tally,
            )
        return self._session

    def request(self, keys: tuple[str, ...]) -> GraphRequest:
        """Reuse the resolved physical output request while keys stay constant."""
        if keys not in self._requests:
            self._requests[keys] = GraphRequest.select(
                keys, self.output_def, self._output_kind
            )
        return self._requests[keys]

    def evaluate(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        keys: tuple[str, ...],
        *,
        charge_spin: np.ndarray | None,
        spins: np.ndarray | None,
        grid: np.ndarray | None,
        batch_size: AutoBatchSize | None = None,
    ) -> dict[str, torch.Tensor] | dict[str, np.ndarray]:
        """Evaluate the requested frame, atom and query outputs."""
        nframes, natoms = coords.shape[0], atom_types.shape[-1]
        request = self.request(keys)
        self._refresh_weights()
        if request.hessian and isinstance(self.runner, LiveGraph):
            self._release_graph()
            with torch.inference_mode(False), torch.no_grad():
                return self._hessian(
                    coords,
                    cells,
                    atom_types,
                    fparam,
                    aparam,
                    charge_spin,
                    spins,
                    request,
                )

        pairs = None
        verlet = self.inputs.search.verlet
        atomic = request.atomic_virial
        if (
            verlet is not None
            and nframes == 1
            and natoms
            and not (atom_types < 0).any()
        ):
            pairs = verlet.update(
                coords,
                cells,
                self.inputs.wants_source_csr(atomic),
                atom_types.reshape(-1),
                reads_positions=self.inputs.reads_positions,
            )
        if pairs is None:
            self._release_graph()
            # A traced compact graph has guard edges even without neighbors.
            # Give those edges a masked endpoint when the atom axis is empty.
            pad_empty = natoms == 0 and self.inputs.canonical
            if pad_empty:
                coords = np.zeros((nframes, 1, 3), dtype=coords.dtype)
                atom_types = np.full((nframes, 1), -1, dtype=atom_types.dtype)
                if spins is not None:
                    spins = np.zeros(coords.shape, dtype=spins.dtype)
            inputs, batch = self.inputs.prepare(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                spins=spins,
                grid=grid,
                do_atomic_virial=atomic,
            )
            if batch_size is not None and not batch_size.needs_workspace_estimate(
                nframes, natoms
            ):
                batch_size = None
            result = submit_program(
                self.runner,
                inputs,
                request,
                self.precision,
                bind_tally=self._bind_tally and natoms > 0,
                batch_size=batch_size,
            )
            if pad_empty:
                return {
                    key: value[:0] if self.outputs[key].atomic else value
                    for key, value in result.items()
                }
            if batch is not None and batch.node_index is not None:
                result = batch.restore(result, self.outputs, natoms, grid=grid)
        else:
            session = self.acquire_replay_session(device_outputs=False)
            types = atom_types.reshape(-1)
            atype = (
                session.stage_types(types)
                if session is not None
                else host_tensor(types, dtype=torch.int64, device=self.device)
            )
            result = self.evaluate_graph(
                pairs,
                atype,
                request,
                *self.inputs.host_parameters(
                    nframes, fparam, aparam, spins, session=session
                ),
                session=session,
                charge_spin=charge_spin,
                positions=pairs.frame_positions,
                cells=cells,
            )
        return result

    def evaluate_graph(
        self,
        source: GraphSource,
        types: torch.Tensor,
        request: GraphRequest,
        fparam: torch.Tensor | None = None,
        aparam: torch.Tensor | None = None,
        moments: torch.Tensor | None = None,
        *,
        session: GraphSession | None = None,
        charge_spin: np.ndarray | None = None,
        positions: torch.Tensor | None = None,
        cells: np.ndarray | None = None,
        domain: Domain | None = None,
    ) -> dict[str, np.ndarray] | dict[str, torch.Tensor]:
        """Evaluate a device graph with the requested physical outputs."""
        if session is not None and session is not self._session:
            raise ValueError(
                "The replay session does not belong to this active graph evaluator."
            )
        if session is None and self._session is not None:
            self._release_graph()
        self._refresh_weights()
        bind = self.inputs.graph_arguments(
            types,
            source.n_node,
            fparam,
            aparam,
            moments,
            charge_spin=charge_spin,
            positions=positions,
            cells=cells,
            session=session,
            domain=domain,
        )
        csr = self.inputs.wants_source_csr(request.atomic_virial)
        if session is not None:
            return session.run(source, bind, self.edge_dtype, csr, request)
        graph = source.compact(
            csr,
            canonical=self.inputs.canonical,
            dtype=self.edge_dtype,
            capacity=source.capacity,
        )
        return submit_program(
            self.runner,
            bind(graph),
            request,
            self.precision,
            bind_tally=self._bind_tally and types.numel() > 0,
        )

    def _hessian(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        spins: np.ndarray | None,
        request: GraphRequest,
    ) -> dict[str, torch.Tensor]:
        """Use the inference neighborhood and the live model's coordinate pullback."""
        assert isinstance(self.runner, LiveGraph)

        positions = host_tensor(coords, dtype=torch.float64, device=self.device)
        nf, nloc = coords.shape[:2]
        moments = (
            host_tensor(spins, dtype=torch.float64, device=self.device)
            if spins is not None
            else None
        )
        if self.inputs.metadata["bounded_neighbors"]:
            batch = self.inputs.search.bounded_batch(
                coords, cells, atom_types, spins, positions=positions, moments=moments
            )
            if batch.node_index is None:
                # Ranked rows retain the original frame slots. The Hessian
                # uses the same Cartesian directions, including padded atoms.
                index = torch.arange(nf * nloc, device=self.device, dtype=torch.int64)
                batch = batch._replace(node_index=index)
                types = batch.atype
            else:
                types = host_tensor(
                    frame_types(atom_types, nf),
                    dtype=torch.int64,
                    device=self.device,
                )
        else:
            graph, types = self.inputs.search.full_graph(
                coords, cells, atom_types, canonical=False, device_coords=positions
            )
            batch = BatchGraph(
                *compact_rectangular_graph(replace(graph, n_local=None), types)
            )
        fp, ap = self.inputs.parameters(fparam, aparam, nf, self.device)
        return forward_graph(
            self.runner.model,
            positions,
            types.reshape(nf, nloc),
            host_tensor(cells, dtype=torch.float64, device=self.device)
            if cells is not None
            else None,
            fp,
            ap,
            self.inputs.charge_spin(charge_spin),
            moments,
            prepared_batch=batch,
            request=request.requested,
            compute_hessian=True,
            do_atomic_virial=request.atomic_virial,
        )
