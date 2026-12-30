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

import torch

from deepmd.execution.geometry.batch import (
    BatchGraph,
)
from deepmd.execution.graph import (
    forward_graph,
)
from deepmd.execution.kernels.dispatch import (
    kernel_target,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    MatmulPrecisionPolicy,
)
from deepmd.infer.graph.frames import (
    frame_types,
)
from deepmd.infer.graph.inputs import (
    InputBuilder,
)
from deepmd.infer.graph.neighbors import (
    NeighborSearch,
)
from deepmd.infer.graph.program import (
    BoxedGraph,
    GraphRequest,
    LiveGraph,
)
from deepmd.infer.graph.replay import (
    GraphSession,
    GraphSource,
)

if TYPE_CHECKING:
    import ase.neighborlist
    import numpy as np

    from deepmd.dpmodel.output_def import (
        OutputVariableDef,
    )
    from deepmd.execution.runtime.budget import (
        AutoBatchSize,
    )


class GraphEvaluator:
    """Own the neighbor search, requests and replay storage of one program."""

    def __init__(
        self,
        runner: LiveGraph | BoxedGraph | torch.nn.Module,
        metadata: dict[str, Any],
        device: torch.device,
        *,
        outputs: dict[str, OutputVariableDef],
        ntypes: int,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None,
        nlist_backend: str,
        neighbor_graph_method: str,
        neighbor_skin: float,
    ) -> None:
        self.runner = runner
        self.device = device
        self.outputs = outputs
        self._requests: dict[tuple[str, ...], GraphRequest] = {}
        self._session: GraphSession | None = None
        search = NeighborSearch(
            metadata,
            device,
            ntypes=ntypes,
            sort_neighbors=(
                not isinstance(runner, LiveGraph)
                or not metadata["bounded_neighbors"]
                or runner.model.need_sorted_nlist_for_lower()
            ),
            neighbor_list=neighbor_list,
            nlist_backend=nlist_backend,
            neighbor_graph_method=neighbor_graph_method,
            neighbor_skin=neighbor_skin,
        )
        self.inputs = InputBuilder(
            search, model=runner.model if isinstance(runner, LiveGraph) else None
        )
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
            verlet.pairs = None

    def replay(self, *, device_outputs: bool) -> GraphSession | None:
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
                device_outputs=device_outputs,
            )
        return self._session

    def request(self, keys: tuple[str, ...]) -> GraphRequest:
        """Reuse the resolved tally and output axes while the request stays constant."""
        if keys not in self._requests:
            self._requests[keys] = GraphRequest.select(keys, self.outputs)
        return self._requests[keys]

    def evaluate(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        keys: tuple[str, ...],
        charge_spin: np.ndarray | None = None,
        spins: np.ndarray | None = None,
        versions: tuple[object | None, object | None] = (None, None),
        grid: np.ndarray | None = None,
        *,
        batch_size: AutoBatchSize | None = None,
    ) -> dict[str, torch.Tensor] | dict[str, np.ndarray]:
        """Evaluate the requested frame, atom and query outputs."""
        nframes, natoms = coords.shape[0], atom_types.shape[-1]
        request = self.request(keys)
        if request.hessian and isinstance(self.runner, LiveGraph):
            with (
                kernel_target(self.device),
                torch.inference_mode(False),
                torch.enable_grad(),
                MatmulPrecisionPolicy(False, device=self.device).projected("exact"),
            ):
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
                versions[1],
                self.inputs.wants_source_csr(atomic),
                atom_types.reshape(-1),
            )
        if pairs is None:
            self._release_graph()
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
            result = request.evaluate(
                self.runner,
                inputs,
                bind_tally=self._bind_tally and natoms > 0,
                batch_size=batch_size,
            )
            if batch is not None and batch.node_index is not None:
                result = batch.restore(result, self.outputs, natoms, grid=grid)
        else:
            session = self.replay(device_outputs=False)
            types = atom_types.reshape(-1)
            atype = (
                session.stage_types(types, versions[0])
                if session is not None
                else torch.as_tensor(types, dtype=torch.int64, device=self.device)
            )
            result = self.evaluate_graph(
                pairs,
                atype,
                cells,
                *self.inputs.host_parameters(nframes, fparam, aparam, spins),
                charge_spin=charge_spin,
                request=request,
            )
        return result

    def evaluate_graph(
        self,
        source: GraphSource,
        types: torch.Tensor,
        cells: np.ndarray | None,
        fparam: torch.Tensor | None,
        aparam: torch.Tensor | None,
        moments: torch.Tensor | None,
        charge_spin: np.ndarray | None,
        request: GraphRequest,
    ) -> dict[str, np.ndarray] | dict[str, torch.Tensor]:
        """Evaluate complete frames from a bounded matrix or Verlet search."""
        session = self._session
        bind = self.inputs.graph_arguments(
            types,
            source.count,
            source.positions,
            cells,
            fparam,
            aparam,
            charge_spin,
            moments,
            session,
        )
        csr = self.inputs.wants_source_csr(request.atomic_virial)
        if session is not None:
            return session.run(
                source, bind, self.inputs.search.edge_dtype, csr, request
            )
        graph = source.compact(
            csr,
            canonical=self.inputs.canonical,
            dtype=self.inputs.search.edge_dtype,
            capacity=source.capacity,
        )
        return request.evaluate(
            self.runner,
            bind(graph),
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

        def tensor(value: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(value, dtype=torch.float64, device=self.device)

        positions = tensor(coords)
        nf, nloc = coords.shape[:2]
        moments = tensor(spins) if spins is not None else None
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
                types = torch.as_tensor(
                    frame_types(atom_types, nf),
                    dtype=torch.int64,
                    device=self.device,
                )
        else:
            graph, types = self.inputs.search.full_graph(
                coords, cells, atom_types, canonical=False, device_coords=positions
            )
            batch = BatchGraph.from_rectangular(replace(graph, n_local=None), types)
        fp, ap = self.inputs.parameters(fparam, aparam, nf, self.device)
        return forward_graph(
            self.runner.model,
            positions,
            types.reshape(nf, nloc),
            tensor(cells) if cells is not None else None,
            fp,
            ap,
            self.inputs.charge_spin(charge_spin),
            moments,
            executor=self.runner.executor,
            prepared_batch=batch,
            request=request.requested,
            compute_hessian=True,
            do_atomic_virial=request.atomic_virial,
        )
