# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor construction, graph topology and graph-lower inference."""

from collections.abc import (
    Callable,
)
from dataclasses import (
    replace,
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
    build_topologies,
    check_complete_frames,
    check_periodic_cells,
    flatten_topologies,
    pack_molecules,
)
from deepmd.dpmodel.neighbor.graph.ase_builder import (
    ase_image_edges,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.dpmodel.output_def import (
    OutputVariableDef,
)
from deepmd.execution.neighbor.auto_neighbor_list import (
    make_neighbor_list,
)
from deepmd.execution.neighbor.canonical_graph import (
    CANONICAL_LOWER_KIND,
    BorderPlan,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.infer.graph_session import (
    GraphRequest,
    GraphSession,
    GraphSource,
    full_graph_inputs,
    graph_inputs,
)
from deepmd.infer.loader import (
    LoadedModel,
)
from deepmd.infer.verlet_cache import (
    VerletCache,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.exclusions import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.neighbor.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.graph.topology import (
        Topology,
    )
    from deepmd.execution.graph import (
        GraphInputs,
    )
    from deepmd.execution.model import (
        ModelExecutor,
    )
    from deepmd.execution.neighbor.canonical_graph import (
        CanonicalGraph,
    )
    from deepmd.model.batch_graph import (
        BatchGraph,
    )


class GraphEvaluator(LoadedModel):
    """Build lower inputs and evaluate local graphs on the model device."""

    def close(self) -> None:
        """Release the session's device workspace, candidates and input snapshots."""
        self._release_graph()
        self._vesin_search.clear()
        self._requests.clear()
        if self._verlet is not None:
            self._verlet.clear()

    def _release_graph(self) -> None:
        """Retire replay storage before changing the producer or batch layout."""
        if self._session is not None:
            self._session.release()
            self._session = None
        if self._verlet is not None:
            self._verlet.pairs = None

    def _setup_neighbors(
        self, nlist_backend: str, neighbor_graph_method: str, neighbor_skin: float
    ) -> None:
        self._session: GraphSession | None = None
        self._verlet: VerletCache | None = None
        self._requests: dict[tuple[str, ...], GraphRequest] = {}
        self._neighbor_graph_method = neighbor_graph_method
        # CUDA destination grouping belongs to the graph CSR construction.
        self._vesin_search = VesinNeighborSearch(
            skin=neighbor_skin, sorted=self._device.type != "cuda"
        )

        if self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND and (
            self.metadata.get("canonical_index_dtype") != "auto"
            or self.metadata.get("canonical_index_storage") != "byte_words"
        ):
            raise ValueError(
                "Compact canonical graph artifacts require automatic-width byte "
                "indices; re-freeze the model with the current DeePMD-kit version."
            )

        if neighbor_graph_method != "auto" and self.metadata["bounded_neighbors"]:
            raise ValueError(
                f"neighbor_graph_method={neighbor_graph_method!r} only applies to "
                "full neighborhoods. Use nlist_backend to select the search "
                "for a bounded neighborhood."
            )

        self._setup_neighbor_backend(nlist_backend)
        kind = self.metadata.get("lower_input_kind")
        self._bind_tally = (
            self._device.type == "cuda"
            and kind == CANONICAL_LOWER_KIND
            and self.metadata.get("canonical_evaluator") != "graph"
        )
        if kind == CANONICAL_LOWER_KIND and (
            self.get_dim_fparam() or self.get_dim_aparam()
        ):
            raise ValueError(
                "Compact canonical archives cannot require fparam or aparam."
            )
        if self.metadata["bounded_neighbors"] or not neighbor_skin:
            return
        if (
            self.metadata.get("canonical_requires_reciprocal")
            and self._pair_excl is not None
        ):
            return
        method = self._single_builder
        if not VerletCache.supports(method, self._device):
            return
        self._verlet = VerletCache(
            self._rcut, neighbor_skin, self._device, self._pair_excl, method=method
        )
        # Independent batches perform exact searches without a second skin.
        self._vesin_search = VesinNeighborSearch()

    def graph_session(self, *, device_outputs: bool) -> GraphSession | None:
        """Bind a graph source to the evaluator's persistent CUDA storage."""
        if self._device.type != "cuda":
            return None
        if self._session is not None and self._session.device_outputs != device_outputs:
            self._release_graph()
        if self._session is None:
            self._session = GraphSession(
                self.runner,
                self.metadata,
                self._device,
                device_outputs=device_outputs,
                eager=self.eager,
            )
        return self._session

    @cached_property
    def _border(self) -> BorderPlan:
        return BorderPlan.single_domain(self._device)

    @cached_property
    def _single_builder(self) -> str:
        if self._neighbor_graph_method == "auto":
            return self._resolve_neighbor_graph_method("auto", self._device, nf=1)
        return self._neighbor_graph_method

    @staticmethod
    def _resolve_neighbor_graph_method(
        method: str, device: torch.device, nf: int | None = None
    ) -> str:
        """Validate and optionally resolve the graph builder for ``device``.

        ``"auto"`` is left unresolved when ``nf`` is omitted so construction-
        time setup can defer to :meth:`_build_eval_graph`, where the frame
        count is known and vesin can be gated on ``nf == 1``.
        """
        if method not in ("auto", "dense", "ase", "cell", "vesin", "nv"):
            raise ValueError(
                f"Unknown neighbor_graph_method {method!r}; "
                "expected 'auto', 'dense', 'ase', 'cell', 'vesin', or 'nv'."
            )
        if method != "auto":
            return method
        if nf is None:
            return "auto"

        from deepmd.execution.neighbor.graph_builder import (
            resolve_auto_graph_builder,
        )

        return resolve_auto_graph_builder(device, nf)

    def _setup_neighbor_backend(self, nlist_backend: str) -> None:
        """Validate the lower contract before selecting a persistent search strategy."""
        if nlist_backend not in ("auto", "vesin", "nv", "native"):
            raise ValueError(
                f"Unknown nlist_backend '{nlist_backend}'; "
                "expected 'auto', 'vesin', 'nv', or 'native'."
            )
        if not self.metadata["bounded_neighbors"]:
            if self.neighbor_list is not None:
                raise ValueError(
                    "neighbor_list cannot be used with a full neighborhood. "
                    "Use neighbor_graph_method='ase' for ASE-based graph construction."
                )
            if nlist_backend != "auto":
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} only applies to "
                    "bounded neighborhoods. Use neighbor_graph_method to "
                    "select the full-neighborhood graph builder."
                )
            self._neighbor_graph_method = self._resolve_neighbor_graph_method(
                self._neighbor_graph_method, self._device
            )
            self._nlist_builder = None
            return
        if self.metadata["has_grid"]:
            if self.neighbor_list is not None or nlist_backend not in (
                "auto",
                "native",
            ):
                raise ValueError(
                    "A grid requires the native search with atoms as the only "
                    "neighbor sources. Omit neighbor_list and use nlist_backend='native'."
                )
            self._nlist_builder = None
            return
        # Complete molecules are nonperiodic. Their nominal radius covers
        # every pair and is not a physical bin size for a spatial search.
        if nlist_backend == "auto" and self.metadata.get("graph_reads_coord"):
            nlist_backend = "native"
        ase_provided = self.neighbor_list is not None
        if nlist_backend in ("vesin", "nv"):
            if self._is_spin:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} is not supported for spin models. "
                    "use nlist_backend='native' (or 'auto')."
                )
            if ase_provided:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} conflicts with an explicitly "
                    "supplied ASE neighbor_list; pass only one."
                )
        self._nlist_builder = (
            make_neighbor_list(nlist_backend, self._device, search=self._vesin_search)
            if not self._is_spin and not ase_provided
            else None
        )

    def _ase_edges(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray | None,
    ) -> ImageEdges:
        """Select ordinary rows on the host or cover every displaced site pair."""
        displacement = None
        if self.metadata.get("spin_scheme") == "deepspin":
            from deepmd.dpmodel.model.spin_model import (
                SpinModelBase,
            )

            displacement = SpinModelBase.virtual_displacement(
                spins, atom_types, np.asarray(self.metadata["virtual_scale"])
            )
        edges = ase_image_edges(
            self.neighbor_list,
            coords,
            atom_types,
            cells,
            self._rcut,
            limit=self.metadata["graph_selection_limit"],
            displacement=displacement,
        )
        return ImageEdges(
            *(
                None if field is None else torch.as_tensor(field, device=self._device)
                for field in edges
            )
        )

    def _bounded_batch(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray | None,
        *,
        positions: torch.Tensor | None = None,
        moments: torch.Tensor | None = None,
        grid: np.ndarray | None = None,
    ) -> "BatchGraph":
        """Select the model's bounded neighborhood on the requested search backend."""
        from deepmd.execution.neighbor.ranked import (
            build_ranked_graph,
        )
        from deepmd.model.batch_graph import (
            BatchGraph,
            build_bounded_batch,
        )

        nframes, natoms = coords.shape[:2]
        atom_types = self._frame_types(atom_types, nframes)
        types = torch.as_tensor(atom_types, dtype=torch.int64, device=self._device)
        molecular = self.metadata.get("graph_reads_coord")
        external = self.neighbor_list is not None
        if positions is None and (molecular or not external):
            positions = torch.as_tensor(
                coords, dtype=torch.float64, device=self._device
            )
        box = (
            self._vesin_search.upload_cells(cells, self._device)
            if molecular or not external
            else None
        )
        if grid is not None:
            dtype = self._ranked_coord_dtype
            # A reversed query axis has a negative NumPy stride, which
            # tensors cannot represent even when the axis has length one.
            if min(grid.strides) < 0:
                grid = grid.copy()
            return build_bounded_batch(
                positions.to(dtype),
                types,
                box.to(dtype) if box is not None else None,
                self._rcut,
                self.metadata["graph_selection_limit"],
                grid=torch.as_tensor(grid, device=self._device, dtype=dtype),
                query_type=self.get_ntypes() - 1,
                pair_excl=self._pair_excl,
                edge_dtype=self._ranked_edge_dtype,
            )
        molecules = None
        if molecular:
            molecules = BatchGraph(
                *pack_molecules(
                    positions.to(self._ranked_coord_dtype),
                    types,
                    box,
                    min_frame_size=self.metadata["min_frame_size"],
                    max_frame_size=self.metadata["max_frame_size"],
                )
            )
            if "graph_selection_limit" not in self.metadata:
                return molecules
            # A local term in a molecular composition uses the same real
            # atoms. A zero cell marks the absence of periodic images.
            cells = box = None
        candidates = None
        if external:
            candidates = self._ase_edges(coords, cells, atom_types, spins)
            positions = candidates.centers.reshape(nframes, natoms, 3)
        if self.metadata.get("spin_scheme") == "deepspin":
            from deepmd.model.spin_graph import (
                build_site_graph,
            )

            return build_site_graph(
                positions,
                types,
                moments.reshape(nframes, natoms, 3),
                box.reshape(nframes, 9) if box is not None else None,
                virtual_scale=self._virtual_scale,
                rcut=self._rcut,
                limit=self.metadata["graph_selection_limit"],
                pair_excl=self._pair_excl,
                coord_dtype=self._ranked_coord_dtype,
                edge_dtype=self._ranked_edge_dtype,
                candidates=candidates,
            )
        graph = build_ranked_graph(
            positions,
            types,
            box,
            self._rcut,
            self._sel,
            mixed_types=self._mixed_types,
            pair_excl=self._pair_excl,
            edge_dtype=self._ranked_edge_dtype,
            coord_dtype=self._ranked_coord_dtype,
            neighbor_list=candidates if candidates is not None else self._nlist_builder,
            sort_neighbors=not self.eager or self._model.need_sorted_nlist_for_lower(),
        )
        if molecules is None:
            return BatchGraph(graph, types.reshape(-1), None)
        return molecules.bind_molecular_edges(graph, types)

    def _prepare_parameters(
        self,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        nframes: int,
        natoms: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Prepare frame and atomic parameters for the selected model."""
        if fparam is not None:
            fparam_t = torch.as_tensor(
                np.ascontiguousarray(fparam).reshape(nframes, self.get_dim_fparam()),
                dtype=torch.float64,
                device=device,
            )
        elif self.get_dim_fparam() > 0:
            # Compiled lower interfaces require a tensor for frame parameters;
            # omitted values use the defaults stored in the model metadata.
            default_fp = self.metadata.get("default_fparam")
            if default_fp is None:
                raise ValueError(
                    f"fparam is required for this model (dim_fparam={self.get_dim_fparam()}) "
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
                np.ascontiguousarray(aparam).reshape(
                    nframes, natoms, self.get_dim_aparam()
                ),
                dtype=torch.float64,
                device=device,
            )
        elif self.get_dim_aparam() > 0:
            # Atomic parameters have no model-level default.
            raise ValueError(
                f"aparam is required for this model (dim_aparam={self.get_dim_aparam()}) "
                "but was not provided."
            )
        else:
            aparam_t = None
        return fparam_t, aparam_t

    def graph_request(self, keys: tuple[str, ...]) -> GraphRequest:
        """Reuse the resolved tally and output axes while the request stays constant."""
        if keys not in self._requests:
            self._requests[keys] = GraphRequest.select(keys, self.graph_outputs)
        return self._requests[keys]

    def _eval_model_graph(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        request_defs: list[OutputVariableDef],
        charge_spin: np.ndarray | None = None,
        spins: np.ndarray | None = None,
        versions: tuple[object | None, object | None] = (None, None),
        grid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the requested frame, atom and query outputs."""
        keys = tuple(self._output_keys.get(d.name) for d in request_defs)
        nframes, natoms = coords.shape[0], atom_types.shape[-1]
        pairs = None
        request = self.graph_request(
            tuple(key for key in keys if key in self.graph_outputs)
        )
        atomic = request.atomic_virial
        if (
            self._verlet is not None
            and nframes == 1
            and natoms
            and not (atom_types < 0).any()
        ):
            pairs = self._verlet.update(
                coords,
                cells,
                versions[1],
                self._wants_source_csr(atomic),
                atom_types.reshape(-1),
            )
        if pairs is None:
            self._release_graph()
            inputs, batch = self._prepare_graph_inputs(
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
            controller = self.auto_batch_size
            if controller is not None and not controller.needs_workspace_estimate(
                nframes, natoms
            ):
                controller = None
            result = request.evaluate(
                self.runner,
                inputs,
                eager=self.eager,
                bind_tally=self._bind_tally and natoms > 0,
                batch_size=controller,
            )
            if batch is not None and batch.node_index is not None:
                result = batch.restore(
                    dict(result), self.graph_outputs, natoms, grid=grid
                )
        else:
            session = self.graph_session(device_outputs=False)
            types = atom_types.reshape(-1)
            atype = (
                session.stage_types(types, versions[0])
                if session is not None
                else torch.as_tensor(types, dtype=torch.int64, device=self._device)
            )
            result = self.evaluate_graph(
                pairs,
                atype,
                cells,
                *self._graph_parameters(nframes, natoms, fparam, aparam, spins),
                charge_spin=charge_spin,
                request=request,
            )
        if request.tensor_derivatives:
            # The public tensor interface moves atoms behind components.
            # Expose the frame and atom axes before that permutation.
            result = dict(result)
            for key in request.tensor_derivatives:
                if (value := result.get(key)) is not None:
                    result[key] = value.reshape(
                        nframes, natoms, *self.graph_outputs[key].shape
                    )
        return self._collect_outputs(
            result,
            request_defs,
            keys,
            nframes,
            natoms,
            ngrid=grid.shape[1] if grid is not None else 0,
        )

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
        bind = self.graph_arguments(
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
        csr = self._wants_source_csr(request.atomic_virial)
        if session is not None:
            return session.run(source, bind, self._edge_dtype, csr, request)
        graph = source.compact(
            csr,
            canonical=self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND,
            dtype=self._edge_dtype,
            capacity=source.capacity,
        )
        return request.evaluate(
            self.runner,
            bind(graph),
            eager=self.eager,
            bind_tally=self._bind_tally and types.numel() > 0,
        )

    @staticmethod
    def _output_array(value: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return value

    def _build_device_graph(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        *,
        canonical: bool,
        with_source_csr: bool = True,
        device_coords: torch.Tensor | None = None,
    ) -> tuple["NeighborGraph | CanonicalGraph", torch.Tensor, int, int]:
        """Build the full neighborhood on the requested device and index layout."""
        from deepmd.dpmodel.neighbor.graph import (
            NeighborGraph,
        )
        from deepmd.execution.neighbor.canonical_graph import (
            CanonicalGraph,
            canonical_graph_from_neighbor_graph,
        )

        nframes = coords.shape[0]
        natoms = atom_types.shape[-1]
        atom_types = self._frame_types(atom_types, nframes)
        atype_t = torch.as_tensor(atom_types, dtype=torch.int64, device=self._device)
        graph = self._build_eval_graph(
            coords.reshape(nframes, natoms, 3),
            atom_types,
            cells.reshape(nframes, 9) if cells is not None else None,
            self._device,
            canonical=canonical,
            with_source_csr=with_source_csr,
            device_types=atype_t,
            device_coords=device_coords,
        )
        atype_t = atype_t.reshape(-1)
        edge_dtype = self._edge_dtype
        if not isinstance(graph, CanonicalGraph):
            # CPU builders return NumPy arrays; device builders return tensors.
            # All graph fields cross the model-device boundary together.
            n_node = torch.as_tensor(
                graph.n_node, dtype=torch.int64, device=self._device
            )
            graph = NeighborGraph(
                n_node=n_node,
                n_local=n_node,
                edge_index=torch.as_tensor(
                    graph.edge_index, dtype=torch.int64, device=self._device
                ),
                edge_vec=torch.as_tensor(
                    graph.edge_vec, dtype=edge_dtype, device=self._device
                ),
                edge_mask=torch.as_tensor(
                    graph.edge_mask, dtype=torch.bool, device=self._device
                ),
                destination_order=torch.as_tensor(
                    graph.destination_order, device=self._device
                ),
                destination_row_ptr=torch.as_tensor(
                    graph.destination_row_ptr, dtype=torch.int64, device=self._device
                ),
                source_order=torch.as_tensor(graph.source_order, device=self._device),
                source_row_ptr=torch.as_tensor(
                    graph.source_row_ptr, dtype=torch.int64, device=self._device
                ),
                destination_sorted=bool(graph.destination_sorted),
            )
            if canonical:
                if not graph.destination_sorted:
                    from deepmd.dpmodel.neighbor.graph import (
                        canonicalize_neighbor_graph,
                    )

                    graph = canonicalize_neighbor_graph(graph, nframes * natoms)
                graph = canonical_graph_from_neighbor_graph(graph)
        return graph, atype_t, nframes, natoms

    def _wants_source_csr(self, do_atomic_virial: bool) -> bool:
        """The frozen program declares whether it reads the source ordering."""
        if self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND:
            return do_atomic_virial or bool(
                self.metadata["canonical_requires_source_csr"]
            )
        return bool(
            self.metadata.get(
                "graph_source_csr", not self.metadata["bounded_neighbors"]
            )
        )

    def _graph_hessian(
        self,
        compiled: "ModelExecutor | None",
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        spins: np.ndarray | None,
        atomic: bool,
    ) -> dict[str, torch.Tensor]:
        """Use the inference neighborhood and the live model's coordinate pullback."""
        from deepmd.execution.graph import (
            forward_graph,
        )
        from deepmd.model.batch_graph import (
            BatchGraph,
        )

        def tensor(value: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(value, dtype=torch.float64, device=self._device)

        positions = tensor(coords)
        nf, nloc = coords.shape[:2]
        moments = tensor(spins) if spins is not None else None
        if self.metadata["bounded_neighbors"]:
            batch = self._bounded_batch(
                coords, cells, atom_types, spins, positions=positions, moments=moments
            )
            if batch.node_index is None:
                # Ranked rows retain the original frame slots. The Hessian
                # uses the same Cartesian directions, including padded atoms.
                index = torch.arange(nf * nloc, device=self._device, dtype=torch.int64)
                batch = batch._replace(node_index=index)
                types = batch.atype
            else:
                types = torch.as_tensor(
                    self._frame_types(atom_types, nf),
                    dtype=torch.int64,
                    device=self._device,
                )
        else:
            graph, types, _, _ = self._build_device_graph(
                coords, cells, atom_types, canonical=False, device_coords=positions
            )
            batch = BatchGraph.from_rectangular(replace(graph, n_local=None), types)
        fp, ap = self._prepare_parameters(fparam, aparam, nf, nloc, self._device)
        return forward_graph(
            self._model,
            positions,
            types.reshape(nf, nloc),
            tensor(cells) if cells is not None else None,
            fp,
            ap,
            self._make_charge_spin_input(nf, charge_spin),
            moments,
            executor=compiled,
            prepared_batch=batch,
            compute_hessian=True,
            do_atomic_virial=atomic,
        )

    def _prepare_graph_batch(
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
    ) -> tuple["BatchGraph", "GraphInputs"]:
        """Bind predictions and hidden features to the same physical nodes."""
        from deepmd.execution.graph import (
            GraphInputs,
        )
        from deepmd.model.batch_graph import (
            BatchGraph,
        )

        moments = (
            torch.as_tensor(spins, dtype=torch.float64, device=self._device).reshape(
                -1, 3
            )
            if spins is not None
            else None
        )
        if self.metadata["bounded_neighbors"]:
            batch = self._bounded_batch(
                coords,
                cells,
                atom_types,
                spins,
                positions=positions,
                moments=moments,
                grid=grid,
            )
        else:
            graph, types, _, _ = self._build_device_graph(
                coords,
                cells,
                atom_types,
                canonical=False,
                device_coords=positions,
                with_source_csr=with_source_csr,
            )
            batch = BatchGraph(graph, types, None)

        graph = batch.graph
        natoms = atom_types.shape[-1]
        nframes = graph.n_node.numel()
        fp = ap = None
        if graph.selection is not None or not descriptor_only:
            fp, ap = self._prepare_parameters(
                fparam, aparam, nframes, natoms, self._device
            )
            if ap is not None:
                ap = batch.nodes(ap.flatten(0, 1))
        cs = self._make_charge_spin_input(nframes, charge_spin)
        if self.metadata["bounded_neighbors"]:
            fp, ap, cs, moments = (
                value.to(self._ranked_coord_dtype) if value is not None else None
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

    def _prepare_graph_inputs(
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
    ) -> tuple[tuple, "BatchGraph | None"]:
        """Bind the graph and keep its batch map for rectangular restoration."""
        from deepmd.execution.neighbor.canonical_graph import (
            validate_reciprocal_canonical_graph,
        )

        canonical = self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND
        topology_names = self.metadata.get("topologies", ())
        device_coords = (
            torch.as_tensor(coords, dtype=torch.float64, device=self._device).reshape(
                coords.shape[0], -1, 3
            )
            if topology_names
            else None
        )
        if not canonical:
            batch, inputs = self._prepare_graph_batch(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                spins=spins,
                grid=grid,
                positions=device_coords,
                with_source_csr=self._wants_source_csr(do_atomic_virial),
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
                        batch.atype.numel(), dtype=torch.int64, device=self._device
                    )
                tail = (owners, *tail)
            return graph_inputs(inputs, tail, eager=self.eager), batch

        graph, atype_t, nframes, natoms = self._build_device_graph(
            coords,
            cells,
            atom_types,
            canonical=True,
            with_source_csr=self._wants_source_csr(do_atomic_virial),
            device_coords=device_coords,
        )
        if self.metadata["canonical_requires_reciprocal"]:
            # Dense ghost subtraction can round one member of a pair across
            # the cutoff in a skew cell. Exclusions also require validation.
            if (
                self._builder(nframes) not in ("vesin", "nv", "cell", "ase")
                or self._pair_excl is not None
            ):
                validate_reciprocal_canonical_graph(graph)
        fp, ap, moments = self._graph_parameters(nframes, natoms, fparam, aparam, spins)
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

    def _graph_parameters(
        self,
        frames: int,
        atoms: int,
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
        if self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND:
            return None, None, moments
        fp, ap = self._prepare_parameters(
            fparam, aparam, frames, atoms, torch.device("cpu")
        )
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
    ) -> Callable[["NeighborGraph | CanonicalGraph"], tuple]:
        """Stage frame and atom inputs once for each search or replay attempt."""
        canonical = self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        frames = counts.numel()
        if moments is not None:
            dtype = torch.float32 if canonical else torch.float64
            if session is not None:
                moments = session.upload("spin", moments, dtype=dtype)
            else:
                # Eager magnetic forces differentiate with respect to moments.
                moments = moments.to(
                    device=self._device, dtype=dtype, copy=moments.is_inference()
                ).contiguous()

        def stage(name: str, value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            if session is None:
                return value.to(self._device)
            return session.upload(name, value)

        return partial(
            full_graph_inputs,
            types=atype,
            spin=moments,
            fparam=stage("fparam", fparam),
            aparam=stage("aparam", aparam),
            charge_spin=self._make_charge_spin_input(
                frames, charge_spin, session=session
            ),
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
        canonical = self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        n_global = None
        if self.metadata.get("graph_reads_n_global"):
            if atom_types is not None:
                n_global = self._physical_frame_counts(atom_types, frames, self._device)
            if n_global is None:
                n_global = counts

        names = self.metadata.get("topologies", ())
        topologies = {}
        tail = []
        if names:
            assert positions is not None
            coordinates = positions.reshape(-1, 3)
            boxes = cells.reshape(frames, 9) if cells is not None else None
            if canonical:
                if PME_MESH not in names:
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
                    names, coordinates, boxes, atype, counts, session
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
        topology_names: tuple[str, ...],
        coord: torch.Tensor,
        box_input: np.ndarray | None,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        session: GraphSession | None,
    ) -> dict[str, "Topology"]:
        """Build the long-range topology using only physical sites."""
        nframes = n_node.shape[0]
        edge_dtype = self._edge_dtype
        device = self._device
        if session is not None and self._pair_excl is None:
            mesh = session.mesh_inputs(coord, box_input, edge_dtype)
            if mesh is not None:
                return mesh
        # Padding slots of a mixed-type batch are no atoms and join no pair.
        # The cell is torch like the coordinates: the topologies it
        # namespaces feed the torch graph lower directly (a numpy cell would
        # produce numpy leaves).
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
            topology_names,
            torch.as_tensor(coord, dtype=edge_dtype, device=device),
            n_node,
            box_t,
            node_mask=atype >= 0,
            atype=atype,
            pair_excl=self._pair_excl,
            topology_params=self.metadata.get("topology_params"),
        )

    def _builder(self, frames: int) -> str:
        if frames == 1:
            return self._single_builder
        if self._neighbor_graph_method == "auto":
            return self._resolve_neighbor_graph_method("auto", self._device, nf=frames)
        return self._neighbor_graph_method

    def _build_eval_graph(
        self,
        coord_input: np.ndarray,
        atom_types: np.ndarray,
        box_input: np.ndarray | None,
        device: "torch.device",
        *,
        canonical: bool = False,
        with_source_csr: bool = True,
        device_types: torch.Tensor | None = None,
        device_coords: torch.Tensor | None = None,
    ) -> "NeighborGraph | CanonicalGraph":
        """Build a destination-major graph with the requested input ABI."""
        from deepmd.execution.neighbor.graph_builder import (
            build_neighbor_graph_for_method,
        )

        coord_input = np.ascontiguousarray(coord_input)
        if box_input is not None:
            box_input = np.ascontiguousarray(box_input)
        method = self._builder(len(coord_input))
        pair_excl = self._pair_excl
        if not atom_types.size and not canonical:
            # A generic graph has no valid endpoint for a masked storage
            # slot when the entire batch has zero nodes.
            from deepmd.dpmodel.neighbor.graph import (
                GraphLayout,
                neighbor_graph_from_ijs,
            )

            empty = np.empty(0, dtype=np.int64)
            return neighbor_graph_from_ijs(
                empty,
                empty,
                empty.reshape(0, 3),
                coord_input,
                None,
                empty,
                np.zeros(len(coord_input), dtype=np.int64),
                layout=GraphLayout(min_edges=0),
                canonicalize=True,
            )
        if method in ("dense", "ase"):
            return build_neighbor_graph_for_method(
                method,
                coord_input,
                atom_types,
                box_input,
                self._rcut,
                pair_excl,
                canonicalize=True,
            )

        target = torch.device("cpu") if method == "cell" else device
        cc = device_coords
        if cc is None or cc.device != target:
            cc = torch.as_tensor(coord_input, dtype=torch.float64, device=target)
        aa = device_types
        if aa is None or aa.device != target:
            aa = torch.as_tensor(atom_types, dtype=torch.int64, device=target)
        search = self._vesin_search if method == "vesin" else None
        if search is not None:
            bb = search.upload_cells(box_input, target)
        elif box_input is not None:
            bb = torch.as_tensor(box_input, dtype=torch.float64, device=target)
        else:
            bb = None
        virtual = (atom_types < 0).any()
        if method == "cell" and len(cc) == 1 and pair_excl is None and not virtual:
            from deepmd.execution.neighbor.cell_graph_builder import (
                build_neighbor_graph_fused,
            )

            return build_neighbor_graph_fused(
                cc.reshape(-1, 3),
                aa.reshape(-1),
                bb.reshape(3, 3) if bb is not None else None,
                self._rcut,
                edge_dtype=self._edge_dtype,
            )
        if search is not None and canonical and pair_excl is None:
            from deepmd.execution.neighbor.vesin_graph_builder import (
                build_canonical_graph_vesin,
            )

            return build_canonical_graph_vesin(
                cc,
                bb.reshape(-1, 3, 3) if bb is not None else None,
                self._rcut,
                search,
                node_mask=aa >= 0 if virtual else None,
                with_source_csr=with_source_csr,
            )
        # Ragged compaction must not change the frame offsets of a
        # rectangular input with virtual slots or excluded pairs.
        if method == "nv" and pair_excl is None and not virtual:
            from deepmd.execution.neighbor.ragged_nv_graph import (
                build_canonical_graph_nv,
                build_ragged_neighbor_graph_nv,
            )

            coords = cc.reshape(-1, 3)
            types = aa.reshape(-1)
            counts = aa.new_full((aa.shape[0],), aa.shape[1])
            if not canonical:
                return build_ragged_neighbor_graph_nv(
                    coords, types, counts, bb, self._rcut, None, with_csr=True
                )
            graph = build_canonical_graph_nv(
                coords, types, counts, bb, self._rcut, with_source_csr=with_source_csr
            )
            if graph is not None:
                return graph
        return build_neighbor_graph_for_method(
            method,
            cc,
            aa,
            bb,
            self._rcut,
            pair_excl,
            canonicalize=True,
            search=search,
        )

    @cached_property
    def _ranked_coord_dtype(self) -> torch.dtype:
        """Preserve the precision used between the search and the descriptor."""
        from deepmd.execution.runtime import (
            env,
        )

        return env.PRECISION_DICT[self.metadata["graph_coord_dtype"]]

    @cached_property
    def _ranked_edge_dtype(self) -> torch.dtype | None:
        """Mixed consumers subtract original images in each child's precision."""
        if (
            self.metadata["graph_reads_sources"]
            and self._edge_dtype == self._ranked_coord_dtype
        ):
            return None
        return self._edge_dtype

    @cached_property
    def _edge_dtype(self) -> torch.dtype:
        """Use the program's endpoint precision, including mixed input models."""
        from deepmd.execution.runtime import (
            env,
        )

        return env.PRECISION_DICT[self.metadata["graph_edge_dtype"]]

    @cached_property
    def _pair_excl(self) -> "PairExcludeMask | None":
        """Return model exclusions on the physical or paired site type axis.

        The mask is NumPy-backed so the search can use either NumPy arrays
        or tensors on the model device independently of the live weights.
        """
        from deepmd.dpmodel.neighbor.exclusions import (
            PairExcludeMask,
        )

        pairs = self.metadata.get("pair_exclude_types")
        if not pairs:
            return None
        ntypes = self.get_ntypes()
        if self.metadata.get("spin_scheme") == "deepspin":
            ntypes *= 2
        return PairExcludeMask(ntypes, [tuple(pair) for pair in pairs])
