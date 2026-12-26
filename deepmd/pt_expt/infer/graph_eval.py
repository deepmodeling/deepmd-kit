# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor construction, graph topology and graph-lower inference."""

from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch

from deepmd.dpmodel.output_def import (
    OutputVariableDef,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    PME_MESH,
    build_topologies,
    check_complete_frames,
    check_periodic_cells,
    flatten_topologies,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.infer.nlist_builder import (
    DenseNeighborList,
)
from deepmd.pt_expt.infer.graph_session import (
    GraphSession,
    graph_inputs,
)
from deepmd.pt_expt.infer.loader import (
    LoadedModel,
)
from deepmd.pt_expt.utils.auto_neighbor_list import (
    make_neighbor_list,
)
from deepmd.pt_expt.utils.canonical_graph import (
    CANONICAL_LOWER_KIND,
    BorderPlan,
)
from deepmd.pt_expt.utils.edge_schema import (
    edge_schema_from_extended,
)
from deepmd.pt_expt.utils.verlet_cache import (
    VerletCache,
)
from deepmd.pt_expt.utils.vesin_search import (
    VesinNeighborSearch,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.utils.exclude_mask import (
        PairExcludeMask,
    )
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )
    from deepmd.pt_expt.utils.canonical_graph import (
        CanonicalGraph,
    )


class GraphEvaluator(LoadedModel):
    """Build lower inputs and evaluate local graphs on the model device."""

    _session: GraphSession | None = None
    _verlet: VerletCache | None = None

    def close(self) -> None:
        """Release the captured graph and its persistent device workspace."""
        if self._session is not None:
            self._session.release()
        if self._verlet is not None:
            self._verlet.pairs = None

    def _setup_neighbors(
        self, nlist_backend: str, neighbor_graph_method: str, neighbor_skin: float
    ) -> None:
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

        # ``neighbor_graph_method`` selects searches for graph and edge-vector
        # inputs. Extended-coordinate inputs use ``nlist_backend`` instead.
        if neighbor_graph_method != "auto" and self.metadata.get(
            "lower_input_kind"
        ) not in {"graph", "edge_vec", CANONICAL_LOWER_KIND}:
            raise ValueError(
                f"neighbor_graph_method={neighbor_graph_method!r} only applies to "
                "graph or edge-vector artifacts (lower_input_kind: 'graph', "
                "'dpa_canonical', or 'edge_vec'). "
                f"This model uses {self.metadata.get('lower_input_kind')!r}; "
                "use nlist_backend to select its neighbor-list builder."
            )

        self._setup_neighbor_backend(nlist_backend)
        kind = self.metadata.get("lower_input_kind")
        if kind == CANONICAL_LOWER_KIND and (
            self.get_dim_fparam() or self.get_dim_aparam()
        ):
            raise ValueError(
                "Compact canonical archives cannot require fparam or aparam."
            )
        if kind not in ("graph", CANONICAL_LOWER_KIND) or not neighbor_skin:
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
        if self._device.type == "cuda":
            self._session = GraphSession(self.runner, self.metadata, self._device)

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

        from deepmd.pt_expt.utils.graph_builder import (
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
        if self.metadata.get("lower_input_kind") in {"graph", CANONICAL_LOWER_KIND}:
            if self.neighbor_list is not None:
                raise ValueError(
                    "neighbor_list cannot be used with this graph-routed model: "
                    "switching to the nlist lower would change its inference "
                    "semantics. Use neighbor_graph_method='ase' for ASE-based "
                    "graph construction, or load an explicitly exported "
                    "nlist-form artifact."
                )
            if nlist_backend != "auto":
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} only applies to "
                    "nlist-routed artifacts and cannot be used with this "
                    "graph-routed model. Use neighbor_graph_method to select "
                    "the graph builder."
                )
            self._neighbor_graph_method = self._resolve_neighbor_graph_method(
                self._neighbor_graph_method, self._device
            )
            self._nlist_builder = None
            return
        if (
            self.metadata.get("lower_input_kind") == "edge_vec"
            and self._neighbor_graph_method != "auto"
        ):
            if self._neighbor_graph_method not in ("vesin", "nv"):
                raise ValueError(
                    "Edge-vector artifacts support neighbor_graph_method "
                    "'auto', 'vesin', or 'nv'; "
                    f"got {self._neighbor_graph_method!r}."
                )
            if nlist_backend != "auto":
                raise ValueError(
                    "Select only one of neighbor_graph_method and nlist_backend."
                )
            nlist_backend = self._neighbor_graph_method
        is_spin = bool(getattr(self, "_is_spin", False))
        # Native-spin edge artifacts share the energy neighbor strategy.
        # Virtual-atom spin expansion retains the native nlist path.
        ase_provided = self.neighbor_list is not None
        unsupported = (
            "spin models"
            if is_spin and self.metadata.get("lower_input_kind") != "edge_vec"
            else None
        )
        if nlist_backend in ("vesin", "nv"):
            if unsupported is not None:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} is not supported for {unsupported}; "
                    "use nlist_backend='native' (or 'auto')."
                )
            if ase_provided:
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} conflicts with an explicitly "
                    "supplied ASE neighbor_list; pass only one."
                )
        self._nlist_builder = (
            make_neighbor_list(
                nlist_backend,
                self._device,
                search=self._vesin_search,
                return_mode=(
                    "edges"
                    if self.metadata.get("lower_input_kind") == "edge_vec"
                    else "extended"
                ),
            )
            if unsupported is None and not ase_provided
            else None
        )

    @cached_property
    def _dense_neighbors(self) -> DenseNeighborList:
        return DenseNeighborList(
            self._rcut,
            self._sel,
            self._mixed_types,
            self._pair_excl,
            self._nlist_builder,
        )

    def _prepare_nlist_inputs(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None = None,
        *,
        edge_vec: bool = False,
    ) -> tuple:
        """Build the dense or edge-vector lower and its map to local atoms."""
        nframes, natoms = coords.shape[0], atom_types.shape[-1]
        atom_types = self._expande_atype(atom_types, nframes, atom_types.ndim == 2)
        positions = coords.reshape(nframes, natoms, 3)
        edges = None
        if self.neighbor_list is not None:
            ext, types, neighbors, mapping = self._dense_neighbors.build_ase(
                self.neighbor_list, positions, cells, atom_types
            )
            ext = torch.as_tensor(ext, dtype=torch.float64, device=self._device)
            types = torch.as_tensor(types, dtype=torch.int64, device=self._device)
            neighbors = torch.as_tensor(
                neighbors, dtype=torch.int64, device=self._device
            )
            mapping = torch.as_tensor(mapping, dtype=torch.int64, device=self._device)
        else:
            xyz = torch.as_tensor(positions, dtype=torch.float64, device=self._device)
            species = torch.as_tensor(
                atom_types, dtype=torch.int64, device=self._device
            )
            box = self._vesin_search.upload_cells(cells, self._device)
            if edge_vec and self._nlist_builder is not None:
                edges = self._nlist_builder.build(
                    xyz, species, box, self._rcut, self._sel, return_mode="edges"
                )
                mapping = torch.arange(
                    natoms, dtype=torch.int64, device=self._device
                ).expand(nframes, -1)
            else:
                ext, types, neighbors, mapping = self._dense_neighbors.build_native(
                    xyz, box, species
                )

        if edge_vec:
            if edges is None:
                edges = edge_schema_from_extended(
                    ext, types[:, :natoms], neighbors, mapping
                )
            geometry = (
                edges.coord,
                edges.atype,
                edges.edge_index,
                edges.edge_vec,
                edges.edge_scatter_index,
                edges.edge_mask,
            )
        else:
            geometry = (ext, types, neighbors, mapping)
        fp, ap = self._prepare_optional_lower_inputs(
            fparam, aparam, nframes, natoms, self._device
        )
        condition = self._make_charge_spin_input(nframes, charge_spin)
        return (*geometry, fp, ap, condition), mapping, nframes, natoms

    def _prepare_optional_lower_inputs(
        self,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        nframes: int,
        natoms: int,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Prepare optional frame and atomic parameters for lower interfaces."""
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
    ) -> tuple[np.ndarray, ...]:
        """Evaluate owned frames with ordinary or magnetic force outputs."""
        atomic = self._needs_atomic_virial(request_defs)
        keys = tuple(self._OUTDEF_DP2BACKEND.get(d.name) for d in request_defs)
        nframes, natoms = coords.shape[0], atom_types.shape[-1]
        pairs = None
        source_csr = self._wants_source_csr(atomic)
        if (
            self._verlet is not None
            and nframes == 1
            and natoms
            and not (atom_types < 0).any()
        ):
            pairs = self._verlet.update(
                coords, cells, versions[1], source_csr, atom_types.reshape(-1)
            )
        if pairs is None:
            self.close()
            inputs, nframes, natoms = self._prepare_graph_inputs(
                coords,
                cells,
                atom_types,
                fparam,
                aparam,
                charge_spin,
                spins=spins,
                do_atomic_virial=atomic,
            )
        else:
            session = self._session
            types = atom_types.reshape(-1)
            atype = (
                session.stage_types(types, versions[0])
                if session is not None
                else torch.as_tensor(types, dtype=torch.int64, device=self._device)
            )
            tail = self._graph_tail(
                atype,
                pairs.count,
                pairs.positions,
                cells,
                fparam,
                aparam,
                charge_spin,
                spins,
                session,
            )
            if session is not None:
                result = session.run(
                    pairs,
                    tail,
                    self._edge_dtype,
                    source_csr,
                    atomic,
                    tuple(k for k in keys if k is not None),
                )
                return self._collect_outputs(
                    result, request_defs, keys, nframes, natoms
                )
            graph = pairs.compact(
                source_csr,
                canonical=self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND,
                dtype=self._edge_dtype,
            )
            inputs = (*graph_inputs(graph, atype), *tail)
        result = self.runner(*inputs)
        return self._collect_outputs(result, request_defs, keys, nframes, natoms)

    def _collect_outputs(
        self,
        result: dict,
        request_defs: list[OutputVariableDef],
        keys: tuple[str | None, ...],
        nframes: int,
        natoms: int,
    ) -> tuple[np.ndarray, ...]:
        """Return requested model outputs with the public frame and atom axes."""
        outputs = []
        for d, key in zip(request_defs, keys, strict=True):
            shape = self._get_output_shape(d, nframes, natoms)
            value = result.get(key)
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            outputs.append(
                np.full(np.abs(shape), np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
                if value is None
                else value.reshape(shape)
            )
        return tuple(outputs)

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
        """Build one graph for all complete frames, preserving the model device and index ABI."""
        from deepmd.dpmodel.utils.neighbor_graph import (
            NeighborGraph,
        )
        from deepmd.pt_expt.utils.canonical_graph import (
            CanonicalGraph,
            canonical_graph_from_neighbor_graph,
        )

        nframes = coords.shape[0]
        if atom_types.ndim == 1:
            natoms = len(atom_types)
            atom_types = atom_types.reshape(1, -1)
            if nframes != 1:
                atom_types = np.tile(atom_types, (nframes, 1))
        else:
            natoms = atom_types.shape[1]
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
                    from deepmd.dpmodel.utils.neighbor_graph import (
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
        return bool(self.metadata.get("graph_source_csr", True))

    def _graph_hessian(
        self,
        compiled: torch.nn.Module | None,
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
        from deepmd.dpmodel.utils.neighbor_graph import (
            NeighborGraph,
        )
        from deepmd.pt_expt.execution.graph import (
            forward_graph,
        )
        from deepmd.pt_expt.model.batch_graph import (
            BatchGraph,
            use_batch_graph,
        )

        def tensor(value: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(value, dtype=torch.float64, device=self._device)

        positions = tensor(coords)
        graph, types, nf, nloc = self._build_device_graph(
            coords, cells, atom_types, canonical=False, device_coords=positions
        )
        # Each frame is complete. Only the local geometry enters autograd.
        local = NeighborGraph(
            n_node=graph.n_node,
            edge_vec=graph.edge_vec,
            edge_index=graph.edge_index,
            edge_mask=graph.edge_mask,
        )
        batch = BatchGraph.from_rectangular(local, types)
        fp, ap = self._prepare_optional_lower_inputs(
            fparam, aparam, nf, nloc, self._device
        )
        with use_batch_graph(self._model, batch):
            return forward_graph(
                self._model if compiled is None else compiled,
                positions,
                types.reshape(nf, nloc),
                tensor(cells) if cells is not None else None,
                fp,
                ap,
                self._make_charge_spin_input(nf, charge_spin),
                tensor(spins) if spins is not None else None,
                compute_hessian=True,
                do_atomic_virial=atomic,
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
        do_atomic_virial: bool = True,
    ) -> tuple[tuple[torch.Tensor | None, ...], int, int]:
        """Assemble the local graph, frame conditions, topology and optional communication plan."""
        from deepmd.pt_expt.utils.canonical_graph import (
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
        graph, atype_t, nframes, natoms = self._build_device_graph(
            coords,
            cells,
            atom_types,
            canonical=canonical,
            with_source_csr=self._wants_source_csr(do_atomic_virial),
            device_coords=device_coords,
        )
        if canonical and self.metadata["canonical_requires_reciprocal"]:
            # Dense ghost subtraction can round one member of a pair across
            # the cutoff in a skew cell. Exclusions also require validation.
            if (
                self._builder(nframes) not in ("vesin", "nv", "cell", "ase")
                or self._pair_excl is not None
            ):
                validate_reciprocal_canonical_graph(graph)
        n_global = (
            self._physical_frame_counts(atom_types, nframes, self._device)
            if self.metadata.get("graph_reads_n_global")
            else None
        )
        tail = self._graph_tail(
            atype_t,
            graph.n_node,
            device_coords,
            cells,
            fparam,
            aparam,
            charge_spin,
            spins,
            n_global=n_global,
        )
        return (*graph_inputs(graph, atype_t), *tail), nframes, natoms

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

    def _graph_tail(
        self,
        atype: torch.Tensor,
        counts: torch.Tensor,
        positions: torch.Tensor | None,
        cells: np.ndarray | None,
        fparam: np.ndarray | None,
        aparam: np.ndarray | None,
        charge_spin: np.ndarray | None,
        spins: np.ndarray | None,
        session: GraphSession | None = None,
        *,
        n_global: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        """Assemble the same model inputs for direct execution and CUDA replay."""
        canonical = self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND
        frames = counts.numel()
        moment = (
            None
            if spins is None
            else torch.from_numpy(np.ascontiguousarray(spins.reshape(-1, 3)))
        )
        fp = ap = None
        if not canonical:
            device = torch.device("cpu") if session is not None else self._device
            fp, ap = self._prepare_optional_lower_inputs(
                fparam, aparam, frames, len(atype) // frames, device
            )
            if ap is not None:
                ap = ap.flatten(0, 1)
        return self.graph_arguments(
            atype,
            counts,
            positions,
            cells,
            fp,
            ap,
            charge_spin,
            moment,
            session,
            n_global=n_global,
        )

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
        n_global: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, ...]:
        """Pack auxiliary inputs in the order required by the graph archive."""
        canonical = self.metadata["lower_input_kind"] == CANONICAL_LOWER_KIND
        frames = counts.numel()
        tail: list[torch.Tensor | None] = []
        if moments is not None:
            dtype = torch.float32 if canonical else torch.float64
            if session is not None:
                moments = session.upload("spin", moments, dtype=dtype)
            else:
                # Eager magnetic forces differentiate with respect to moments.
                moments = moments.to(
                    device=self._device, dtype=dtype, copy=moments.is_inference()
                ).contiguous()
            tail.append(moments)
        if not canonical:
            for name, value in (("fparam", fparam), ("aparam", aparam)):
                if value is not None:
                    value = (
                        session.upload(name, value)
                        if session is not None
                        else value.to(self._device)
                    )
                tail.append(value)
        condition = self._make_charge_spin_input(frames, charge_spin, session=session)
        if not canonical or condition is not None:
            tail.append(condition)
        topologies = self.metadata.get("topologies", ())
        if topologies:
            assert positions is not None
            tail.extend(
                self._long_range_inputs(
                    topologies,
                    positions.reshape(-1, 3),
                    cells.reshape(frames, 9) if cells is not None else None,
                    atype,
                    counts,
                    canonical,
                    self._edge_dtype,
                    self._device,
                )
            )
        if (
            not self.eager
            and self.metadata.get("has_message_passing")
            and (canonical or moments is not None)
        ):
            # The long-range topology already supplies the communicator.
            if not topologies:
                tail.append(self._border.communicator)
            tail.extend((self._border.send_nodes, self._border.swaps))
        if self.metadata.get("graph_reads_n_global"):
            tail.append(counts if n_global is None else n_global)
        return tuple(tail)

    def _long_range_inputs(
        self,
        topology_names: tuple[str, ...],
        coord: torch.Tensor,
        box_input: np.ndarray | None,
        atype: torch.Tensor,
        n_node: torch.Tensor,
        canonical: bool,
        edge_dtype: torch.dtype,
        device: "torch.device",
    ) -> tuple[torch.Tensor | None, ...]:
        """Build long-range inputs on complete periodic frames with physical sites only."""
        nframes = n_node.shape[0]
        if canonical:
            if PME_MESH not in topology_names:
                check_complete_frames(box_input)
            elif box_input is not None:
                check_periodic_cells(box_input)
            box_t = (
                torch.zeros(nframes, 9, dtype=torch.float64, device="cpu")
                if box_input is None
                else torch.as_tensor(
                    np.asarray(box_input, dtype=np.float64).reshape(nframes, 9)
                )
            )
            return (
                coord,
                torch.zeros(1, dtype=torch.int64, device="cpu"),
                box_t,
            )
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
        topologies = build_topologies(
            topology_names,
            torch.as_tensor(coord, dtype=edge_dtype, device=device),
            n_node,
            box_t,
            node_mask=atype >= 0,
            atype=atype,
            pair_excl=self._pair_excl,
            topology_params=self.metadata.get("topology_params"),
        )
        return flatten_topologies(topologies)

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
        from deepmd.pt_expt.utils.graph_builder import (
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
            from deepmd.dpmodel.utils.neighbor_graph import (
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
            from deepmd.pt_expt.utils.cell_graph_builder import (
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
            from deepmd.pt_expt.utils.vesin_graph_builder import (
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
        if method == "nv" and atom_types.size and pair_excl is None and not virtual:
            from deepmd.pt_expt.utils.ragged_nv_graph import (
                build_ragged_neighbor_graph_nv,
            )

            return build_ragged_neighbor_graph_nv(
                cc.reshape(-1, 3),
                aa.reshape(-1),
                aa.new_full((aa.shape[0],), aa.shape[1]),
                bb,
                self._rcut,
                None,
                with_csr=True,
            )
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

    @property
    def _edge_dtype(self) -> torch.dtype:
        return (
            torch.float32
            if self.metadata.get("lower_input_kind") == CANONICAL_LOWER_KIND
            or self.metadata.get("graph_edge_dtype") == "float32"
            else torch.float64
        )

    @cached_property
    def _pair_excl(self) -> "PairExcludeMask | None":
        """Model-level ``pair_exclude_types`` as a ``PairExcludeMask`` (or None).

        Graph and nlist feeders apply these exclusions at build time: their
        exported lowers consume pre-excluded inputs. PT ``edge_vec`` artifacts
        instead retain descriptor-owned exclusion inside the compiled math.
        Reads the excluded pairs from the loaded dpmodel (if any) or the
        ``pair_exclude_types`` field in ``metadata.json``, and returns a cached
        NumPy-backed mask.

        A numpy ``type_mask`` converts cleanly onto whichever namespace/device the
        builder's ``atype`` uses (dense/ase pass numpy; cell/vesin/nv pass torch).
        The dpmodel's own ``pair_excl`` is NOT reused: as a pt_expt module
        attribute its ``type_mask`` is a torch (possibly CUDA) buffer, which
        cannot convert to a numpy ``atype`` on the dense/ase build path.

        Returns
        -------
        PairExcludeMask | None
            The exclusion mask, or ``None`` when the model excludes no pairs.
        """
        from deepmd.dpmodel.utils.exclude_mask import (
            PairExcludeMask,
        )

        if self._model is not None:
            pe = self._model.atomic_model.pair_excl
            pet = pe.get_exclude_types() if pe is not None else []
        else:
            pet = self.metadata.get("pair_exclude_types", [])
        if not pet:
            return None
        return PairExcludeMask(len(self._type_map), [tuple(p) for p in pet])
