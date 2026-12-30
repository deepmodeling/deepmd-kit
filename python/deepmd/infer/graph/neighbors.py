# SPDX-License-Identifier: LGPL-3.0-or-later
"""Neighbor selection and graph construction for a bound prediction program."""

from __future__ import (
    annotations,
)

from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    GraphLayout,
    NeighborGraph,
    canonicalize_neighbor_graph,
    neighbor_graph_from_ijs,
    pack_molecules,
)
from deepmd.dpmodel.neighbor.graph.ase_builder import (
    ase_image_edges,
)
from deepmd.dpmodel.neighbor.graph.builder import (
    ImageEdges,
)
from deepmd.execution.geometry.batch import (
    BatchGraph,
    build_bounded_batch,
)
from deepmd.execution.neighbor.auto_neighbor_list import (
    make_neighbor_list,
)
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
    canonical_graph_from_neighbor_graph,
)
from deepmd.execution.neighbor.graph_builder import (
    build_neighbor_graph_for_method,
    build_ragged_neighbor_graph,
    resolve_graph_builder,
)
from deepmd.execution.neighbor.ranked import (
    build_ranked_graph,
)
from deepmd.execution.neighbor.vesin_search import (
    VesinNeighborSearch,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.infer.graph.frames import (
    frame_types,
)
from deepmd.infer.graph.verlet import (
    VerletCache,
)

if TYPE_CHECKING:
    import ase.neighborlist


class NeighborSearch:
    """Select a search policy and own its reusable geometry and image shifts."""

    def __init__(
        self,
        metadata: dict[str, Any],
        device: torch.device,
        *,
        ntypes: int,
        sort_neighbors: bool,
        neighbor_list: ase.neighborlist.NewPrimitiveNeighborList | None,
        nlist_backend: str,
        neighbor_graph_method: str,
        neighbor_skin: float,
    ) -> None:
        self.metadata = metadata
        self.device = device
        self._ntypes = ntypes
        self._rcut = float(metadata["rcut"])
        self._sort_neighbors = sort_neighbors
        self.neighbor_list = neighbor_list
        self._builders: dict[bool, str] = {}
        # A virtual spin site has a distinct neighbor type. The host-backed
        # mask serves NumPy and tensor builders independently of live weights.
        pairs = metadata.get("pair_exclude_types")
        self.pair_excl = None
        if pairs:
            width = 2 * ntypes if metadata.get("spin_scheme") == "deepspin" else ntypes
            self.pair_excl = PairExcludeMask(width, [tuple(pair) for pair in pairs])
        if metadata.get("spin_scheme") == "deepspin":
            self._virtual_scale = torch.as_tensor(
                metadata["virtual_scale"], dtype=torch.float64, device=device
            )

        if neighbor_graph_method != "auto" and metadata["bounded_neighbors"]:
            raise ValueError(
                f"neighbor_graph_method={neighbor_graph_method!r} only applies to "
                "full neighborhoods. Use nlist_backend to select the search "
                "for a bounded neighborhood."
            )

        # CUDA destination grouping belongs to the graph CSR construction.
        self._vesin_search = VesinNeighborSearch(
            skin=neighbor_skin, sorted=device.type != "cuda"
        )
        self._setup_neighbor_backend(nlist_backend)
        self.verlet: VerletCache | None = None
        if metadata["bounded_neighbors"]:
            return
        self._neighbor_graph_method = resolve_graph_builder(
            neighbor_graph_method, device
        )
        if not neighbor_skin or (
            metadata.get("canonical_requires_reciprocal") and self.pair_excl is not None
        ):
            return
        method = self.builder(1)
        if VerletCache.supports(method, device):
            self.verlet = VerletCache(
                self._rcut, neighbor_skin, device, self.pair_excl, method=method
            )
            # Independent batches require an exact search without a second skin.
            self._vesin_search = VesinNeighborSearch()

    def clear(self) -> None:
        """Release all search workspaces and candidate shells."""
        self._vesin_search.clear()
        if self.verlet is not None:
            self.verlet.clear()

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
            if self.metadata["is_spin"]:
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
            make_neighbor_list(nlist_backend, self.device, search=self._vesin_search)
            if not self.metadata["is_spin"] and not ase_provided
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
                None if field is None else torch.as_tensor(field, device=self.device)
                for field in edges
            )
        )

    def bounded_batch(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        spins: np.ndarray | None,
        *,
        positions: torch.Tensor | None = None,
        moments: torch.Tensor | None = None,
        grid: np.ndarray | None = None,
    ) -> BatchGraph:
        """Select the model's bounded neighborhood on the requested search backend."""
        nframes, natoms = coords.shape[:2]
        atom_types = frame_types(atom_types, nframes)
        types = torch.as_tensor(atom_types, dtype=torch.int64, device=self.device)
        molecular = self.metadata.get("graph_reads_coord")
        external = self.neighbor_list is not None
        if positions is None and (molecular or not external):
            positions = torch.as_tensor(coords, dtype=torch.float64, device=self.device)
        box = (
            self._vesin_search.upload_cells(cells, self.device)
            if molecular or not external
            else None
        )
        if grid is not None:
            dtype = self.ranked_coord_dtype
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
                grid=torch.as_tensor(grid, device=self.device, dtype=dtype),
                query_type=self._ntypes - 1,
                pair_excl=self.pair_excl,
                edge_dtype=self._ranked_edge_dtype,
            )
        molecules = None
        if molecular:
            molecules = BatchGraph(
                *pack_molecules(
                    positions.to(self.ranked_coord_dtype),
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
            from deepmd.execution.geometry.spin import (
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
                pair_excl=self.pair_excl,
                coord_dtype=self.ranked_coord_dtype,
                edge_dtype=self._ranked_edge_dtype,
                candidates=candidates,
            )
        graph = build_ranked_graph(
            positions,
            types,
            box,
            self._rcut,
            self.metadata["sel"],
            mixed_types=self.metadata["mixed_types"],
            pair_excl=self.pair_excl,
            edge_dtype=self._ranked_edge_dtype,
            coord_dtype=self.ranked_coord_dtype,
            neighbor_list=candidates if candidates is not None else self._nlist_builder,
            sort_neighbors=self._sort_neighbors,
        )
        if molecules is None:
            return BatchGraph(graph, types.reshape(-1), None)
        return molecules.bind_molecular_edges(graph, types)

    def full_graph(
        self,
        coords: np.ndarray,
        cells: np.ndarray | None,
        atom_types: np.ndarray,
        *,
        canonical: bool,
        with_source_csr: bool = True,
        device_coords: torch.Tensor | None = None,
    ) -> tuple[NeighborGraph | CanonicalGraph, torch.Tensor]:
        """Build the full neighborhood on the requested device and index layout."""
        nframes = coords.shape[0]
        natoms = atom_types.shape[-1]
        atom_types = frame_types(atom_types, nframes)
        atype_t = torch.as_tensor(atom_types, dtype=torch.int64, device=self.device)
        graph = self._build_eval_graph(
            coords.reshape(nframes, natoms, 3),
            atom_types,
            cells.reshape(nframes, 9) if cells is not None else None,
            canonical=canonical,
            with_source_csr=with_source_csr,
            device_types=atype_t,
            device_coords=device_coords,
        )
        atype_t = atype_t.reshape(-1)
        edge_dtype = self.edge_dtype
        if not isinstance(graph, CanonicalGraph):
            # CPU builders return NumPy arrays; device builders return tensors.
            # All graph fields cross the model-device boundary together.
            n_node = torch.as_tensor(
                graph.n_node, dtype=torch.int64, device=self.device
            )
            graph = NeighborGraph(
                n_node=n_node,
                n_local=n_node,
                edge_index=torch.as_tensor(
                    graph.edge_index, dtype=torch.int64, device=self.device
                ),
                edge_vec=torch.as_tensor(
                    graph.edge_vec, dtype=edge_dtype, device=self.device
                ),
                edge_mask=torch.as_tensor(
                    graph.edge_mask, dtype=torch.bool, device=self.device
                ),
                destination_order=torch.as_tensor(
                    graph.destination_order, device=self.device
                ),
                destination_row_ptr=torch.as_tensor(
                    graph.destination_row_ptr, dtype=torch.int64, device=self.device
                ),
                source_order=torch.as_tensor(graph.source_order, device=self.device),
                source_row_ptr=torch.as_tensor(
                    graph.source_row_ptr, dtype=torch.int64, device=self.device
                ),
                destination_sorted=bool(graph.destination_sorted),
            )
            if canonical:
                if not graph.destination_sorted:
                    graph = canonicalize_neighbor_graph(graph, nframes * natoms)
                graph = canonical_graph_from_neighbor_graph(graph)
        return graph, atype_t

    def builder(self, frames: int) -> str:
        """Resolve the device policy once for single frames and once for batches."""
        if self._neighbor_graph_method != "auto":
            return self._neighbor_graph_method
        single = frames == 1
        if single not in self._builders:
            self._builders[single] = resolve_graph_builder(
                "auto", self.device, nf=frames
            )
        return self._builders[single]

    def _build_eval_graph(
        self,
        coord_input: np.ndarray,
        atom_types: np.ndarray,
        box_input: np.ndarray | None,
        *,
        canonical: bool = False,
        with_source_csr: bool = True,
        device_types: torch.Tensor | None = None,
        device_coords: torch.Tensor | None = None,
    ) -> NeighborGraph | CanonicalGraph:
        """Build a destination-major graph with the requested input ABI."""
        coord_input = np.ascontiguousarray(coord_input)
        if box_input is not None:
            box_input = np.ascontiguousarray(box_input)
        method = self.builder(len(coord_input))
        pair_excl = self.pair_excl
        if not atom_types.size and not canonical:
            # A generic graph has no valid endpoint for a masked storage
            # slot when the entire batch has zero nodes.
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

        target = torch.device("cpu") if method == "cell" else self.device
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
                edge_dtype=self.edge_dtype,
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
            coords = cc.reshape(-1, 3)
            types = aa.reshape(-1)
            counts = aa.new_full((aa.shape[0],), aa.shape[1])
            if not canonical:
                return build_ragged_neighbor_graph(
                    "nv", coords, types, counts, bb, self._rcut, None, with_csr=True
                )
            from deepmd.execution.neighbor.ragged_nv_graph import (
                build_canonical_graph_nv,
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
    def ranked_coord_dtype(self) -> torch.dtype:
        """Preserve the precision used between the search and the descriptor."""
        return env.PRECISION_DICT[self.metadata["graph_coord_dtype"]]

    @cached_property
    def _ranked_edge_dtype(self) -> torch.dtype | None:
        """Mixed consumers subtract original images in each child's precision."""
        if (
            self.metadata["graph_reads_sources"]
            and self.edge_dtype == self.ranked_coord_dtype
        ):
            return None
        return self.edge_dtype

    @cached_property
    def edge_dtype(self) -> torch.dtype:
        """Use the program's endpoint precision, including mixed input models."""
        return env.PRECISION_DICT[self.metadata["graph_edge_dtype"]]
