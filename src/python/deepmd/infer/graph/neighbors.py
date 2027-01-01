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

from deepmd.dpmodel.atomic_model.geometry import (
    BoundedGeometry,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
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
from deepmd.execution.neighbor.canonical_graph import (
    CanonicalGraph,
)
from deepmd.execution.neighbor.graph_builder import (
    build_inference_graph,
    canonical_graph_for_inference,
    guarantees_reciprocal_edges,
    inference_search_device,
    resolve_graph_builder,
)
from deepmd.execution.neighbor.ranked import (
    make_neighbor_list,
    validate_nlist_backend,
)
from deepmd.execution.neighbor.vesin.search import (
    VesinNeighborSearch,
)
from deepmd.execution.runtime import (
    env,
    torch,
)
from deepmd.execution.runtime.tensor import (
    host_tensor,
)
from deepmd.infer.frames import (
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
            self.pair_excl = PairExclusions(width, [tuple(pair) for pair in pairs])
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
        if not neighbor_skin:
            return
        method = self.builder(1)
        if metadata.get(
            "canonical_requires_reciprocal"
        ) and not guarantees_reciprocal_edges(method, self.pair_excl):
            return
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
        validate_nlist_backend(nlist_backend)
        if not self.metadata["bounded_neighbors"]:
            if nlist_backend != "auto":
                raise ValueError(
                    f"nlist_backend={nlist_backend!r} only applies to "
                    "bounded neighborhoods. Use neighbor_graph_method to "
                    "select the full-neighborhood graph builder."
                )
            self._nlist_builder = None
            return
        if self.metadata["has_grid"] or "graph_selection_limit" not in self.metadata:
            if nlist_backend not in ("auto", "native"):
                if not self.metadata["has_grid"]:
                    raise ValueError(
                        f"nlist_backend={nlist_backend!r} requires local neighbor rows. "
                        "Omit nlist_backend for a complete molecule."
                    )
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
                    f"Spin models do not support nlist_backend={nlist_backend!r}. "
                    "Use 'native' or 'auto'."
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
                None if field is None else host_tensor(field, device=self.device)
                for field in edges
            )
        )

    @cached_property
    def _bounded_geometry(self) -> BoundedGeometry:
        """Read bounded neighborhood facts directly from deployment metadata."""
        meta = self.metadata
        return BoundedGeometry(
            rcut=self._rcut,
            sel=tuple(int(n) for n in meta["sel"]),
            mixed_types=bool(meta["mixed_types"]),
            pair_excl=self.pair_excl,
            sort_neighbors=self._sort_neighbors,
            complete_frames=bool(meta.get("graph_reads_coord")),
            has_local_edges="graph_selection_limit" in meta,
            min_frame_size=int(meta.get("min_frame_size", 0)),
            max_frame_size=meta.get("max_frame_size"),
            query_type=self._ntypes - 1 if meta.get("has_grid") else None,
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
        atom_types = frame_types(np.asarray(atom_types, dtype=np.int64), nframes)
        types = host_tensor(atom_types, device=self.device)
        spec = self._bounded_geometry
        molecular = spec.complete_frames
        external = self.neighbor_list is not None
        wrap_centers = self.metadata.get("virtual_site_wrap", False)
        if positions is None and (molecular or not external):
            positions = host_tensor(coords, dtype=torch.float64, device=self.device)
        box = (
            self._vesin_search.upload_cells(cells, self.device)
            if molecular or not external or wrap_centers
            else None
        )
        candidates = None
        if external and not molecular:
            candidates = self._ase_edges(coords, cells, atom_types, spins)
            positions = candidates.centers.reshape(nframes, natoms, 3)
        if self.metadata.get("spin_scheme") == "deepspin":
            from deepmd.execution.geometry.spin import (
                build_site_graph,
            )

            assert positions is not None
            return build_site_graph(
                positions,
                types,
                moments.reshape(nframes, natoms, 3),
                box.reshape(nframes, 9) if box is not None else None,
                virtual_scale=self._virtual_scale,
                wrap_centers=wrap_centers,
                rcut=self._rcut,
                limit=self.metadata["graph_selection_limit"],
                pair_excl=self.pair_excl,
                coord_dtype=self.ranked_coord_dtype,
                edge_dtype=self._ranked_edge_dtype,
                candidates=candidates,
            )

        assert positions is not None

        def prepare_local() -> tuple[torch.Tensor, float, Any]:
            local_positions = positions
            radius = self._rcut
            if external:
                edges = self._ase_edges(coords, None, atom_types, spins)
                return edges.centers.reshape(nframes, natoms, 3), radius, edges
            if self._nlist_builder is not None:
                # A molecular cutoff can be nominal. The next whole angstrom
                # above every frame diagonal covers all real pairs even with
                # strict search cutoffs, without oversized spatial stencils.
                points = np.asarray(coords, dtype=np.float64)
                real = atom_types[:, :, None] >= 0
                lo = points.min(axis=1, where=real, initial=np.inf)
                hi = points.max(axis=1, where=real, initial=-np.inf)
                diameter = np.linalg.norm(hi - lo, axis=1).max(initial=0.0)
                radius = min(radius, float(np.floor(diameter) + 1))
            return local_positions, radius, self._nlist_builder

        grid_tensor = (
            host_tensor(grid, device=self.device, dtype=self.ranked_coord_dtype)
            if grid is not None
            else None
        )
        return build_bounded_batch(
            spec,
            positions,
            types,
            box,
            coord_dtype=self.ranked_coord_dtype,
            edge_dtype=self._ranked_edge_dtype,
            grid=grid_tensor,
            method="dense",
            neighbor_list=candidates if candidates is not None else self._nlist_builder,
            prepare_local=prepare_local if molecular else None,
            identity_index=False,
        )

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
        atom_types = frame_types(np.asarray(atom_types, dtype=np.int64), nframes)
        atype_t = host_tensor(atom_types, device=self.device)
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
                    graph.edge_vec, dtype=self.edge_dtype, device=self.device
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
                graph = canonical_graph_for_inference(
                    graph,
                    self.builder(nframes),
                    nframes * natoms,
                    pair_excl=self.pair_excl,
                    requires_reciprocal=self.metadata.get(
                        "canonical_requires_reciprocal", False
                    ),
                )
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
        method = self.builder(len(coord_input))
        target = inference_search_device(method, self.device)
        if target is not None:
            coord = device_coords
            if coord is None or coord.device != target:
                coord = host_tensor(coord_input, dtype=torch.float64, device=target)
            types = device_types
            if types is None or types.device != target:
                types = host_tensor(atom_types, dtype=torch.int64, device=target)
            if method == "vesin":
                box = self._vesin_search.upload_cells(box_input, target)
            elif box_input is not None:
                box = host_tensor(box_input, dtype=torch.float64, device=target)
            else:
                box = None
        else:
            # Host and device searches form image displacements in double
            # precision. Subtracting unsigned coordinates can wrap an edge.
            coord = np.ascontiguousarray(coord_input, dtype=np.float64)
            types = atom_types
            box = (
                None
                if box_input is None
                else np.ascontiguousarray(box_input, dtype=np.float64)
            )
        return build_inference_graph(
            method,
            coord,
            types,
            box,
            self._rcut,
            self.pair_excl,
            automatic=self._neighbor_graph_method == "auto",
            canonical=canonical,
            with_source_csr=with_source_csr,
            edge_dtype=self.edge_dtype,
            has_padding=target is not None and bool((atom_types < 0).any()),
            search=self._vesin_search,
        )

    @cached_property
    def ranked_coord_dtype(self) -> torch.dtype:
        """Preserve the precision used between the search and the descriptor."""
        return env.PRECISION_DICT[self.metadata["graph_coord_dtype"]]

    @cached_property
    def _ranked_edge_dtype(self) -> torch.dtype | None:
        """Mixed consumers subtract original images in each child's precision."""
        if (
            self._bounded_geometry.has_local_edges
            and self.metadata["graph_reads_sources"]
            and self.edge_dtype == self.ranked_coord_dtype
        ):
            return None
        return self.edge_dtype

    @cached_property
    def edge_dtype(self) -> torch.dtype:
        """Use the program's endpoint precision, including mixed input models."""
        return env.PRECISION_DICT[self.metadata["graph_edge_dtype"]]
