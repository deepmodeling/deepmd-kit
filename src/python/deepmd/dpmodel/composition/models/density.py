# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electron density at Cartesian query points."""

import logging
from collections.abc import (
    Callable,
)
from typing import (
    Any,
    ClassVar,
)

from deepmd.atomistic.elements import (
    PERIODIC_TABLE,
)
from deepmd.atomistic.frames import (
    AtomicFrames,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)
from deepmd.dpmodel.composition.evaluation.atomic import (
    _condition,
)
from deepmd.dpmodel.composition.evaluation.computation import (
    DirectValues,
    Neighborhood,
)
from deepmd.dpmodel.fitting.heads.density import (
    DensityFittingNet,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.neighborhood import (
    CandidateSearch,
    build_batch_graph,
    grid_input_coordinates,
    restore_model_output,
)
from deepmd.dpmodel.neighbor.local.sites import (
    prepare_grid,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    Array,
)

log = logging.getLogger(__name__)


class DensityModelBase:
    """Shared grid geometry for prediction and descriptor statistics."""

    output_kind = "density"
    fitting_type = DensityFittingNet
    embedding_enabled = False
    allows_full_neighbors = False
    independent_points = True
    feature_specs: ClassVar[dict[str, QuantitySpec]] = {}

    def _define_outputs(self) -> None:
        self.output_specs = {"density": QuantitySpec(("point",))}
        self.reference_columns = {"density": "density"}
        self.responses = {}

    @property
    def input_specs(self) -> dict[str, QuantitySpec]:
        return {**super().input_specs, "grid": QuantitySpec(("point", "xyz"), "Å")}

    def _select_neighborhood(self) -> Neighborhood:
        """Append independent query centers without adding new neighbor sources."""
        atomic = self.atomic_model
        query_type = self.get_ntypes() - 1

        def neighborhood(
            frames: AtomicFrames, *, candidates: CandidateSearch | None = None
        ) -> tuple[NeighborGraph, Array, Array]:
            grid = _condition(frames, "grid")
            if grid is None:
                raise ValueError(
                    "Grid density requires grid coordinates for each frame."
                )
            if frames.point_offsets is not None:
                raise ValueError("The selected neighborhood requires padded grids")
            coord, atype = prepare_grid(
                frames.positions, frames.atom_types, grid, query_type
            )
            return build_batch_graph(
                atomic,
                coord,
                atype,
                frames.cell if frames.pbc else None,
                candidates=candidates,
                n_sources=frames.atom_types.shape[1],
            )

        return neighborhood

    def _reduce_outputs(
        self,
        outputs: tuple[str, ...],
        site: dict[str, Array],
        counts: Array,
        index: Array,
        frames: AtomicFrames,
        values: DirectValues,
    ) -> None:
        """Return one scalar and validity flag per point in the supplied order."""
        grid = frames.conditions["grid"].values
        restored = restore_model_output(
            site,
            self.atomic_output_def(),
            index,
            *frames.atom_types.shape,
            grid=grid,
        )
        values.outputs["density"] = restored["density"][..., 0]
        values.output_validity["density"] = restored["mask"] != 0

    @staticmethod
    def _validate_grid_type(type_map: list[str]) -> None:
        """Keep the final type reserved for grid queries."""
        if (
            len(type_map) < 2
            or type_map[-1] in PERIODIC_TABLE
            or type_map[-1] in type_map[:-1]
        ):
            raise ValueError(
                "type_map must contain source atoms followed by a reserved grid type "
                'such as "X", distinct from the real elements.'
            )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._validate_grid_type(self.get_type_map())
        if self.atomic_model.requires_complete_frames():
            raise ValueError("Grid density requires a bounded local descriptor.")
        if self.get_descriptor().get_env_protection() <= 0.0:
            raise ValueError(
                "Grid density requires a positive env_protection for query points "
                "that coincide with atoms."
            )
        # Only the ranked graph distinguishes source atoms from query centers.
        self.get_descriptor().select_ranked_neighbors()

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Reorder source elements without moving the learned query row."""
        self._validate_grid_type(type_map)
        query = self.get_type_map()[-1]
        if type_map[-1] != query:
            raise ValueError(f"The reserved grid type {query!r} must remain last.")
        super().change_type_map(type_map, model_with_new_type_stat)

    def has_grid(self) -> bool:
        """Return whether the model evaluates a supplied grid."""
        return True

    def _grid_sample(self, sample: dict) -> dict:
        """Use the same directed neighborhoods for statistics and prediction."""
        if sample.get("grid") is None:
            log.warning("No grid data in the sample. Only atoms contribute statistics.")
            return sample
        coord, box, grid = grid_input_coordinates(
            sample["coord"], sample.get("box"), sample["grid"]
        )
        coord, atype = prepare_grid(coord, sample["atype"], grid, self.get_ntypes() - 1)
        return {
            **sample,
            "coord": coord,
            "atype": atype,
            "box": box,
            "n_sources": sample["atype"].shape[1],
        }

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: StatCache | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute descriptor statistics for real atoms and query centers."""
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

        sampler = map_stat_sampler(
            sampled_func, self._grid_sample, query_type=self.get_ntypes() - 1
        )
        super().compute_or_load_stat(
            sampler,
            stat_file_path,
            preset_observed_type=preset_observed_type,
        )
