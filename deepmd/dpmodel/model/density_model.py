# SPDX-License-Identifier: LGPL-3.0-or-later
"""Electron density at Cartesian query points."""

import logging
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

from deepmd.config.presets import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.fitting.density import (
    DensityFittingNet,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)
from deepmd.dpmodel.model.make_model import (
    grid_input_coordinates,
)
from deepmd.dpmodel.neighbor.graph import (
    prepare_grid,
)
from deepmd.dpmodel.neighbor.neighbor_list import (
    NeighborList,
)
from deepmd.utils.path import (
    DPPath,
)

from .dp_model import (
    DPModel,
)

log = logging.getLogger(__name__)


class DensityModelBase:
    """Shared grid geometry for prediction and descriptor statistics."""

    output_kind = "density"
    fitting_type = DensityFittingNet
    embedding_enabled = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        type_map = self.get_type_map()
        if len(type_map) < 2 or type_map[-1] in PERIODIC_TABLE:
            raise ValueError(
                "type_map must contain source atoms followed by a reserved grid type "
                'such as "X", distinct from the real elements.'
            )
        if (
            self.atomic_model.requires_complete_frames()
            or self.atomic_model.requires_full_neighbor_list()
        ):
            raise ValueError("Grid density requires a bounded local descriptor.")
        if self.get_descriptor().get_env_protection() <= 0.0:
            raise ValueError(
                "Grid density requires a positive env_protection for query points "
                "that coincide with atoms."
            )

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
        stat_file_path: DPPath | None = None,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute descriptor statistics for real atoms and query centers."""
        from deepmd.dpmodel.stats.output import (
            get_redu_stat_scanner,
        )
        from deepmd.dpmodel.stats.samples import (
            map_stat_sampler,
        )

        sampler = map_stat_sampler(sampled_func, self._grid_sample)
        sampler.query_type = self.get_ntypes() - 1
        sampler.redu_stat_scanner = get_redu_stat_scanner(sampled_func)
        super().compute_or_load_stat(
            sampler,
            stat_file_path,
            preset_observed_type=preset_observed_type,
        )

    def call(
        self,
        coord: Array,
        atype: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        neighbor_list: NeighborList | None = None,
        *,
        grid: Array,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Evaluate density on a grid with shape (nframes, ngrid, 3)."""
        if grid is None:
            raise ValueError("Grid density requires grid coordinates for each frame.")
        if neighbor_list is not None or aparam is not None:
            raise ValueError("Grid queries do not accept neighbor_list or aparam.")
        result = self.call_common(
            coord,
            atype,
            box,
            fparam=fparam,
            charge_spin=charge_spin,
            request=request,
            grid=grid,
        )
        return self._translate_eager_call(result, atype, request=request)


@BaseModel.register("density")
class DensityModel(DensityModelBase, DPModel):
    """Predict one scalar per grid point using only real atoms as neighbors."""
