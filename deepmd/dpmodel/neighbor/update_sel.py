# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import logging
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.neighbor.neighbor_stat import (
    NeighborStat,
)

if TYPE_CHECKING:
    import numpy as np

    from deepmd.data.system import (
        DeepmdDataSystem,
    )

log = logging.getLogger(__name__)


class UpdateSel:
    """Resolve a descriptor's neighbor limits from training data."""

    neighbor_stat = NeighborStat

    def update_one_sel(
        self,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        rcut: float,
        sel: int | list[int] | str,
        mixed_type: bool = False,
    ) -> tuple[float, list[int]]:
        min_nbor_dist, counts = self.get_nbor_stat(
            train_data,
            type_map,
            rcut,
            mixed_type=mixed_type,
        )
        if isinstance(sel, int):
            sel = [sel]
        if self.parse_auto_sel(sel):
            ratio = self.parse_auto_sel_ratio(sel)
            sel = [self.wrap_up_4(count * ratio) for count in counts]
        else:
            for ii, (tt, dd) in enumerate(zip(counts, sel, strict=False)):
                if dd and tt > dd:
                    # we may skip warning for sel=0, where the user is likely
                    # to exclude such type in the descriptor
                    log.warning(
                        f"sel of type {ii} is not enough! The expected value is "
                        f"not less than {tt}, but you set it to {dd}. The accuracy"
                        " of your model may get worse."
                    )
        return min_nbor_dist, sel

    def parse_auto_sel(self, sel: Any) -> bool:
        return isinstance(sel, str) and sel.partition(":")[0] == "auto"

    def parse_auto_sel_ratio(self, sel: Any) -> float:
        if not self.parse_auto_sel(sel):
            raise RuntimeError(f"invalid auto sel format {sel}")
        words = sel.split(":")
        if len(words) > 2:
            raise RuntimeError(f"invalid auto sel format {sel}")
        return 1.1 if len(words) == 1 else float(words[1])

    def wrap_up_4(self, xx: float) -> int:
        return 4 * ((int(xx) + 3) // 4)

    def get_nbor_stat(
        self,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        rcut: float,
        mixed_type: bool = False,
    ) -> tuple[float, np.ndarray]:
        """Get the neighbor statistics of the data.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            The training data.
        type_map : Optional[list[str]]
            The type map.
        rcut : float
            The cutoff radius.
        mixed_type : bool, optional
            Whether to mix the types.

        Returns
        -------
        min_nbor_dist : float
            The minimum neighbor distance.
        max_nbor_size : np.ndarray
            The maximum neighbor size.
        """
        train_data.get_batch()
        map_ntypes = 0 if type_map is None else len(type_map)
        ntypes = max(map_ntypes, train_data.get_ntypes())
        neistat = self.neighbor_stat(ntypes, rcut, mixed_type=mixed_type)
        return neistat.get_stat(train_data)

    def get_min_nbor_dist(
        self,
        train_data: DeepmdDataSystem,
    ) -> float:
        min_nbor_dist, _ = self.get_nbor_stat(
            train_data,
            None,  # type_map doesn't affect min_nbor_dist
            1e-6,  # we don't need the max_nbor_size
            mixed_type=True,  # mixed_types doesn't affect min_nbor_dist
        )
        return min_nbor_dist
