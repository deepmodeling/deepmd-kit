# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    NoReturn,
)

import array_api_compat
import numpy as np

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    Array,
    to_numpy_array,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_sqrt,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    segment_sum,
)
from deepmd.dpmodel.nn.module import (
    set_buffer,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    scalar_energy_output_def,
)
from deepmd.dpmodel.pair_tab import (
    PairTab,
)
from deepmd.dpmodel.precision import (
    coordinate_dtype,
)

from .base_atomic_model import (
    BaseAtomicModel,
)


def pair_distances(displacements: Array) -> Array:
    """Return pair distances with zero derivative at coincident endpoints."""
    xp = array_api_compat.array_namespace(displacements)
    return safe_for_sqrt(xp.sum(displacements**2, axis=-1))


def neighbor_distances(coords: Array, nlist: Array) -> Array:
    """Gather distances for nonnegative indices into the extended coordinates."""
    xp = array_api_compat.array_namespace(coords, nlist)
    frame = xp.arange(
        nlist.shape[0], dtype=xp.int64, device=array_api_compat.device(nlist)
    )
    neighbor = coords[frame[:, None, None], nlist]
    center = xp_take_first_n(coords, 1, nlist.shape[1])
    return pair_distances(center[:, :, None, :] - neighbor)


@BaseAtomicModel.register("pairtab")
class PairTabAtomicModel(BaseAtomicModel):
    r"""Pairwise tabulation energy model.

    In a linear model, the table columns follow the type order of the pair
    submodel. Check that the interpolated potential vanishes smoothly at the
    cutoff.

    The pairwise energy is computed by table lookup and interpolation:

    .. math::
        E^i = \frac{1}{2} \sum_{j \in \mathcal{N}(i)} E_{t_i, t_j}(r_{ij}),

    where :math:`E_{t_i, t_j}(r)` is the tabulated pairwise energy between atom types
    :math:`t_i` and :math:`t_j` at distance :math:`r`, obtained via cubic spline
    interpolation from the table data. The factor of :math:`\frac{1}{2}` avoids
    double-counting of pairwise interactions.

    Parameters
    ----------
    tab_file : str or tuple of numpy.ndarray
        Tabulation filename or the saved grid metadata and spline coefficients.
    rcut : float
        The cutoff radius.
    sel : int or list[int]
        Maximum number of neighbors per center.
    type_map : list[str]
        Element names in table order.
    """

    tab_info: Array
    tab_data: Array

    def __init__(
        self,
        tab_file: str | tuple[np.ndarray, np.ndarray],
        rcut: float,
        sel: int | list[int],
        type_map: list[str],
        rcond: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(type_map, rcond=rcond, **kwargs)
        super().init_out_stat()
        self.rcut = rcut
        if isinstance(tab_file, tuple):
            info, data = tab_file
        else:
            info, data = PairTab(tab_file, rcut=rcut).get()
        grid = PairTab.coefficient_grid(info, data)
        if grid.shape[0] != self.get_ntypes():
            raise ValueError(
                f"The pair table contains {grid.shape[0]} types, "
                f"but type_map specifies {self.get_ntypes()}."
            )
        set_buffer(self, "tab_info", info)
        set_buffer(self, "tab_data", grid)

        if isinstance(sel, int):
            self.sel = sel
        elif isinstance(sel, list):
            self.sel = sum(sel)
        else:
            raise TypeError("sel must be int or list[int]")

    def fitting_output_def(self) -> FittingOutputDef:
        return scalar_energy_output_def()

    def get_rcut(self) -> float:
        return self.rcut

    def get_sel(self) -> list[int]:
        return [self.sel]

    def set_case_embd(self, case_idx: int) -> NoReturn:
        raise NotImplementedError("Pair tables do not use case embeddings.")

    def mixed_types(self) -> bool:
        """All neighbor types share one capacity."""
        return True

    def supports_ranked_neighbors(self) -> bool:
        """Evaluate the selected mixed neighborhood of each center."""
        return True

    def has_message_passing(self) -> bool:
        """Returns whether the atomic model has message passing."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Pair energies are independent of the selected neighbors' order."""
        return False

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """The composition maps its type IDs to the fixed table columns."""
        missing = sorted(set(type_map).difference(self.type_map))
        if missing:
            raise ValueError(f"Pair table {self.type_map} does not contain {missing}.")

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Require the original element order of the pair table."""
        if type_map != self.type_map:
            raise ValueError(
                f"Pair tables require their original type_map {self.type_map}, "
                f"got {type_map}. Provide a matching table for the requested types."
            )

    def serialize(self) -> dict:
        tab = PairTab.from_coefficients(
            to_numpy_array(self.tab_info), to_numpy_array(self.tab_data), self.rcut
        )
        dd = super().serialize()
        dd.update(
            {
                "@class": "Model",
                "type": "pairtab",
                "@version": 2,
                "tab": tab.serialize(),
                "rcut": self.rcut,
                "sel": self.sel,
            }
        )
        return dd

    @classmethod
    def deserialize(cls, data: dict) -> "PairTabAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 2)
        data.pop("@class")
        data.pop("type")
        data["tab_file"] = PairTab.record_coefficients(data.pop("tab"))
        return super().deserialize(data)

    def forward_atomic(
        self,
        extended_coord: Array,
        extended_atype: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> dict[str, Array]:
        xp = array_api_compat.array_namespace(extended_coord, extended_atype, nlist)
        nframes, nloc, _ = nlist.shape
        extended_coord = xp.reshape(extended_coord, (nframes, -1, 3))
        valid = nlist >= 0
        neighbors = xp.where(valid, nlist, xp.zeros_like(nlist))
        frame = xp.arange(
            nframes, dtype=xp.int64, device=array_api_compat.device(nlist)
        )
        energy = self._pair_energies(
            xp_take_first_n(extended_atype, 1, nloc)[:, :, None],
            extended_atype[frame[:, None, None], neighbors],
            neighbor_distances(extended_coord, neighbors),
            valid,
        )
        return {"energy": 0.5 * xp.sum(energy, axis=-1, keepdims=True)}

    def forward_atomic_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        fparam: Array | None = None,
        aparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict | None = None,
        topologies: dict[str, Any] | None = None,
        node_mask: Array | None = None,
    ) -> dict[str, Array]:
        """Sum directed pair half-energies at their centers on the flat node axis."""
        self.check_graph_selection(graph)
        src, dst = graph.edge_index[0], graph.edge_index[1]
        energy = self._pair_energies(
            xp_take_rows(atype, dst),
            xp_take_rows(atype, src),
            pair_distances(graph.edge_vec),
            graph.edge_mask,
        )
        return {"energy": 0.5 * segment_sum(energy[:, None], dst, atype.shape[0])}

    def _pair_energies(
        self, i_type: Array, j_type: Array, rr: Array, valid: Array
    ) -> Array:
        """Interpolate the cubic spline on each valid directed pair.

        The type indices broadcast to the shape of the distances. Each pair
        gathers only the four coefficients of its interval. An extrapolated
        table can end before the cutoff, beyond which the energy is zero.
        """
        xp = array_api_compat.array_namespace(rr)
        rmin, step = self.tab_info[0], self.tab_info[1]
        nspline = self.tab_data.shape[2]
        # A reconstructed terminal knot can round below the cutoff. Only
        # a shorter grid limits the domain of the last polynomial.
        end = rmin + nspline * step
        eps = xp.finfo(coordinate_dtype(xp, step.dtype)).eps
        covers_cutoff = end >= self.rcut * (1 - 4 * eps)
        valid = valid & (rr < self.rcut) & (covers_cutoff | (rr < end))
        grid = (rr - rmin) * (1.0 / step)
        # The last interior distance can round to the terminal grid index.
        # Evaluate its local coordinate in the last available interval.
        index = xp.clip(xp.astype(grid, xp.int64), None, nspline - 1)
        u = grid - xp.astype(index, grid.dtype)
        coef = self.tab_data[i_type, j_type, xp.clip(index, 0, None)]
        a3, a2, a1, a0 = coef[..., 0], coef[..., 1], coef[..., 2], coef[..., 3]
        energy = ((a3 * u + a2) * u + a1) * u + a0
        return xp.where(valid, energy, xp.zeros_like(energy))

    def get_dim_fparam(self) -> int:
        return 0

    def get_dim_aparam(self) -> int:
        return 0

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """The potential already uses tabulated coefficients."""

    def compression_needs_min_nbor_dist(self) -> bool:
        """The pair table supplies its own domain."""
        return False
