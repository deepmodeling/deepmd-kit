# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
    NoReturn,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    Array,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_sqrt,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    segment_sum,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.pair_tab import (
    PairTab,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .base_atomic_model import (
    BaseAtomicModel,
)


def pair_distances(displacements: Array) -> Array:
    """Return pair distances with zero derivative at coincident endpoints."""
    xp = array_api_compat.array_namespace(displacements)
    return safe_for_sqrt(xp.sum(displacements**2, axis=-1))


@BaseAtomicModel.register("pairtab")
class PairTabAtomicModel(BaseAtomicModel):
    r"""Pairwise tabulation energy model.

    This model can be used to tabulate the pairwise energy between atoms for either
    short-range or long-range interactions, such as D3, LJ, ZBL, etc. It should not
    be used alone, but rather as one submodel of a linear (sum) model, such as
    DP+D3.

    Do not put the model on the first model of a linear model, since the linear
    model fetches the type map from the first model.

    At this moment, the model does not smooth the energy at the cutoff radius, so
    one needs to make sure the energy has been smoothed to zero.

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
        The maxmum number of atoms in the cut-off radius.
    type_map : list[str]
        Mapping atom type to the name (str) of the type.
        For example `type_map[1]` gives the name of the type 1.
    """

    uses_neighbor_slots = True
    tab_info: Array
    tab_data: Array

    def __init__(
        self,
        tab_file: str | tuple[np.ndarray, np.ndarray] | None,
        rcut: float,
        sel: int | list[int],
        type_map: list[str],
        rcond: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(type_map, rcond=rcond, **kwargs)
        super().init_out_stat()
        self.rcut = rcut
        self.ntypes = len(type_map)
        if isinstance(tab_file, tuple):
            info, data = tab_file
        else:
            info, data = PairTab(tab_file, rcut=rcut).get()
        if info is not None:
            if info.shape != (4,) or not np.all(np.isfinite(info)) or info[1] <= 0:
                raise ValueError("Expected a finite pair grid with a positive step.")
            nspline, ntypes = info[-2:].astype(int)
            if ntypes != self.ntypes:
                raise ValueError(
                    "The `type_map` provided does not match the number of columns in the table."
                )
            if nspline < 1 or data.size != ntypes * ntypes * nspline * 4:
                raise ValueError(
                    f"Expected four coefficients for each of {nspline} intervals "
                    f"and {ntypes} x {ntypes} pairs, got shape {data.shape}."
                )
            data = data.reshape(ntypes, ntypes, nspline, 4)
        set_buffer(self, "tab_info", info)
        set_buffer(self, "tab_data", data)

        if isinstance(sel, int):
            self.sel = sel
        elif isinstance(sel, list):
            self.sel = sum(sel)
        else:
            raise TypeError("sel must be int or list[int]")

    def fitting_output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    name="energy",
                    shape=[1],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                )
            ]
        )

    def get_rcut(self) -> float:
        return self.rcut

    def get_type_map(self) -> list[str]:
        return self.type_map

    def get_sel(self) -> list[int]:
        return [self.sel]

    def set_case_embd(self, case_idx: int) -> NoReturn:
        """
        Set the case embedding of this atomic model by the given case_idx,
        typically concatenated with the output of the descriptor and fed into the fitting net.
        """
        raise NotImplementedError(
            "Case identification not supported for PairTabAtomicModel!"
        )

    def get_nsel(self) -> int:
        return self.sel

    def mixed_types(self) -> bool:
        """If true, the model
        1. assumes total number of atoms aligned across frames;
        2. uses a neighbor list that does not distinguish different atomic types.

        If false, the model
        1. assumes total number of atoms of each atom type aligned across frames;
        2. uses a neighbor list that distinguishes different atomic types.

        """
        # to match DPA1 and DPA2.
        return True

    def supports_ranked_graph(self) -> bool:
        """Evaluate the selected mixed neighborhood of each center."""
        return True

    def ranked_edge_precision(self) -> None:
        """Compute separations at the precision of the input coordinates."""
        return None

    def has_message_passing(self) -> bool:
        """Returns whether the atomic model has message passing."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Pair energies are independent of the selected neighbors' order."""
        return False

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        assert type_map == self.type_map, (
            "PairTabAtomicModel does not support changing type map now. "
            "This feature is currently not implemented because it would require additional work to change the tab file. "
            "We may consider adding this support in the future if there is a clear demand for it."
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
                "type_map": self.type_map,
            }
        )
        return dd

    @classmethod
    def deserialize(cls, data: dict) -> "PairTabAtomicModel":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 2, 2)
        data.pop("@class")
        data.pop("type")
        data["tab_file"] = PairTab.deserialize(data.pop("tab")).get()
        return super().deserialize(data)

    def compute_or_load_stat(
        self,
        sampled_func: Callable[[], list[dict]],
        stat_file_path: DPPath | None = None,
        compute_or_load_out_stat: bool = True,
        preset_observed_type: list[str] | None = None,
    ) -> None:
        """Compute or load the statistics parameters of the model.

        PairTabAtomicModel has no descriptor or fitting net input stats,
        so this only computes output stats (energy bias) when requested.

        Parameters
        ----------
        sampled_func
            The lazy sampled function to get data frames from different data systems.
        stat_file_path
            The path to the stat file.
        compute_or_load_out_stat : bool
            Whether to compute the output statistics.
        """
        observed_stat_path = stat_file_path
        if stat_file_path is not None and self.type_map is not None:
            observed_stat_path = stat_file_path / " ".join(self.type_map)
        data_types = self._collect_and_set_observed_type(
            sampled_func if callable(sampled_func) else lambda: sampled_func,
            observed_stat_path,
            preset_observed_type,
            compute_or_load_out_stat,
        )
        if compute_or_load_out_stat:
            wrapped_sampler = self._make_wrapped_sampler(sampled_func)
            self.compute_or_load_out_stat(
                wrapped_sampler, stat_file_path, data_types=data_types
            )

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
            self._get_pairwise_dist(extended_coord, neighbors),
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
        valid = valid & (rr < self.rcut) & (rr < rmin + nspline * step)
        grid = (rr - rmin) * (1.0 / step)
        index = xp.astype(grid, xp.int64)
        u = grid - xp.astype(index, grid.dtype)
        coef = self.tab_data[i_type, j_type, xp.clip(index, 0, nspline - 1)]
        a3, a2, a1, a0 = coef[..., 0], coef[..., 1], coef[..., 2], coef[..., 3]
        energy = ((a3 * u + a2) * u + a1) * u + a0
        return xp.where(valid, energy, xp.zeros_like(energy))

    @staticmethod
    def _get_pairwise_dist(coords: Array, nlist: Array) -> Array:
        """Gather distances for nonnegative indices into the extended coordinates."""
        xp = array_api_compat.array_namespace(coords, nlist)
        frame = xp.arange(
            nlist.shape[0], dtype=xp.int64, device=array_api_compat.device(nlist)
        )
        neighbor = coords[frame[:, None, None], nlist]
        center = xp_take_first_n(coords, 1, nlist.shape[1])
        return pair_distances(center[:, :, None, :] - neighbor)

    def get_dim_fparam(self) -> int:
        """Get the number (dimension) of frame parameters of this atomic model."""
        return 0

    def get_dim_aparam(self) -> int:
        """Get the number (dimension) of atomic parameters of this atomic model."""
        return 0

    def get_sel_type(self) -> list[int]:
        """Get the selected atom types of this model.

        Only atoms with selected atom types have atomic contribution
        to the result of the model.
        If returning an empty list, all atom types are selected.
        """
        return []

    def is_aparam_nall(self) -> bool:
        """Check whether the shape of atomic parameters is (nframes, nall, ndim).

        If False, the shape is (nframes, nloc, ndim).
        """
        return False

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Pairtab model does not support compression."""
        pass

    def compression_needs_min_nbor_dist(self) -> bool:
        """Return whether compression consumes the minimum neighbor distance.

        Returns
        -------
        bool
            Always ``False``. The tabulated pair potential carries its own
            domain, so compression is a no-op here.
        """
        return False
