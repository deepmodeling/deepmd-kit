# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tabulated pair potentials on uniform distance grids."""

import logging
import math
from typing import (
    Any,
    NoReturn,
)

import array_api_compat
import numpy as np
from scipy.interpolate import (
    CubicSpline,
)

from deepmd.dpmodel.composition.terms.site import (
    BaseAtomicModel,
)
from deepmd.dpmodel.definition.precision import (
    coordinate_dtype,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    scalar_energy_output_def,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_sqrt,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.files.model_tables import (
    load_pair_table,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_sum,
)

log = logging.getLogger(__name__)


class PairTab:
    """Pair energies on a uniform distance grid.

    Parameters
    ----------
    filename
        Text file with strictly increasing, evenly spaced distances in the
        first column. The remaining columns contain upper-triangular pair
        energies in type order, e.g. 0-0, 0-1, 1-1 for two types.
    rcut
        Cutoff distance. Defaults to the last distance in the file.
    """

    data_type = np.float64

    def __init__(self, filename: str, rcut: float | None = None) -> None:
        self.reinit(filename, rcut)

    def reinit(self, filename: str, rcut: float | None = None) -> None:
        """Reload the potential and construct the spline for the given cutoff."""
        if filename is None:
            raise ValueError("A pair potential requires a table file.")
        vdata = load_pair_table(filename, dtype=self.data_type)
        nrows, ncols = vdata.shape
        if nrows < 2:
            raise ValueError(
                f"Expected at least two distances in {filename}, got {nrows}."
            )
        distances = vdata[:, 0]
        if not np.all(np.isfinite(distances)) or not np.all(np.diff(distances) > 0):
            raise ValueError(
                f"Distances in {filename} must be finite and strictly increasing."
            )
        # The evaluator locates knots by absolute position, so the tolerance
        # applies to the accumulated error from the start of the grid.
        rmin, rmax = distances[0], distances[-1]
        hh = (rmax - rmin) / (nrows - 1)
        expected = rmin + hh * np.arange(nrows, dtype=self.data_type)
        uneven = np.abs(distances - expected) > 1e-2 * hh
        if np.any(uneven):
            row = int(np.argmax(uneven))
            raise ValueError(
                f"Distances in {filename} must be evenly spaced. At row {row}, "
                f"expected {expected[row]} for step {hh}, got {distances[row]}."
            )
        npairs = ncols - 1
        ntypes = (math.isqrt(1 + 8 * npairs) - 1) // 2
        if ntypes < 1 or ntypes * (ntypes + 1) // 2 != npairs:
            raise ValueError(
                f"Expected n(n+1)/2 pair-energy columns for n atom types in "
                f"{filename}, got {npairs}."
            )

        if not np.all(np.isfinite(vdata[:, 1:])):
            raise ValueError(f"Pair energies in {filename} must be finite.")
        cutoff = rmax if rcut is None else rcut
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError(f"Expected a finite positive cutoff, got {cutoff}.")
        if cutoff > rmax:
            vdata = self._extend_grid(vdata, hh, cutoff)
        nspline = len(vdata) - 1
        info = np.array([rmin, hh, nspline, ntypes])
        # A decayed table has a clamped endpoint at its original radius.
        # Appending zero knots to the fit would move this boundary.
        fit = vdata if np.any(vdata[nrows - 1, 1:]) else vdata[:nrows]
        data = self._make_data(fit, hh, ntypes, nspline)
        if rmin < cutoff <= vdata[-1, 0]:
            # Evaluate the last active interval from the left. Even adjacent
            # zero knots can enclose nonzero energy and force.
            grid = nspline if cutoff == vdata[-1, 0] else (cutoff - rmin) / hh
            index = min(math.ceil(grid), nspline) - 1
            u = grid - index
            coeff = data[:, :, index, :]
            a, b, c, d = np.moveaxis(coeff, -1, 0)
            energy = ((a * u + b) * u + c) * u + d
            slope = (3 * a * u + 2 * b) * u + c
            tolerance = 16 * np.finfo(data.dtype).eps * np.max(np.abs(coeff), axis=-1)
            if np.any((np.abs(energy) > tolerance) | (np.abs(slope) > tolerance)):
                log.warning(
                    "The tabulated energy or force does not decay to zero at rcut."
                )

        # Publish the grid and its coefficients together after fitting.
        # The portable record retains the endpoint of the input table.
        self.vdata = vdata
        self.rmin, self.rmax, self.hh = rmin, rmax, hh
        self.ntypes, self.rcut, self.nspline = ntypes, cutoff, nspline
        self.tab_info, self.tab_data = info, data.reshape(-1)

    @staticmethod
    def record_coefficients(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Read the evaluation buffers without reconstructing the knot values."""
        check_version_compatibility(data.get("@version", 1), 1, 1)
        variables = data["@variables"]
        return variables["tab_info"], variables["tab_data"]

    @staticmethod
    def coefficient_grid(info: np.ndarray, data: np.ndarray) -> np.ndarray:
        """Validate the grid and view coefficients by type pair and interval."""
        if info is None or data is None:
            raise ValueError("A pair potential requires both tab_info and tab_data.")
        if info.shape != (4,) or not np.all(np.isfinite(info)) or info[1] <= 0:
            raise ValueError("Expected a finite pair grid with a positive step.")
        intervals, types = info[2:]
        nspline, ntypes = int(intervals), int(types)
        if nspline < 1 or ntypes < 1 or intervals != nspline or types != ntypes:
            raise ValueError(
                f"Expected positive integer interval and type counts, got "
                f"{intervals} and {types}."
            )
        shape = (ntypes, ntypes, nspline, 4)
        if data.shape not in (shape, (math.prod(shape),)):
            raise ValueError(
                f"Expected pair coefficients with shape {shape} or its flattened "
                f"form, got {data.shape}."
            )
        return data.reshape(shape)

    @classmethod
    def _from_buffers(
        cls, info: np.ndarray, coefficients: np.ndarray, rcut: float
    ) -> "PairTab":
        """Restore the common grid fields before loading or deriving the knots."""
        grid = cls.coefficient_grid(info, coefficients)
        table = cls.__new__(cls)
        table.rmin, table.hh = info[:2]
        table.ntypes = grid.shape[0]
        table.nspline = grid.shape[2]
        table.rcut = rcut
        table.tab_info = info
        table.tab_data = grid.reshape(-1)
        return table

    @classmethod
    def from_coefficients(
        cls, info: np.ndarray, coefficients: np.ndarray, rcut: float
    ) -> "PairTab":
        """Recover a portable table from the spline buffers of a live model.

        Each interval stores coefficients in descending powers of a unit
        coordinate. The left knot is the constant coefficient. Evaluating
        the final polynomial at one gives the last knot of the stored grid.
        """
        table = cls._from_buffers(info, coefficients, rcut)
        table.rmax = table.rmin + table.hh * table.nspline
        grid = table.tab_data.reshape(table.ntypes, table.ntypes, table.nspline, 4)
        pairs = grid[np.triu_indices(table.ntypes)]
        table.vdata = np.empty(
            (table.nspline + 1, pairs.shape[0] + 1), dtype=coefficients.dtype
        )
        table.vdata[:, 0] = table.rmin + table.hh * np.arange(
            table.nspline + 1, dtype=np.int64
        )
        table.vdata[:-1, 1:] = pairs[:, :, -1].T
        table.vdata[-1, 1:] = pairs[:, -1, :].sum(axis=1)
        return table

    def serialize(self) -> dict:
        """Store numeric metadata as JSON and YAML scalars, preserving array dtypes."""
        return {
            "@class": "PairTab",
            "@version": 1,
            "rmin": float(self.rmin),
            "rmax": float(self.rmax),
            "hh": float(self.hh),
            "ntypes": self.ntypes,
            "rcut": float(self.rcut),
            "nspline": self.nspline,
            "@variables": {
                "vdata": self.vdata,
                "tab_info": self.tab_info,
                "tab_data": self.tab_data,
            },
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "PairTab":
        """Restore the original grid endpoint and the complete extended table."""
        table = cls._from_buffers(*cls.record_coefficients(data), data["rcut"])
        table.vdata = data["@variables"]["vdata"]
        table.rmax = data["rmax"]
        return table

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the grid metadata and flattened spline coefficients."""
        return self.tab_info, self.tab_data

    @staticmethod
    def _extend_grid(vdata: np.ndarray, hh: float, cutoff: float) -> np.ndarray:
        """Extend a decayed table with zeros or fit a cubic tail to zero."""
        rmax = vdata[-1, 0]
        # A nominal knot can lie a few ulps beyond its grid index after
        # subtracting the endpoint and dividing by the interval width.
        steps = (cutoff - rmax) / hh
        nearest = round(steps)
        error = 4 * np.finfo(vdata.dtype).eps * max(abs(cutoff), abs(rmax)) / hh
        count = max(1, nearest if abs(steps - nearest) <= error else math.ceil(steps))
        extra = np.zeros((count, vdata.shape[1]), dtype=vdata.dtype)
        extra[:, 0] = np.linspace(
            rmax + hh, rmax + hh * count, count, dtype=vdata.dtype
        )
        if np.any(vdata[-1, 1:] != 0):
            log.warning("Extrapolating the pair table beyond its last distance.")
            # With at least two added steps, the cubic reaches zero at
            # the penultimate knot.
            if count >= 2:
                extra = extra[:-1]
            slope = vdata[-1, 1:] - vdata[-2, 1:]
            ends = np.stack((vdata[-1], extra[-1]))
            spline = CubicSpline(
                ends[:, 0], ends[:, 1:], bc_type=((1, slope), (1, np.zeros_like(slope)))
            )
            extra[:, 1:] = spline(extra[:, 0])
        return np.concatenate((vdata, extra), axis=0)

    @staticmethod
    def _make_data(
        vdata: np.ndarray, hh: float, ntypes: int, nspline: int
    ) -> np.ndarray:
        """Build unit-interval cubic coefficients with an optional zero extension."""
        data = np.zeros((ntypes, ntypes, nspline, 4), dtype=vdata.dtype)
        radii = vdata[:, 0]
        first, second = np.triu_indices(ntypes)
        for column, (i, j) in enumerate(zip(first, second, strict=True), start=1):
            values = vdata[:, column]
            spline = CubicSpline(radii, values, bc_type="clamped")
            # dV/du = hh * dV/dr for u = (r - r_i) / hh.
            slopes = spline(radii, 1) * hh
            v0, v1 = values[:-1], values[1:]
            d0, d1 = slopes[:-1], slopes[1:]
            coeff = data[i, j, : len(v0)]
            coeff[:, 0] = 2 * v0 - 2 * v1 + d0 + d1
            coeff[:, 1] = -3 * v0 + 3 * v1 - 2 * d0 - d1
            coeff[:, 2] = d0
            coeff[:, 3] = v0
            if i != j:
                data[j, i, : len(v0)] = coeff
        return data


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
