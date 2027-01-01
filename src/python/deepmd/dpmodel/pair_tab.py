# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uniform distance grids and clamped splines for pair potentials."""

import logging
import math
from typing import (
    Any,
)

import numpy as np
from scipy.interpolate import (
    CubicSpline,
)

from deepmd.components import (
    check_version_compatibility,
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
        vdata = np.loadtxt(filename, dtype=self.data_type, ndmin=2)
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
