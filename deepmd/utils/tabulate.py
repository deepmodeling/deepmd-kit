# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from abc import (
    ABC,
    abstractmethod,
)
from functools import (
    lru_cache,
)
from typing import (
    Any,
)

import numpy as np
from scipy.special import (
    comb,
)

log = logging.getLogger(__name__)


def _required_table_rows(
    lower: float,
    upper: float,
    max_val: float,
    stride0: float,
    stride1: float,
    symmetric_range: bool,
    dtype: Any,
) -> int:
    """Compute the spline-row count matching ``tabulate_required_table_rows``.

    Reproduces the native C++/CUDA locator's per-region truncation and
    ``nextafter`` high-tail boundary in ``dtype`` precision so compressed
    tables always contain every row index reachable by the native kernels.
    """
    fp = np.dtype(dtype).type
    lower_val = fp(lower)
    upper_val = fp(upper)
    max_fp = fp(max_val)
    stride0_val = fp(stride0)
    stride1_val = fp(stride1)
    min_val = fp(-max_fp) if symmetric_range else lower_val

    lower_count = int(fp((lower_val - min_val) / stride1_val)) if symmetric_range else 0
    middle_count = int(fp((upper_val - lower_val) / stride0_val))
    first_upper = lower_count + middle_count

    max_reachable_index = 0
    if symmetric_range and lower_val > min_val:
        boundary = np.nextafter(lower_val, min_val, dtype=fp)
        offset = int(fp((boundary - min_val) / stride1_val))
        max_reachable_index = max(max_reachable_index, offset)
    if upper_val > lower_val:
        boundary = np.nextafter(upper_val, lower_val, dtype=fp)
        offset = int(fp((boundary - lower_val) / stride0_val))
        max_reachable_index = max(max_reachable_index, lower_count + offset)
    if max_fp > upper_val:
        boundary = np.nextafter(max_fp, upper_val, dtype=fp)
        offset = int(fp((boundary - upper_val) / stride1_val))
        max_reachable_index = max(max_reachable_index, first_upper + offset)

    high_tail_boundary = np.nextafter(max_fp, min_val, dtype=fp)
    high_tail_offset = int(fp((high_tail_boundary - upper_val) / stride1_val))
    high_tail_index = first_upper + high_tail_offset
    max_reachable_index = max(max_reachable_index, high_tail_index)
    return max_reachable_index + 1


def _extend_tabulate_grid(
    xx: np.ndarray,
    nspline: int,
    stride1: float,
    dtype: Any,
) -> np.ndarray:
    """Ensure ``xx`` has at least ``nspline + 1`` knots for spline intervals."""
    missing = (nspline + 1) - len(xx)
    if missing <= 0:
        return xx
    step = np.dtype(dtype).type(stride1)
    tail = xx[-1] + step * np.arange(1, missing + 1, dtype=dtype)
    return np.append(xx, tail)


class BaseTabulate(ABC):
    """A base class for pt and tf tabulation."""

    def __init__(
        self,
        descrpt: Any,
        neuron: list[int],
        type_one_side: bool,
        exclude_types: list[list[int]],
    ) -> None:
        """Constructor."""
        super().__init__()

        """Shared attributes."""
        self.descrpt = descrpt
        self.neuron = neuron
        self.type_one_side = type_one_side
        self.exclude_types = exclude_types

        """Need to be initialized in the subclass."""
        self.descrpt_type = "Base"

        self.sel_a = []
        self.rcut = 0.0
        self.rcut_smth = 0.0

        self.davg = np.array([])
        self.dstd = np.array([])
        self.ntypes = 0

        self.layer_size = 0
        self.table_size = 0

        self.bias = {}
        self.matrix = {}

        self.data_type = None
        self.last_layer_size = 0

        """Save the tabulation result."""
        self.data = {}

        self.upper = {}
        self.lower = {}

    def build(
        self, min_nbor_dist: float, extrapolate: float, stride0: float, stride1: float
    ) -> tuple[dict[str, int], dict[str, int]]:
        r"""Build the tables for model compression.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between neighbor atoms
        extrapolate
            The scale of model extrapolation
        stride0
            The uniform stride of the first table
        stride1
            The uniform stride of the second table

        Returns
        -------
        lower : dict[str, int]
            The lower boundary of environment matrix by net
        upper : dict[str, int]
            The upper boundary of environment matrix by net
        """
        # tabulate range [lower, upper] with stride0 'stride0'
        lower, upper = self._get_env_mat_range(min_nbor_dist)
        # Normalize to per-type scalars: PT serialized data produces
        # multi-dimensional arrays (ntypes, nnei) while TF produces 1D.
        if lower.ndim > 1:
            lower = np.min(lower, axis=tuple(range(1, lower.ndim)))
            upper = np.max(upper, axis=tuple(range(1, upper.ndim)))
        if self.descrpt_type in ("Atten", "AEbdV2"):
            uu = np.max(upper)
            ll = np.min(lower)
            nspline = _required_table_rows(
                ll, uu, extrapolate * uu, stride0, stride1, False, self.data_type
            )
            xx = np.arange(ll, uu, stride0, dtype=self.data_type)
            xx = np.append(
                xx,
                np.arange(uu, extrapolate * uu, stride1, dtype=self.data_type),
            )
            xx = np.append(xx, np.array([extrapolate * uu], dtype=self.data_type))
            xx = _extend_tabulate_grid(xx, nspline, stride1, self.data_type)
            self._build_lower(
                "filter_net", xx, 0, uu, ll, stride0, stride1, extrapolate, nspline
            )
        elif self.descrpt_type == "A":
            for ii in range(self.table_size):
                if (self.type_one_side and not self._all_excluded(ii)) or (
                    not self.type_one_side
                    and (ii // self.ntypes, ii % self.ntypes) not in self.exclude_types
                ):
                    if self.type_one_side:
                        net = "filter_-1_net_" + str(ii)
                        # upper and lower should consider all types which are not excluded and sel>0
                        idx = [
                            (type_i, ii) not in self.exclude_types
                            and self.sel_a[type_i] > 0
                            for type_i in range(self.ntypes)
                        ]
                        uu = np.max(upper[idx])
                        ll = np.min(lower[idx])
                    else:
                        ielement = ii // self.ntypes
                        net = (
                            "filter_" + str(ielement) + "_net_" + str(ii % self.ntypes)
                        )
                        uu = upper[ielement]
                        ll = lower[ielement]
                    nspline = _required_table_rows(
                        ll,
                        uu,
                        extrapolate * uu,
                        stride0,
                        stride1,
                        False,
                        self.data_type,
                    )
                    xx = np.arange(ll, uu, stride0, dtype=self.data_type)
                    xx = np.append(
                        xx,
                        np.arange(uu, extrapolate * uu, stride1, dtype=self.data_type),
                    )
                    xx = np.append(
                        xx, np.array([extrapolate * uu], dtype=self.data_type)
                    )
                    xx = _extend_tabulate_grid(xx, nspline, stride1, self.data_type)
                    self._build_lower(
                        net, xx, ii, uu, ll, stride0, stride1, extrapolate, nspline
                    )
        elif self.descrpt_type == "T":
            xx_all = []
            nspline_all = []
            for ii in range(self.ntypes):
                ll = lower[ii]
                uu = upper[ii]
                nspline_ii = _required_table_rows(
                    ll,
                    uu,
                    extrapolate * uu,
                    stride0,
                    stride1,
                    True,
                    self.data_type,
                )
                xx = np.arange(extrapolate * ll, ll, stride1, dtype=self.data_type)
                xx = np.append(xx, np.arange(ll, uu, stride0, dtype=self.data_type))
                xx = np.append(
                    xx,
                    np.arange(
                        uu,
                        extrapolate * uu,
                        stride1,
                        dtype=self.data_type,
                    ),
                )
                xx = np.append(xx, np.array([extrapolate * uu], dtype=self.data_type))
                xx = _extend_tabulate_grid(xx, nspline_ii, stride1, self.data_type)
                xx_all.append(xx)
                nspline_all.append(nspline_ii)
            idx = 0
            for ii in range(self.ntypes):
                ll = lower[ii]
                uu = upper[ii]
                for jj in range(ii, self.ntypes):
                    net = "filter_" + str(ii) + "_net_" + str(jj)
                    self._build_lower(
                        net,
                        xx_all[ii],
                        idx,
                        uu,
                        ll,
                        stride0,
                        stride1,
                        extrapolate,
                        nspline_all[ii],
                    )
                    idx += 1
        elif self.descrpt_type == "T_TEBD":
            # 1. Find the global range [ll, uu] of cos(theta) across all types
            uu = np.max(upper)
            ll = np.min(lower)

            # 2. Calculate the number of spline rows reachable by native locators
            nspline = _required_table_rows(
                ll, uu, extrapolate * uu, stride0, stride1, True, self.data_type
            )

            # 3. Create a unique input grid xx for this shared geometric network based on the global range
            xx = np.arange(extrapolate * ll, ll, stride1, dtype=self.data_type)
            xx = np.append(
                xx,
                np.arange(ll, uu, stride0, dtype=self.data_type),
            )
            xx = np.append(
                xx,
                np.arange(
                    uu,
                    extrapolate * uu,
                    stride1,
                    dtype=self.data_type,
                ),
            )
            xx = np.append(xx, np.array([extrapolate * uu], dtype=self.data_type))
            xx = _extend_tabulate_grid(xx, nspline, stride1, self.data_type)

            # 4. Call _build_lower only once to generate the table for this shared network
            geometric_net_name = "filter_net"
            self._build_lower(
                geometric_net_name,
                xx,
                0,
                uu,
                ll,
                stride0,
                stride1,
                extrapolate,
                nspline,
            )
        elif self.descrpt_type == "R":
            for ii in range(self.table_size):
                if (self.type_one_side and not self._all_excluded(ii)) or (
                    not self.type_one_side
                    and (ii // self.ntypes, ii % self.ntypes) not in self.exclude_types
                ):
                    if self.type_one_side:
                        net = "filter_-1_net_" + str(ii)
                        # upper and lower should consider all types which are not excluded and sel>0
                        idx = [
                            (type_i, ii) not in self.exclude_types
                            and self.sel_a[type_i] > 0
                            for type_i in range(self.ntypes)
                        ]
                        uu = np.max(upper[idx])
                        ll = np.min(lower[idx])
                    else:
                        ielement = ii // self.ntypes
                        net = (
                            "filter_" + str(ielement) + "_net_" + str(ii % self.ntypes)
                        )
                        uu = upper[ielement]
                        ll = lower[ielement]
                    nspline = _required_table_rows(
                        ll,
                        uu,
                        extrapolate * uu,
                        stride0,
                        stride1,
                        False,
                        self.data_type,
                    )
                    xx = np.arange(ll, uu, stride0, dtype=self.data_type)
                    xx = np.append(
                        xx,
                        np.arange(uu, extrapolate * uu, stride1, dtype=self.data_type),
                    )
                    xx = np.append(
                        xx, np.array([extrapolate * uu], dtype=self.data_type)
                    )
                    xx = _extend_tabulate_grid(xx, nspline, stride1, self.data_type)
                    self._build_lower(
                        net, xx, ii, uu, ll, stride0, stride1, extrapolate, nspline
                    )
        else:
            raise RuntimeError("Unsupported descriptor")

        self._convert_numpy_to_tensor()
        return self.lower, self.upper

    # generate_spline_table
    def _build_lower(
        self,
        net: str,
        xx: np.ndarray,
        idx: int,
        upper: float,
        lower: float,
        stride0: int,
        stride1: int,
        extrapolate: bool,
        nspline: int,
    ) -> None:
        vv, dd, d2 = self._make_data(xx, idx)
        self.data[net] = np.zeros(
            [nspline, 6 * self.last_layer_size], dtype=self.data_type
        )

        # tt.shape: [nspline, self.last_layer_size]
        if self.descrpt_type in ("Atten", "A", "AEbdV2", "R"):
            tt = np.full((nspline, self.last_layer_size), stride1)  # pylint: disable=no-explicit-dtype
            tt[: int((upper - lower) / stride0), :] = stride0
        elif self.descrpt_type in ("T", "T_TEBD"):
            tt = np.full((nspline, self.last_layer_size), stride1)  # pylint: disable=no-explicit-dtype
            start_index = int((lower - extrapolate * lower) / stride1) + 1
            end_index = start_index + int((upper - lower) / stride0)
            tt[start_index:end_index, :] = stride0
        else:
            raise RuntimeError("Unsupported descriptor")

        # hh.shape: [nspline, self.last_layer_size]
        hh = (
            vv[1 : nspline + 1, : self.last_layer_size]
            - vv[:nspline, : self.last_layer_size]
        )

        self.data[net][:, : 6 * self.last_layer_size : 6] = vv[
            :nspline, : self.last_layer_size
        ]
        self.data[net][:, 1 : 6 * self.last_layer_size : 6] = dd[
            :nspline, : self.last_layer_size
        ]
        self.data[net][:, 2 : 6 * self.last_layer_size : 6] = (
            0.5 * d2[:nspline, : self.last_layer_size]
        )
        self.data[net][:, 3 : 6 * self.last_layer_size : 6] = (
            1 / (2 * tt * tt * tt)
        ) * (
            20 * hh
            - (
                8 * dd[1 : nspline + 1, : self.last_layer_size]
                + 12 * dd[:nspline, : self.last_layer_size]
            )
            * tt
            - (
                3 * d2[:nspline, : self.last_layer_size]
                - d2[1 : nspline + 1, : self.last_layer_size]
            )
            * tt
            * tt
        )
        self.data[net][:, 4 : 6 * self.last_layer_size : 6] = (
            1 / (2 * tt * tt * tt * tt)
        ) * (
            -30 * hh
            + (
                14 * dd[1 : nspline + 1, : self.last_layer_size]
                + 16 * dd[:nspline, : self.last_layer_size]
            )
            * tt
            + (
                3 * d2[:nspline, : self.last_layer_size]
                - 2 * d2[1 : nspline + 1, : self.last_layer_size]
            )
            * tt
            * tt
        )
        self.data[net][:, 5 : 6 * self.last_layer_size : 6] = (
            1 / (2 * tt * tt * tt * tt * tt)
        ) * (
            12 * hh
            - 6
            * (
                dd[1 : nspline + 1, : self.last_layer_size]
                + dd[:nspline, : self.last_layer_size]
            )
            * tt
            + (
                d2[1 : nspline + 1, : self.last_layer_size]
                - d2[:nspline, : self.last_layer_size]
            )
            * tt
            * tt
        )

        self.upper[net] = upper
        self.lower[net] = lower

    @abstractmethod
    def _make_data(
        self, xx: np.ndarray, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate tabulation data for the given input.

        Parameters
        ----------
        xx : np.ndarray
            Input values to tabulate
        idx : int
            Index for accessing the correct network parameters

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Values, first derivatives, and second derivatives
        """
        pass

    @lru_cache
    def _all_excluded(self, ii: int) -> bool:
        """Check if type ii excluds all types.

        Parameters
        ----------
        ii : int
            type index

        Returns
        -------
        bool
            if type ii excluds all types
        """
        return all((ii, type_i) in self.exclude_types for type_i in range(self.ntypes))

    @abstractmethod
    def _get_descrpt_type(self) -> str:
        """Get the descrpt type."""
        pass

    @abstractmethod
    def _get_layer_size(self) -> int:
        """Get the number of embedding layer."""
        pass

    def _get_table_size(self) -> int:
        table_size = 0
        if self.descrpt_type in ("Atten", "AEbdV2", "T_TEBD"):
            table_size = 1
        elif self.descrpt_type == "A":
            table_size = self.ntypes * self.ntypes
            if self.type_one_side:
                table_size = self.ntypes
        elif self.descrpt_type == "T":
            table_size = int(comb(self.ntypes + 1, 2))
        elif self.descrpt_type == "R":
            table_size = self.ntypes * self.ntypes
            if self.type_one_side:
                table_size = self.ntypes
        else:
            raise RuntimeError("Unsupported descriptor")
        return table_size

    def _get_data_type(self) -> type | None:
        for item in self.matrix["layer_" + str(self.layer_size)]:
            if len(item) != 0:
                return type(item[0][0])
        return None

    def _get_last_layer_size(self) -> int:
        for item in self.matrix["layer_" + str(self.layer_size)]:
            if len(item) != 0:
                return item.shape[1]
        return 0

    @abstractmethod
    def _get_bias(self) -> dict[str, Any]:
        """Get bias of embedding net."""
        pass

    @abstractmethod
    def _get_matrix(self) -> dict[str, Any]:
        """Get weight matrx of embedding net."""
        pass

    @abstractmethod
    def _convert_numpy_to_tensor(self) -> None:
        """Convert self.data from np.ndarray to torch.Tensor."""
        pass

    def _convert_numpy_float_to_int(self) -> None:
        """Convert self.lower and self.upper from np.float32 or np.float64 to int."""
        self.lower = {k: int(v) for k, v in self.lower.items()}
        self.upper = {k: int(v) for k, v in self.upper.items()}

    def _get_env_mat_range(self, min_nbor_dist: float) -> tuple[np.ndarray, np.ndarray]:
        """Change the embedding net range to sw / min_nbor_dist."""
        sw = self._spline5_switch(min_nbor_dist, self.rcut_smth, self.rcut)
        if self.descrpt_type in ("Atten", "A", "AEbdV2"):
            lower = -self.davg[:, 0] / self.dstd[:, 0]
            upper = ((1 / min_nbor_dist) * sw - self.davg[:, 0]) / self.dstd[:, 0]
        elif self.descrpt_type in ("T", "T_TEBD"):
            var = np.square(sw / (min_nbor_dist * self.dstd[:, 1:4]))
            lower = np.min(-var, axis=1)
            upper = np.max(var, axis=1)
        elif self.descrpt_type == "R":
            lower = -self.davg[:, 0] / self.dstd[:, 0]
            upper = ((1 / min_nbor_dist) * sw - self.davg[:, 0]) / self.dstd[:, 0]
        else:
            raise RuntimeError("Unsupported descriptor")
        log.info("training data with lower boundary: " + str(lower))
        log.info("training data with upper boundary: " + str(upper))
        # returns element-wise lower and upper
        return np.floor(lower), np.ceil(upper)

    def _spline5_switch(self, xx: float, rmin: float, rmax: float) -> float:
        if xx < rmin:
            vv = 1
        elif xx < rmax:
            uu = (xx - rmin) / (rmax - rmin)
            vv = uu * uu * uu * (-6 * uu * uu + 15 * uu - 10) + 1
        else:
            vv = 0
        return vv
