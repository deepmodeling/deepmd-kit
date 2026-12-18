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
            xx, nspline = self._build_one_sided_grid(
                ll, uu, extrapolate, stride0, stride1
            )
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
                    xx, nspline = self._build_one_sided_grid(
                        ll, uu, extrapolate, stride0, stride1
                    )
                    self._build_lower(
                        net, xx, ii, uu, ll, stride0, stride1, extrapolate, nspline
                    )
        elif self.descrpt_type == "T":
            xx_all = []
            nspline_all = []
            for ii in range(self.ntypes):
                ll = lower[ii]
                uu = upper[ii]
                xx, nspline_ii = self._build_two_sided_grid(
                    ll, uu, extrapolate, stride0, stride1
                )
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

            # 2. Create a unique input grid xx and exact spline interval count
            xx, nspline = self._build_two_sided_grid(
                ll, uu, extrapolate, stride0, stride1
            )

            # 3. Call _build_lower only once to generate the table for this shared network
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
                    xx, nspline = self._build_one_sided_grid(
                        ll, uu, extrapolate, stride0, stride1
                    )
                    self._build_lower(
                        net, xx, ii, uu, ll, stride0, stride1, extrapolate, nspline
                    )
        else:
            raise RuntimeError("Unsupported descriptor")

        self._convert_numpy_to_tensor()
        return self.lower, self.upper

    @staticmethod
    def _validated_num_intervals(
        span: float,
        stride: float,
        region: str,
    ) -> int:
        """Return exact integer interval count for ``span / stride`` or raise ``ValueError``."""
        span_f = float(span)
        stride_f = float(stride)
        if not np.isfinite(stride_f) or stride_f <= 0.0:
            raise ValueError(
                f"Tabulation {region} stride must be finite and positive, got {stride}."
            )
        if not np.isfinite(span_f) or span_f < 0.0:
            raise ValueError(
                f"Tabulation {region} width must be finite and non-negative, got {span}."
            )
        if span_f == 0.0:
            return 0
        ratio = span_f / stride_f
        n_intervals = round(ratio)
        if n_intervals <= 0 or not np.isclose(
            n_intervals * stride_f,
            span_f,
            rtol=0.0,
            atol=1e-9 * max(1.0, abs(span_f)),
        ):
            raise ValueError(
                f"Tabulation {region} width ({span_f:g}) must be an integer "
                f"multiple of stride ({stride_f:g}), got ratio {ratio:.12g}."
            )
        return n_intervals

    def _build_one_sided_grid(
        self,
        ll: float,
        uu: float,
        extrapolate: float,
        stride0: float,
        stride1: float,
    ) -> tuple[np.ndarray, int]:
        """Build knot vector ``[ll, uu, extrapolate * uu]`` without float32 arange drift."""
        ll_f = float(ll)
        uu_f = float(uu)
        extrapolate_f = float(extrapolate)
        n_fine = self._validated_num_intervals(uu_f - ll_f, stride0, "fine")
        n_high = self._validated_num_intervals(
            extrapolate_f * uu_f - uu_f, stride1, "extrapolation"
        )
        xx_fine = ll_f + np.arange(n_fine, dtype=np.float64) * float(stride0)
        xx_high = uu_f + np.arange(n_high, dtype=np.float64) * float(stride1)
        xx_end = np.array([extrapolate_f * uu_f], dtype=np.float64)
        xx = np.concatenate((xx_fine, xx_high, xx_end)).astype(self.data_type)
        return xx, n_fine + n_high

    def _build_two_sided_grid(
        self,
        ll: float,
        uu: float,
        extrapolate: float,
        stride0: float,
        stride1: float,
    ) -> tuple[np.ndarray, int]:
        """Build knot vector ``[extrapolate * ll, ll, uu, extrapolate * uu]``."""
        ll_f = float(ll)
        uu_f = float(uu)
        extrapolate_f = float(extrapolate)
        n_low = self._validated_num_intervals(
            ll_f - extrapolate_f * ll_f, stride1, "lower extrapolation"
        )
        n_fine = self._validated_num_intervals(uu_f - ll_f, stride0, "fine")
        n_high = self._validated_num_intervals(
            extrapolate_f * uu_f - uu_f, stride1, "upper extrapolation"
        )
        xx_low = extrapolate_f * ll_f + np.arange(n_low, dtype=np.float64) * float(
            stride1
        )
        xx_fine = ll_f + np.arange(n_fine, dtype=np.float64) * float(stride0)
        xx_high = uu_f + np.arange(n_high, dtype=np.float64) * float(stride1)
        xx_end = np.array([extrapolate_f * uu_f], dtype=np.float64)
        xx = np.concatenate((xx_low, xx_fine, xx_high, xx_end)).astype(self.data_type)
        return xx, n_low + n_fine + n_high

    # generate_spline_table
    def _build_lower(
        self,
        net: str,
        xx: np.ndarray,
        idx: int,
        upper: float,
        lower: float,
        stride0: float,
        stride1: float,
        extrapolate: float,
        nspline: int,
    ) -> None:
        vv, dd, d2 = self._make_data(xx, idx)
        self.data[net] = np.zeros(
            [nspline, 6 * self.last_layer_size], dtype=self.data_type
        )
        upper_f = float(upper)
        lower_f = float(lower)
        extrapolate_f = float(extrapolate)

        # tt.shape: [nspline, self.last_layer_size]
        if self.descrpt_type in ("Atten", "A", "AEbdV2", "R"):
            tt = np.full((nspline, self.last_layer_size), stride1)  # pylint: disable=no-explicit-dtype
            n_fine = self._validated_num_intervals(upper_f - lower_f, stride0, "fine")
            tt[:n_fine, :] = stride0
        elif self.descrpt_type in ("T", "T_TEBD"):
            tt = np.full((nspline, self.last_layer_size), stride1)  # pylint: disable=no-explicit-dtype
            start_index = self._validated_num_intervals(
                lower_f - extrapolate_f * lower_f, stride1, "lower extrapolation"
            )
            end_index = start_index + self._validated_num_intervals(
                upper_f - lower_f, stride0, "fine"
            )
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
