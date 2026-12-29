# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
import math
from abc import (
    ABC,
    abstractmethod,
)
from fractions import (
    Fraction,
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
    ) -> tuple[dict[str, float], dict[str, float]]:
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
        lower : dict[str, float]
            The lower boundary of environment matrix by net
        upper : dict[str, float]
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
            xx = np.arange(ll, uu, stride0, dtype=self.data_type)
            xx = np.append(
                xx,
                np.arange(uu, extrapolate * uu, stride1, dtype=self.data_type),
            )
            xx = np.append(xx, np.array([extrapolate * uu], dtype=self.data_type))
            nspline = ((uu - ll) / stride0 + (extrapolate * uu - uu) / stride1).astype(
                int
            )
            self._build_lower("filter_net", xx, 0, uu, ll, stride0, stride1, nspline)
        elif self.descrpt_type in ("A", "R"):
            for ii in range(self.table_size):
                if (self.type_one_side and not self._all_excluded(ii)) or (
                    not self.type_one_side
                    and (ii // self.ntypes, ii % self.ntypes) not in self.exclude_types
                ):
                    if self.type_one_side:
                        net = "filter_-1_net_" + str(ii)
                        # A zero neighbor capacity does not exclude that
                        # species from the set of possible center atoms.
                        idx = [
                            (type_i, ii) not in self.exclude_types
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
                    xx = np.arange(ll, uu, stride0, dtype=self.data_type)
                    xx = np.append(
                        xx,
                        np.arange(uu, extrapolate * uu, stride1, dtype=self.data_type),
                    )
                    xx = np.append(
                        xx, np.array([extrapolate * uu], dtype=self.data_type)
                    )
                    nspline = (
                        (uu - ll) / stride0 + (extrapolate * uu - uu) / stride1
                    ).astype(int)
                    self._build_lower(net, xx, ii, uu, ll, stride0, stride1, nspline)
        elif self.descrpt_type in ("T", "T_TEBD"):
            # Angular networks are indexed by neighbor types or shared by
            # all pairs. Each network therefore spans every center type.
            uu, xx, fine_slice = self._angular_grid(
                float(np.max(upper)), extrapolate, stride0, stride1
            )
            if self.descrpt_type == "T":
                networks = [
                    f"filter_{i}_net_{j}"
                    for i in range(self.ntypes)
                    for j in range(i, self.ntypes)
                ]
            else:
                networks = ["filter_net"]
            for idx, net in enumerate(networks):
                self._build_lower(
                    net, xx, idx, uu, -uu, stride0, stride1, len(xx) - 1, fine_slice
                )
        else:
            raise RuntimeError("Unsupported descriptor")

        self._convert_numpy_to_tensor()
        return self.lower, self.upper

    def _angular_grid(
        self, radius: float, extrapolate: float, stride0: float, stride1: float
    ) -> tuple[float, np.ndarray, slice]:
        """Align both angular transitions and the origin with interpolation knots."""
        if stride0 <= 0 or stride1 <= 0 or extrapolate < 1:
            raise ValueError(
                "Angular tabulation requires positive strides and extrapolation "
                f"of at least 1, got {stride0}, {stride1}, {extrapolate}"
            )
        # Native and Array API lookups truncate each interval count separately.
        # One block contains q fine steps on either side of zero and p
        # coarse steps in each tail, with p/q = (extrapolate - 1) * s0/s1.
        ratio = (extrapolate - 1) * stride0 / stride1
        # An interval spanning an odd number of fine steps needs twice
        # its radius to place the origin at a knot. Bound the padding by
        # that full interval or two coarse steps for narrow ranges.
        limit = math.ceil(2 * max(radius, stride1) / stride0)
        block = Fraction(ratio).limit_denominator(limit)
        if not math.isclose(float(block), ratio, rel_tol=1e-12):
            raise ValueError(
                f"Angular strides {stride0} and {stride1} cannot align with "
                f"extrapolation factor {extrapolate} within the table range"
            )
        blocks = max(1, math.ceil(radius / (block.denominator * stride0)))
        ncoarse = blocks * block.numerator
        nfine = 2 * blocks * block.denominator

        # Round the bound outwards if storing the metadata in the network
        # precision would truncate a complete interval at a transition.
        dtype = np.dtype(self.data_type).type
        upper = dtype(nfine * stride0 / 2)
        extent = dtype(float(upper) * extrapolate)
        while (extent - upper) / dtype(stride1) < ncoarse or (upper + upper) / dtype(
            stride0
        ) < nfine:
            upper = np.nextafter(upper, dtype(np.inf))
            extent = dtype(float(upper) * extrapolate)

        # The native upper-tail lookup uses the last representable input
        # below the endpoint. Rounding can put it on an extra coarse knot.
        last = int((np.nextafter(extent, -extent) - upper) / dtype(stride1))
        left = np.arange(ncoarse, dtype=dtype) * stride1 - extent
        fine = np.arange(nfine, dtype=dtype) * stride0 - upper
        right = np.arange(last + 2, dtype=dtype) * stride1 + upper
        knots = np.concatenate((left, fine, right))
        return float(upper), knots, slice(ncoarse, ncoarse + nfine)

    def _build_lower(
        self,
        net: str,
        xx: np.ndarray,
        idx: int,
        upper: float,
        lower: float,
        stride0: float,
        stride1: float,
        nspline: int,
        fine_slice: slice | None = None,
    ) -> None:
        vv, dd, d2 = self._make_data(xx, idx)
        self.data[net] = np.zeros(
            [nspline, 6 * self.last_layer_size], dtype=self.data_type
        )

        # The first fine interval starts at the lower bound. Angular
        # tables prepend a coarse grid ending at that same knot.
        # A single step per interval broadcasts over the output channels.
        tt = np.full((nspline, 1), float(stride1))  # pylint: disable=no-explicit-dtype
        if fine_slice is None:
            fine_slice = slice(0, int((upper - lower) / stride0))
        tt[fine_slice] = stride0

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

        bound_type = float if self.descrpt_type in ("T", "T_TEBD") else int
        self.upper[net] = bound_type(upper)
        self.lower[net] = bound_type(lower)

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

    def _all_excluded(self, ii: int) -> bool:
        """Whether all type pairs involving species ii are excluded."""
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

    def _get_env_mat_range(self, min_nbor_dist: float) -> tuple[np.ndarray, np.ndarray]:
        """Change the embedding net range to sw / min_nbor_dist."""
        sw = self._spline5_switch(min_nbor_dist, self.rcut_smth, self.rcut)
        if self.descrpt_type in ("Atten", "A", "AEbdV2"):
            lower = -self.davg[:, 0] / self.dstd[:, 0]
            upper = ((1 / min_nbor_dist) * sw - self.davg[:, 0]) / self.dstd[:, 0]
        elif self.descrpt_type in ("T", "T_TEBD"):
            # TF flattens the neighbor and component axes. Only the three
            # directional components of each slot enter the dot product.
            mean = self.davg.reshape(self.ntypes, -1, 4)[..., 1:]
            std = self.dstd.reshape(self.ntypes, -1, 4)[..., 1:]
            # The raw vector has norm at most sw / r. Scaling stretches it
            # by at most 1 / min(std), and centering shifts it by -mean / std.
            # The squared maximum norm bounds every pair by Cauchy-Schwarz.
            radius = sw / (min_nbor_dist * np.min(std, axis=-1))
            radius += np.linalg.norm(mean / std, axis=-1)
            upper = np.square(np.max(radius, axis=1))
            lower = -upper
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
