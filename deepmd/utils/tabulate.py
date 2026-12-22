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


def _region_alignment_tol(
    start: np.floating,
    end: np.floating,
    stride: np.floating,
    dtype: np.dtype,
) -> float:
    """Return floating-point tolerance for matching a region's upper boundary.

    Scale rounding slack with the region width rather than the coordinate
    origin so shifted intervals (for example ``[10000, 10001]`` in ``float32``)
    cannot inflate the tolerance past a stride, and cap it at a small fraction
    of ``stride`` so genuinely misaligned grids are rejected even on very wide
    regions.
    """
    width = max(0.0, float(end) - float(start))
    stride_f = abs(float(stride))
    eps = float(np.finfo(dtype).eps)
    return min(4.0 * eps * max(width, stride_f), 1e-2 * stride_f)


def _is_region_aligned(
    start: np.floating,
    end: np.floating,
    stride: np.floating,
    dtype: np.dtype,
) -> bool:
    """Return whether ``int((end - start) / stride)`` lands on ``end`` in ``dtype``."""
    if end <= start:
        return True
    fp = dtype.type
    if (
        not np.isfinite(float(start))
        or not np.isfinite(float(end))
        or not np.isfinite(float(stride))
        or stride <= fp(0.0)
    ):
        return False
    ratio = fp((end - start) / stride)
    if (
        not np.isfinite(float(ratio))
        or ratio < fp(0.0)
        or float(ratio) > float(np.iinfo(np.int32).max)
    ):
        return False
    count = int(ratio)
    if count <= 0:
        return False
    # Compare against the region width directly rather than rounding
    # ``start + count * stride`` in ``dtype`` so large coordinate offsets do not
    # mask sub-ULP-of-origin residuals (e.g. [2500, 2501] with stride 0.0009).
    width = float(end) - float(start)
    return abs(width - count * float(stride)) <= _region_alignment_tol(
        start, end, stride, dtype
    )


def _resolve_aligned_stride(
    regions: list[tuple[float, float]],
    stride: float,
    dtype: np.dtype,
) -> float:
    """Resolve a mathematically divisible stride against IEEE-754 upward rounding.

    Standard decimal strides such as ``0.001`` in ``float32`` (or ``0.07`` in
    ``float64``) round slightly *above* the exact decimal value in binary
    floating point, causing the native C++/CUDA locator's truncation
    ``int((end - start) / stride)`` to fall one interval short even when
    ``end - start`` is an exact integer multiple of ``stride`` (for example,
    ``1.0f / 0.001f == 999.99994f`` truncates to ``999`` instead of ``1000``).

    When every non-empty region in ``regions`` is genuinely divisible by the
    requested ``stride`` yet fails alignment due to upward rounding in ``dtype``,
    stepping down by 1 ULP in ``dtype`` yields the largest representable stride
    strictly below the exact decimal value. That restores consistent
    producer/consumer interval ownership across all unchanged native and Array
    API consumers without reinterpreting legacy serialized tables. Genuinely
    non-divisible strides (such as ``0.009`` on ``[0, 1]``) are returned
    unchanged so ``_validate_region_alignment`` rejects them.
    """
    fp = dtype.type
    stride_fp = fp(stride)
    if not np.isfinite(float(stride_fp)) or stride_fp <= fp(0.0):
        return float(stride)
    nonempty = [
        (fp(start), fp(end))
        for start, end in regions
        if np.isfinite(float(start)) and np.isfinite(float(end)) and fp(end) > fp(start)
    ]
    if not nonempty:
        return float(stride)
    if all(_is_region_aligned(start, end, stride_fp, dtype) for start, end in nonempty):
        return float(stride)

    stride_down = np.nextafter(stride_fp, fp(0.0), dtype=fp)
    if not np.isfinite(float(stride_down)) or stride_down <= fp(0.0):
        return float(stride)
    for start, end in nonempty:
        if not _is_region_aligned(start, end, stride_down, dtype):
            return float(stride)
        count = int(fp((end - start) / stride_down))
        # Verify the region width is genuinely divisible by the requested stride
        # before accepting the 1-ULP downward step.
        width = float(end) - float(start)
        if abs(width - count * float(stride)) > _region_alignment_tol(
            start, end, stride_fp, dtype
        ):
            return float(stride)
    log.info(
        "Adjusted tabulation stride %.17g -> %.17g (-1 ULP in %s) so native "
        "locator truncation preserves exact region interval counts.",
        float(stride),
        float(stride_down),
        dtype.name,
    )
    return float(stride_down)


def _validate_region_alignment(
    start: np.floating,
    end: np.floating,
    stride: np.floating,
    count: int,
    region_name: str,
    dtype: np.dtype,
) -> None:
    """Validate that a non-final region aligns with the native row locator.

    The native C++/CUDA locators start the next region at the truncated row
    index ``int((end - start) / stride)`` in ``dtype`` precision.  If
    ``start + count * stride`` does not land on ``end`` (for example,
    ``lower=0, upper=1, stride0=0.009`` yields ``count=111`` ending at
    ``0.999``), inputs in the leftover gap ``[start + count * stride, end)``
    collide with the first row of the next region.  Reject such grids at
    compression time rather than emitting a misaligned table.
    """
    if end <= start:
        return
    width = float(end) - float(start)
    covered = count * float(stride)
    tol = _region_alignment_tol(start, end, stride, dtype)
    if count <= 0 or abs(width - covered) > tol:
        region_end = float(start) + covered
        raise ValueError(
            f"Unsupported tabulation grid for {region_name} region "
            f"[{float(start)}, {float(end)}] with stride {float(stride)} in "
            f"{dtype.name}: native locator truncates to {count} intervals "
            f"ending at {region_end} instead of {float(end)}. "
            "Choose a stride that evenly divides the region width in "
            f"{dtype.name} precision."
        )


def _build_tabulate_grid(
    lower: float,
    upper: float,
    max_val: float,
    stride0: float,
    stride1: float,
    symmetric_range: bool,
    dtype: Any,
) -> tuple[np.ndarray, int, int, int]:
    """Build spline knots and row counts aligned with the native row locators.

    Validates that every non-final region width evenly divides by its stride
    in ``dtype`` precision (preventing boundary row collisions under
    ``locate_xx`` / ``locate_xx_se_t``) and constructs uniformly spaced knots
    for each region so every spline interval ``[xx[k], xx[k + 1]]`` matches
    both the native locator's row origin and step width ``tt[k]``.

    Returns
    -------
    tuple[np.ndarray, int, int, int]
        ``(xx, nspline, lower_count, middle_count)`` with ``len(xx) == nspline + 1``.
    """
    np_dtype = np.dtype(dtype)
    fp = np_dtype.type
    lower_val = fp(lower)
    upper_val = fp(upper)
    max_fp = fp(max_val)
    stride0_val = fp(stride0)
    stride1_val = fp(stride1)
    min_val = fp(-max_fp) if symmetric_range else lower_val

    if not all(
        np.isfinite(float(v))
        for v in (min_val, lower_val, upper_val, max_fp, stride0_val, stride1_val)
    ):
        raise ValueError("Tabulation bounds and strides must be finite.")
    if stride0_val <= fp(0.0) or stride1_val <= fp(0.0):
        raise ValueError("Tabulation strides must be positive.")
    if min_val > lower_val or lower_val > upper_val or upper_val > max_fp:
        bound_order = (
            "-max <= lower <= upper <= max"
            if symmetric_range
            else "lower <= upper <= max"
        )
        raise ValueError(
            f"Tabulation bounds must satisfy {bound_order} "
            f"(got lower={float(lower_val)}, upper={float(upper_val)}, max={float(max_fp)})."
        )
    if (
        (float(lower_val) - float(min_val))
        + (float(upper_val) - float(lower_val))
        + (float(max_fp) - float(upper_val))
    ) <= 0.0:
        raise ValueError("Tabulation bounds must span at least one interval.")

    lower_count = int(fp((lower_val - min_val) / stride1_val)) if symmetric_range else 0
    middle_count = int(fp((upper_val - lower_val) / stride0_val))

    if symmetric_range:
        _validate_region_alignment(
            min_val, lower_val, stride1_val, lower_count, "lower coarse", np_dtype
        )
    _validate_region_alignment(
        lower_val, upper_val, stride0_val, middle_count, "fine", np_dtype
    )

    nspline = _required_table_rows(
        lower, upper, max_val, stride0, stride1, symmetric_range, np_dtype
    )
    first_upper = lower_count + middle_count
    upper_count = nspline - first_upper
    if upper_count <= 0:
        raise ValueError(
            "Unsupported tabulation grid: upper coarse stride "
            f"{float(stride1_val)} is too small for upper={float(upper_val)} "
            f"in {np_dtype.name} precision."
        )

    parts: list[np.ndarray] = []
    if symmetric_range and lower_count > 0:
        parts.append(min_val + stride1_val * np.arange(lower_count, dtype=np_dtype))
    if middle_count > 0:
        parts.append(lower_val + stride0_val * np.arange(middle_count, dtype=np_dtype))
    # Generate upper_count + 1 uniformly spaced coarse knots starting at upper so
    # even a fractional final interval [upper + k*stride1, max] or extrapolate==1
    # (max == upper) has exact Hermite interval width stride1.
    parts.append(upper_val + stride1_val * np.arange(upper_count + 1, dtype=np_dtype))
    xx = np.concatenate(parts)
    return xx, nspline, lower_count, middle_count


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
        # Effective strides written into table_info after resolving any 1-ULP
        # IEEE-754 upward-rounding truncation in self.data_type.
        self.stride0: float = 0.0
        self.stride1: float = 0.0

    def build(
        self, min_nbor_dist: float, extrapolate: float, stride0: float, stride1: float
    ) -> tuple[dict[str, int], dict[str, int]]:
        r"""Build the tables for model compression.

        Non-final spline regions (``[lower, upper]`` for all descriptors and
        ``[-max, lower]`` for symmetric ``T``/``T_TEBD`` descriptors) must be
        evenly divisible by their strides so the generated knot grid matches the
        native C++/CUDA row locators; genuinely non-divisible grids raise
        ``ValueError``.

        When a mathematically divisible decimal stride rounds slightly upward in
        ``self.data_type`` (for example ``0.001`` in ``float32``), ``build()``
        steps the effective stride down by 1 ULP in ``self.data_type`` and
        exposes the resolved values via ``self.stride0`` and ``self.stride1`` so
        descriptors serialize matching strides into ``table_info``.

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
            symmetric = False
            regions_0 = [(ll, uu)]
            regions_1: list[tuple[float, float]] = []
            specs = [("filter_net", 0, ll, uu)]
        elif self.descrpt_type in ("A", "R"):
            symmetric = False
            regions_0 = []
            regions_1 = []
            specs = []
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
                    regions_0.append((ll, uu))
                    specs.append((net, ii, ll, uu))
        elif self.descrpt_type == "T":
            symmetric = True
            regions_0 = [(lower[ii], upper[ii]) for ii in range(self.ntypes)]
            regions_1 = [
                (-extrapolate * upper[ii], lower[ii]) for ii in range(self.ntypes)
            ]
            specs = []
        elif self.descrpt_type == "T_TEBD":
            # 1. Find the global range [ll, uu] of cos(theta) across all types
            uu = np.max(upper)
            ll = np.min(lower)
            symmetric = True
            regions_0 = [(ll, uu)]
            regions_1 = [(-extrapolate * uu, ll)]
            specs = [("filter_net", 0, ll, uu)]
        else:
            raise RuntimeError("Unsupported descriptor")

        # Resolve effective strides once across all active nets so every net
        # shares one consistent (stride0, stride1) pair in table_config.
        if self.data_type is not None:
            np_dtype = np.dtype(self.data_type)
            resolved_stride0 = _resolve_aligned_stride(regions_0, stride0, np_dtype)
            resolved_stride1 = (
                _resolve_aligned_stride(regions_1, stride1, np_dtype)
                if symmetric
                else float(stride1)
            )
        else:
            resolved_stride0 = float(stride0)
            resolved_stride1 = float(stride1)
        self.stride0 = resolved_stride0
        self.stride1 = resolved_stride1

        if self.descrpt_type == "T":
            grid_all = []
            for ii in range(self.ntypes):
                ll = lower[ii]
                uu = upper[ii]
                grid_all.append(
                    _build_tabulate_grid(
                        ll,
                        uu,
                        extrapolate * uu,
                        resolved_stride0,
                        resolved_stride1,
                        True,
                        self.data_type,
                    )
                )
            idx = 0
            for ii in range(self.ntypes):
                ll = lower[ii]
                uu = upper[ii]
                xx_ii, nspline_ii, lower_count_ii, middle_count_ii = grid_all[ii]
                for jj in range(ii, self.ntypes):
                    net = "filter_" + str(ii) + "_net_" + str(jj)
                    self._build_lower(
                        net,
                        xx_ii,
                        idx,
                        uu,
                        ll,
                        resolved_stride0,
                        resolved_stride1,
                        extrapolate,
                        nspline_ii,
                        lower_count=lower_count_ii,
                        middle_count=middle_count_ii,
                    )
                    idx += 1
        else:
            for net, ii, ll, uu in specs:
                xx, nspline, lower_count, middle_count = _build_tabulate_grid(
                    ll,
                    uu,
                    extrapolate * uu,
                    resolved_stride0,
                    resolved_stride1,
                    symmetric,
                    self.data_type,
                )
                self._build_lower(
                    net,
                    xx,
                    ii,
                    uu,
                    ll,
                    resolved_stride0,
                    resolved_stride1,
                    extrapolate,
                    nspline,
                    lower_count=lower_count,
                    middle_count=middle_count,
                )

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
        stride0: float,
        stride1: float,
        extrapolate: float,
        nspline: int,
        lower_count: int | None = None,
        middle_count: int | None = None,
    ) -> None:
        vv, dd, d2 = self._make_data(xx, idx)
        self.data[net] = np.zeros(
            [nspline, 6 * self.last_layer_size], dtype=self.data_type
        )

        # Match the exact region partition used by the native C++/CUDA locators
        # in self.data_type precision so every row's Hermite interval width tt[k]
        # equals its knot spacing xx[k + 1] - xx[k].
        fp = np.dtype(self.data_type).type
        if lower_count is None or middle_count is None:
            lower_val = fp(lower)
            upper_val = fp(upper)
            max_fp = fp(extrapolate * upper)
            stride0_val = fp(stride0)
            stride1_val = fp(stride1)
            if self.descrpt_type in ("Atten", "A", "AEbdV2", "R"):
                lower_count = 0
                middle_count = int(fp((upper_val - lower_val) / stride0_val))
            elif self.descrpt_type in ("T", "T_TEBD"):
                min_val = fp(-max_fp)
                lower_count = int(fp((lower_val - min_val) / stride1_val))
                middle_count = int(fp((upper_val - lower_val) / stride0_val))
            else:
                raise RuntimeError("Unsupported descriptor")

        # tt.shape: [nspline, self.last_layer_size]
        tt = np.full(
            (nspline, self.last_layer_size), float(fp(stride1)), dtype=np.float64
        )
        tt[lower_count : lower_count + middle_count, :] = float(fp(stride0))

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
