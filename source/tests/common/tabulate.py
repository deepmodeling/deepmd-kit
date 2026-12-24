# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared fixtures and legacy table builders for tabulation validation tests."""

import numpy as np

from deepmd.utils.tabulate import (
    BaseTabulate,
)


class DummyTabulate(BaseTabulate):
    """Minimal concrete BaseTabulate with an analytic two-channel embedding.

    Channel 0 is the identity ``x`` (catches any row-index shift at region
    boundaries immediately); channel 1 is ``tanh(0.3 * x) + 0.1 * x`` (catches
    wrong Hermite step widths at interval midpoints on both sides of each
    fine/coarse boundary).
    """

    def __init__(
        self,
        descrpt_type: str,
        lower: float,
        upper: float,
        data_type: type = np.float64,
        last_layer_size: int = 2,
    ) -> None:
        super().__init__(
            descrpt=None,
            neuron=[last_layer_size],
            type_one_side=True,
            exclude_types=[],
        )
        self.descrpt_type = descrpt_type
        self.ntypes = 1
        self.sel_a = [1]
        self.table_size = 1
        self.data_type = data_type
        self.last_layer_size = last_layer_size
        self._lower_bound = lower
        self._upper_bound = upper

    def _get_env_mat_range(self, min_nbor_dist: float) -> tuple[np.ndarray, np.ndarray]:
        return np.array([self._lower_bound], dtype=np.float64), np.array(
            [self._upper_bound], dtype=np.float64
        )

    @staticmethod
    def eval_embedding(xx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the two-channel analytic embedding and its first two derivatives."""
        x = np.asarray(xx, dtype=np.float64)
        t = np.tanh(0.3 * x)
        sech2 = 1.0 - t * t
        v0, d1_0, d2_0 = x, np.ones_like(x), np.zeros_like(x)
        v1 = t + 0.1 * x
        d1_1 = 0.3 * sech2 + 0.1
        d2_1 = -0.18 * t * sech2
        vals = np.stack([v0, v1], axis=-1)
        d1 = np.stack([d1_0, d1_1], axis=-1)
        d2 = np.stack([d2_0, d2_1], axis=-1)
        return vals, d1, d2

    def _make_data(
        self, xx: np.ndarray, idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vals, d1, d2 = self.eval_embedding(xx)
        return (
            vals.astype(self.data_type, copy=True),
            d1.astype(self.data_type, copy=True),
            d2.astype(self.data_type, copy=True),
        )

    def _get_descrpt_type(self) -> str:
        return self.descrpt_type

    def _get_layer_size(self) -> int:
        return 1

    def _get_bias(self) -> dict:
        return {}

    def _get_matrix(self) -> dict:
        return {}

    def _convert_numpy_to_tensor(self) -> None:
        self._convert_numpy_float_to_int()


def expected_extrapolated_values(
    xs: np.ndarray, min_bound: float, max_bound: float
) -> np.ndarray:
    """Reference embedding values with C1 linear extrapolation outside [min, max]."""
    vals, _, _ = DummyTabulate.eval_embedding(xs)
    v_min, d_min, _ = DummyTabulate.eval_embedding(np.array([min_bound]))
    v_max, d_max, _ = DummyTabulate.eval_embedding(np.array([max_bound]))
    out = vals.copy()
    low_mask = xs < min_bound
    if np.any(low_mask):
        out[low_mask] = v_min[0] + d_min[0] * (xs[low_mask, None] - min_bound)
    high_mask = xs >= max_bound
    if np.any(high_mask):
        out[high_mask] = v_max[0] + d_max[0] * (xs[high_mask, None] - max_bound)
    return out


def build_legacy_se_a_grid(
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    stride1: float,
    data_type: type,
) -> np.ndarray:
    """Build the legacy non-symmetric SE-A sample grid directly via ``np.arange``.

    Legacy compressed SE-A archives concatenate ``np.arange(lower, upper, stride0)``,
    ``np.arange(upper, extrapolate * upper, stride1)``, and the single endpoint
    ``[extrapolate * upper]`` in ``data_type`` using the raw unadjusted strides
    without grid-alignment checks or stride stepping. This helper intentionally
    stays independent of ``deepmd.utils.tabulate._build_tabulate_grid`` so
    backward-compatibility tests continue exercising the original archive layout.
    """
    xx = np.arange(lower, upper, stride0, dtype=data_type)
    xx = np.append(xx, np.arange(upper, extrapolate * upper, stride1, dtype=data_type))
    return np.append(xx, np.array([extrapolate * upper], dtype=data_type))


def build_legacy_se_a_hermite_table(
    vv: np.ndarray,
    dd: np.ndarray,
    d2: np.ndarray,
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    stride1: float,
    last_layer_size: int,
    data_type: type,
) -> np.ndarray:
    """Assemble fifth-order Hermite coefficients in the legacy SE-A table layout.

    Legacy compressed SE-A tables compute the row count by truncating the sum of
    the raw region ratios ``int((upper - lower) / stride0 + (extrapolate * upper
    - upper) / stride1)`` (omitting an extra high-tail row when
    ``extrapolate == 1``), assign step width ``stride0`` to the first
    ``int((upper - lower) / stride0)`` rows and ``stride1`` to the remaining
    rows, and store six interleaved quintic Hermite coefficients
    ``(a0, a1, a2, a3, a4, a5)`` per output channel in shape
    ``[nspline, 6 * last_layer_size]`` with dtype ``data_type``. Kept
    independent of the aligned grid builder so tests construct genuine legacy
    archives.
    """
    nspline = int((upper - lower) / stride0 + (extrapolate * upper - upper) / stride1)
    coeffs = np.zeros([nspline, 6 * last_layer_size], dtype=data_type)
    tt = np.full((nspline, last_layer_size), stride1, dtype=np.float64)
    tt[: int((upper - lower) / stride0), :] = stride0
    hh = vv[1 : nspline + 1, :last_layer_size] - vv[:nspline, :last_layer_size]

    coeffs[:, : 6 * last_layer_size : 6] = vv[:nspline, :last_layer_size]
    coeffs[:, 1 : 6 * last_layer_size : 6] = dd[:nspline, :last_layer_size]
    coeffs[:, 2 : 6 * last_layer_size : 6] = 0.5 * d2[:nspline, :last_layer_size]
    coeffs[:, 3 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**3)) * (
        20.0 * hh
        - (
            8.0 * dd[1 : nspline + 1, :last_layer_size]
            + 12.0 * dd[:nspline, :last_layer_size]
        )
        * tt
        - (3.0 * d2[:nspline, :last_layer_size] - d2[1 : nspline + 1, :last_layer_size])
        * tt
        * tt
    )
    coeffs[:, 4 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**4)) * (
        -30.0 * hh
        + (
            14.0 * dd[1 : nspline + 1, :last_layer_size]
            + 16.0 * dd[:nspline, :last_layer_size]
        )
        * tt
        + (
            3.0 * d2[:nspline, :last_layer_size]
            - 2.0 * d2[1 : nspline + 1, :last_layer_size]
        )
        * tt
        * tt
    )
    coeffs[:, 5 : 6 * last_layer_size : 6] = (1.0 / (2.0 * tt**5)) * (
        12.0 * hh
        - 6.0
        * (dd[1 : nspline + 1, :last_layer_size] + dd[:nspline, :last_layer_size])
        * tt
        + (d2[1 : nspline + 1, :last_layer_size] - d2[:nspline, :last_layer_size])
        * tt
        * tt
    )
    return coeffs


def build_legacy_dummy_se_a_table(
    lower: float,
    upper: float,
    extrapolate: float,
    stride0: float,
    stride1: float,
    data_type: type,
) -> np.ndarray:
    """Build a two-channel legacy SE-A Hermite table from ``DummyTabulate``.

    Samples the analytic embedding on the legacy ``np.arange`` grid and packs
    ``[nspline, 12]`` quintic Hermite coefficients in ``data_type`` without
    using the aligned grid builder.
    """
    xx = build_legacy_se_a_grid(lower, upper, extrapolate, stride0, stride1, data_type)
    vv, dd, d2 = DummyTabulate.eval_embedding(xx)
    return build_legacy_se_a_hermite_table(
        vv.astype(data_type),
        dd.astype(data_type),
        d2.astype(data_type),
        lower,
        upper,
        extrapolate,
        stride0,
        stride1,
        last_layer_size=2,
        data_type=data_type,
    )
