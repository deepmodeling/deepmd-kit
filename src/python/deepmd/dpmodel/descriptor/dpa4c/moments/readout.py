# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed invariant readout for degree-wise DPA4C moments."""

from __future__ import (
    annotations,
)

import itertools
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.dpmodel.nn.state.module import (
    Module,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4c.embedding.mlp import (
    deserialize_projection,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.aggregation import (
    degree_offsets,
    derive_degree_channels,
    validate_degree_channels,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.bispectrum import (
    build_bispectrum_layout,
    contract_bispectrum,
    derive_bispectrum_ranks,
)
from deepmd.dpmodel.descriptor.dpa4c.moments.gram import (
    half_gram,
    half_gram_layout,
    orthonormal_columns,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    packed_l2_to_stf,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)


class InvariantReadout(Module):
    """Contract degree-wise moments into fixed O(3)-invariant features.

    Each non-scalar degree with multiple channels passes through a
    full-width residual channel map. The aligned moments enter three fixed
    contractions, the exact channel Gram of every non-scalar
    degree, a Cartesian bispectrum over every O(3)-even degree triple, and the
    projected quartic ``|Q_b v_a|^2``. The scalar moments are prepended
    unchanged.

    Parameters
    ----------
    channels
        Scalar degree-zero channel width.
    lmax
        Maximum angular degree.
    degree_channels
        Explicit widths for all degrees, overriding ``channels`` and ``lmax``.
    precision
        Parameter precision.
    trainable
        Whether the channel-alignment and probe projections are trainable.
    seed
        Random seed reserved for the readout.
    """

    def __init__(
        self,
        channels: int,
        lmax: int,
        *,
        degree_channels: Sequence[int] | None = None,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
    ) -> None:
        super().__init__()
        self.custom_degree_channels = degree_channels is not None
        self.degree_channels = (
            validate_degree_channels(degree_channels)
            if degree_channels is not None
            else derive_degree_channels(channels, lmax)
        )
        self.bispectrum_ranks = derive_bispectrum_ranks(self.degree_channels)
        self.channels = int(self.degree_channels[0])
        self.lmax = len(self.degree_channels) - 1
        self.precision = str(precision)
        self.trainable = bool(trainable)
        dtype = PRECISION_DICT[self.precision]
        self.degree_offsets = degree_offsets(self.degree_channels)

        # === Step 1. Degree-local full channel alignment ===
        # Align every non-scalar degree whose width exceeds 1. For standard
        # derived profiles (width == 1 for l >= 3), this builds identical
        # layers for degrees 1 and 2 only.
        alignment_seed = child_seed(seed, 0)
        self.channel_alignment = ModuleList([])
        self._aligned_degrees: tuple[int, ...] = tuple(
            degree
            for degree in range(1, self.lmax + 1)
            if self.degree_channels[degree] > 1
        )
        for degree in self._aligned_degrees:
            width = self.degree_channels[degree]
            self.channel_alignment.append(
                NativeLayer(
                    width,
                    width,
                    bias=False,
                    resnet=True,
                    precision=self.precision,
                    seed=child_seed(alignment_seed, degree),
                    trainable=self.trainable,
                )
            )

        # === Step 2. Exact Gram layout ===
        # Only the upper triangle is emitted. Scaling the strict off-diagonal
        # by sqrt(2) makes the half-vectorization Frobenius isometric.
        gram_index_parts = []
        gram_scale_parts = []
        gram_offsets = [0]
        for width in self.degree_channels[1:]:
            index, scale = half_gram_layout(width, dtype)
            gram_index_parts.append(index)
            gram_scale_parts.append(scale)
            gram_offsets.append(gram_offsets[-1] + index.size)
        set_buffer(self, "gram_index", np.concatenate(gram_index_parts))
        set_buffer(self, "gram_scale", np.concatenate(gram_scale_parts))
        self.gram_offsets = tuple(gram_offsets)

        # === Step 3. Bispectrum layout and low-rank probes ===
        layout = build_bispectrum_layout(
            self.lmax,
            self.bispectrum_ranks,
        )
        self.degree_triples = layout.degree_triples
        self.coupling_offsets = layout.coupling_offsets
        self.probe_offsets = layout.probe_offsets
        set_buffer(self, "bispectrum_coupling", layout.coupling.astype(dtype))
        set_buffer(self, "probe_index", layout.probe_index)
        set_buffer(self, "probe_scale", layout.probe_scale.astype(dtype))

        # Equal widths need no projection. Otherwise the probes start
        # orthonormal when the input has enough channels. A narrower input
        # requires one unit vector per probe to preserve the contraction layout.
        probe_seed = child_seed(seed, 1)
        self.probe_projections = ModuleList([])
        for degree, (width, rank) in enumerate(
            zip(self.degree_channels[1:], self.bispectrum_ranks, strict=True),
            start=1,
        ):
            if rank == width:
                self.probe_projections.append(None)
                continue
            degree_seed = child_seed(probe_seed, degree)
            projection = NativeLayer(
                width,
                rank,
                bias=False,
                precision=self.precision,
                seed=degree_seed,
                trainable=self.trainable,
            )
            # The projection weights are overwritten below, so the basis draw
            # reuses the same child seed to stay reproducible.
            weight = orthonormal_columns(
                width,
                rank,
                np.random.default_rng(degree_seed),
                dtype,
            )
            projection.set_weight("w", weight)
            self.probe_projections.append(projection)

        self.bispectrum_dim = layout.dim_out
        self.quartic_dim = self.bispectrum_ranks[0] * self.bispectrum_ranks[1]

    def aligned_blocks(self, moments: Any) -> list[Any]:
        """Unpack degree blocks ``[X^(0), X^(1), ...]`` and apply channel alignment."""
        xp = array_api_compat.array_namespace(moments)
        blocks = [
            xp.reshape(
                moments[
                    :,
                    self.degree_offsets[degree] : self.degree_offsets[degree + 1],
                ],
                (moments.shape[0], 2 * degree + 1, self.degree_channels[degree]),
            )
            for degree in range(self.lmax + 1)
        ]
        for degree, projection in zip(
            self._aligned_degrees, self.channel_alignment, strict=True
        ):
            blocks[degree] = projection(blocks[degree])
        return blocks

    def call(self, moments: Any) -> Any:
        """Build invariant features from flat degree-wise moments.

        The output concatenates the scalar moments, the exact aligned Grams in
        degree order, the bispectrum in degree-triple order, and the projected
        quartic.

        Parameters
        ----------
        moments
            Flat moment tensor with shape ``(N, S)``, where
            ``S = sum((2 * l + 1) * degree_channels[l])``.

        Returns
        -------
        Any
            Invariant features with shape ``(N, get_dim_out())``.
        """
        xp = array_api_compat.array_namespace(moments)
        aligned = self.aligned_blocks(moments)
        projected = [
            block if projection is None else projection(block)
            for projection, block in zip(
                self.probe_projections,
                aligned[1:],
                strict=True,
            )
        ]
        bispectrum, quartic = self.build_bispectrum(projected, xp)
        return xp.concat(
            [
                aligned[0][:, 0, :],
                *self.build_grams(aligned, xp),
                *bispectrum,
                quartic,
            ],
            axis=-1,
        )

    def build_grams(self, blocks: list[Any], xp: Any) -> list[Any]:
        """Build Frobenius-isometric exact channel Grams.

        Parameters
        ----------
        blocks
            Aligned degree blocks. Entry ``l`` has shape
            ``(N, 2 * l + 1, degree_channels[l])``.
        xp
            Array namespace associated with ``blocks``.

        Returns
        -------
        list[Any]
            Upper-triangular Gram blocks for degrees one through ``lmax``.
        """
        return [
            half_gram(block, self.gram_index[start:end], self.gram_scale[start:end], xp)
            for block, (start, end) in zip(
                blocks[1:], itertools.pairwise(self.gram_offsets), strict=True
            )
        ]

    def build_bispectrum(
        self,
        projected: list[Any],
        xp: Any,
    ) -> tuple[list[Any], Any]:
        """Contract projected moments with fixed Cartesian Gaunt tensors.

        Parameters
        ----------
        projected
            Probe-projected degree blocks. Entry ``l - 1`` has shape
            ``(N, 2 * l + 1, bispectrum_ranks[l - 1])``.
        xp
            Array namespace associated with ``projected``.

        Returns
        -------
        bispectrum
            Independent cubic contractions grouped by degree triple.
        quartic
            Projected ``|Q_b v_a|^2`` values with shape ``(N, K_2 * K_1)``.
        """
        device = array_api_compat.device(projected[0])
        coupling = xp_asarray_nodetach(
            xp,
            self.bispectrum_coupling,
            dtype=projected[0].dtype,
            device=device,
        )
        probe_index = xp_asarray_nodetach(
            xp,
            self.probe_index,
            device=device,
        )
        probe_scale = xp_asarray_nodetach(
            xp,
            self.probe_scale,
            device=device,
        )
        # The 112 triple shares its matrix-vector intermediate with the
        # quartic, so it is contracted in closed form rather than through the
        # generic Gaunt path.
        parts = []
        bispectrum_112, quartic = self.contract_vector_tensor(
            projected[0],
            projected[1],
            xp,
        )
        for triple_index, degrees in enumerate(self.degree_triples):
            degree_1, degree_2, degree_3 = degrees
            if degrees == (1, 1, 2):
                full = bispectrum_112
            else:
                coupling_start, coupling_end = self.coupling_offsets[
                    triple_index : triple_index + 2
                ]
                full = contract_bispectrum(
                    xp.reshape(
                        coupling[coupling_start:coupling_end],
                        (2 * degree_1 + 1, 2 * degree_2 + 1, 2 * degree_3 + 1),
                    ),
                    projected[degree_1 - 1],
                    projected[degree_2 - 1],
                    projected[degree_3 - 1],
                    xp,
                )
            probe_start, probe_end = self.probe_offsets[triple_index : triple_index + 2]
            parts.append(
                xp.take(full, probe_index[probe_start:probe_end], axis=1)
                * probe_scale[None, probe_start:probe_end]
            )
        return parts, quartic

    def contract_vector_tensor(
        self,
        vector: Any,
        packed_tensor: Any,
        xp: Any,
    ) -> tuple[Any, Any]:
        r"""Contract the ``112`` triple and reuse ``Q_b v_a`` for the quartic.

        Both outputs are built from the same matrix-vector intermediate
        :math:`Q_bv_a`, so the quartic costs one extra reduction rather than a
        second contraction.

        Parameters
        ----------
        vector
            Degree-one probes with shape ``(N, 3, K_1)``.
        packed_tensor
            Degree-two probes with shape ``(N, 5, K_2)``.
        xp
            Array namespace associated with the probes.

        Returns
        -------
        bispectrum_112
            Full ordered cubic contractions with shape ``(N, K_1 * K_1 * K_2)``.
        quartic
            Values :math:`|Q_bv_a|^2` with shape ``(N, K_2 * K_1)``.
        """
        n_nodes = vector.shape[0]
        vector_rank = vector.shape[-1]
        tensor_rank = packed_tensor.shape[-1]
        vectors = xp.permute_dims(vector, (0, 2, 1))
        tensors = packed_l2_to_stf(xp.permute_dims(packed_tensor, (0, 2, 1)))
        tensor_vector = xp.reshape(
            xp.matmul(
                tensors[:, :, None, :, :],
                vectors[:, None, :, :, None],
            ),
            (n_nodes, tensor_rank, vector_rank, 3),
        )
        full = xp.matmul(
            vectors[:, None, :, :],
            xp.permute_dims(tensor_vector, (0, 1, 3, 2)),
        )
        full = xp.reshape(
            xp.permute_dims(full, (0, 2, 3, 1)),
            (n_nodes, vector_rank * vector_rank * tensor_rank),
        )
        # The unit-Frobenius 112 Gaunt tensor in this Cartesian convention is
        # exactly -v_left^T Q v_right / sqrt(5).
        full = full * (-1.0 / math.sqrt(5.0))
        quartic = xp.reshape(
            xp.sum(tensor_vector * tensor_vector, axis=-1),
            (n_nodes, tensor_rank * vector_rank),
        )
        return full, quartic

    def calibration_accumulator(self) -> GeometricCalibrationAccumulator:
        """Create a streaming accumulator for symmetry-aware calibration bounds."""
        return GeometricCalibrationAccumulator(self)

    def get_dim_out(self) -> int:
        """Return the geometric output width.

        Returns
        -------
        int
            Scalar moments, aligned exact Grams, bispectrum probes, and the
            projected quartic.
        """
        return (
            self.channels
            + int(self.gram_index.shape[0])
            + self.bispectrum_dim
            + self.quartic_dim
        )

    def serialize(self) -> dict[str, Any]:
        """Serialize the invariant readout.

        Returns
        -------
        dict[str, Any]
            Versioned readout configuration and trainable projections.
        """
        data: dict[str, Any] = {
            "@class": "InvariantReadout",
            "@version": 2 if self.custom_degree_channels else 1,
            "channels": self.channels,
            "lmax": self.lmax,
            "precision": self.precision,
            "trainable": self.trainable,
            "channel_alignment": [
                projection.serialize() for projection in self.channel_alignment
            ],
            "probe_projections": [
                None if projection is None else projection.serialize()
                for projection in self.probe_projections
            ],
        }
        if self.custom_degree_channels:
            data["degree_channels"] = list(self.degree_channels)
        return data

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> InvariantReadout:
        """Deserialize an :class:`InvariantReadout`.

        Parameters
        ----------
        data
            Versioned dictionary produced by :meth:`serialize`.

        Returns
        -------
        InvariantReadout
            Reconstructed readout with restored projections.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        if data.pop("@class") != "InvariantReadout":
            raise ValueError("Invalid serialized class for InvariantReadout")
        alignment = data.pop("channel_alignment")
        probes = data.pop("probe_projections")
        obj = cls(**data)
        for name, records in (
            ("channel_alignment", alignment),
            ("probe_projections", probes),
        ):
            layers_to_load = getattr(obj, name)
            if len(records) != len(layers_to_load):
                raise ValueError(
                    f"Invalid projection count for InvariantReadout.{name}."
                )
            loaded = [
                deserialize_projection(
                    layer, record, f"InvariantReadout.{name}.{index}"
                )
                for index, (layer, record) in enumerate(
                    zip(layers_to_load, records, strict=True)
                )
            ]
            setattr(obj, name, ModuleList(loaded))
        return obj


class GeometricCalibrationAccumulator:
    """Track per-degree moment norms and incoherent scales during calibration.

    For unit-normalized Cartesian harmonics ``||B_l(u)||_2 == 1``, the
    isotropic expectation of ``||X^(l)_c||_2^2`` equals the normalized sum of
    squared edge weights, while the normalized L1 edge sum bounds floating-point
    cancellation residuals when point-group symmetry annihilates a degree.
    """

    def __init__(self, readout: InvariantReadout) -> None:
        self._readout = readout
        self._count = 0
        align_map = dict(
            zip(readout._aligned_degrees, readout.channel_alignment, strict=True)
        )
        self._align_matrices: list[np.ndarray | None] = [None]
        for degree in range(1, readout.lmax + 1):
            layer = align_map.get(degree)
            if layer is None:
                self._align_matrices.append(None)
            else:
                width = readout.degree_channels[degree]
                weight = to_numpy_array(layer.w).astype(np.float64, copy=False)
                self._align_matrices.append(np.eye(width, dtype=np.float64) + weight)
        self._probe_matrices: list[np.ndarray | None] = [
            None
            if projection is None
            else to_numpy_array(projection.w).astype(np.float64, copy=False)
            for projection in readout.probe_projections
        ]
        self._aligned_sq = [
            np.zeros(width, dtype=np.float64) for width in readout.degree_channels
        ]
        self._projected_sq = [
            np.zeros(rank, dtype=np.float64) for rank in readout.bispectrum_ranks
        ]
        self._s0_sq = np.zeros(readout.degree_channels[0], dtype=np.float64)
        self._l0_sq = np.zeros(readout.degree_channels[0], dtype=np.float64)
        # Each non-scalar degree uses a prefix of the same edge amplitudes.
        # Explicit profiles can assign the widest prefix to any degree.
        angular_width = max(readout.degree_channels[1:])
        self._sp_sq = np.zeros(angular_width, dtype=np.float64)
        self._lp_sq = np.zeros(angular_width, dtype=np.float64)

    def observe(
        self,
        moments: Any,
        dst: Any,
        amplitude: Any,
        envelope: Any,
        divisors: Any,
    ) -> None:
        """Accumulate one calibration frame's moments and incoherent edge norms."""
        moments = np.asarray(to_numpy_array(moments), dtype=np.float64)
        n_nodes = moments.shape[0]
        if n_nodes == 0:
            return
        dst_idx = to_numpy_array(dst).astype(np.int64, copy=False)
        amp = to_numpy_array(amplitude).astype(np.float64, copy=False)
        env = to_numpy_array(envelope).astype(np.float64, copy=False)
        div = to_numpy_array(divisors).astype(np.float64, copy=False)

        readout = self._readout
        c0, angular_width = self._s0_sq.size, self._sp_sq.size
        s0_sq = np.zeros((n_nodes, c0), dtype=np.float64)
        l0 = np.zeros((n_nodes, c0), dtype=np.float64)
        sp_sq = np.zeros((n_nodes, angular_width), dtype=np.float64)
        lp = np.zeros((n_nodes, angular_width), dtype=np.float64)
        np.add.at(s0_sq, dst_idx, amp * amp)
        np.add.at(l0, dst_idx, np.abs(amp))
        ang = amp[:, :angular_width] * env[:, None]
        np.add.at(sp_sq, dst_idx, ang * ang)
        np.add.at(lp, dst_idx, np.abs(ang))
        s0_sq /= div[:, :1] ** 2
        l0_sq = (l0 / div[:, :1]) ** 2
        sp_sq /= div[:, 1:] ** 2
        lp_sq = (lp / div[:, 1:]) ** 2

        self._count += n_nodes
        self._s0_sq += s0_sq.sum(axis=0)
        self._l0_sq += l0_sq.sum(axis=0)
        self._sp_sq += sp_sq.sum(axis=0)
        self._lp_sq += lp_sq.sum(axis=0)

        scalar = moments[:, :c0]
        self._aligned_sq[0] += np.sum(scalar * scalar, axis=0)
        for degree in range(1, readout.lmax + 1):
            start, end = readout.degree_offsets[degree : degree + 2]
            width = readout.degree_channels[degree]
            block = moments[:, start:end].reshape(n_nodes, 2 * degree + 1, width)
            align = self._align_matrices[degree]
            aligned = block if align is None else block @ align
            self._aligned_sq[degree] += np.sum(aligned * aligned, axis=(0, 1))
            probe = self._probe_matrices[degree - 1]
            projected = aligned if probe is None else aligned @ probe
            self._projected_sq[degree - 1] += np.sum(projected * projected, axis=(0, 1))

    def bounds(self, eps: float, rel_tol: float) -> tuple[np.ndarray, np.ndarray]:
        """Return per-coordinate noise floors and physical incoherent scales."""
        readout = self._readout
        count = max(self._count, 1)
        s0 = np.sqrt(self._s0_sq / count)
        l0 = np.sqrt(self._l0_sq / count)
        sp = np.sqrt(self._sp_sq / count)
        lp = np.sqrt(self._lp_sq / count)

        aligned_rms = [np.sqrt(sq / count) for sq in self._aligned_sq]
        proj_rms = [np.sqrt(sq / count) for sq in self._projected_sq]

        aligned_s: list[np.ndarray] = [s0]
        aligned_l: list[np.ndarray] = [l0]
        proj_s: list[np.ndarray] = []
        proj_l: list[np.ndarray] = []
        for degree in range(1, readout.lmax + 1):
            width = readout.degree_channels[degree]
            s_in, l_in = sp[:width], lp[:width]
            align = self._align_matrices[degree]
            if align is None:
                s_cur, l_cur = s_in, l_in
            else:
                s_cur = np.sqrt(((s_in[:, None] ** 2) * (align**2)).sum(axis=0))
                l_cur = l_in @ np.abs(align)
            aligned_s.append(s_cur)
            aligned_l.append(l_cur)
            probe = self._probe_matrices[degree - 1]
            if probe is None:
                proj_s.append(s_cur)
                proj_l.append(l_cur)
            else:
                proj_s.append(np.sqrt(((s_cur[:, None] ** 2) * (probe**2)).sum(axis=0)))
                proj_l.append(l_cur @ np.abs(probe))

        deg_aligned = [
            rms <= np.maximum(eps, rel_tol * bound)
            for rms, bound in zip(aligned_rms, aligned_l, strict=True)
        ]
        deg_proj = [
            rms <= np.maximum(eps, rel_tol * bound)
            for rms, bound in zip(proj_rms, proj_l, strict=True)
        ]

        gram_index = to_numpy_array(readout.gram_index)
        gram_scale = to_numpy_array(readout.gram_scale).astype(np.float64, copy=False)
        probe_index = to_numpy_array(readout.probe_index)
        probe_scale = to_numpy_array(readout.probe_scale).astype(np.float64, copy=False)

        floor_parts = [
            np.where(deg_aligned[0], np.inf, np.maximum(eps, rel_tol * aligned_l[0]))
        ]
        fallback_parts = [aligned_s[0]]

        for degree in range(1, readout.lmax + 1):
            width = readout.degree_channels[degree]
            start, end = readout.gram_offsets[degree - 1 : degree + 1]
            idx = gram_index[start:end]
            scale = gram_scale[start:end]
            row, col = np.divmod(idx, width)
            degenerate = deg_aligned[degree][row] | deg_aligned[degree][col]
            noise = np.maximum(
                eps,
                rel_tol * scale * aligned_rms[degree][row] * aligned_rms[degree][col],
            )
            floor_parts.append(np.where(degenerate, np.inf, noise))
            factor = np.where(row == col, 1.0, scale / math.sqrt(2 * degree + 1))
            fallback_parts.append(
                factor * aligned_s[degree][row] * aligned_s[degree][col]
            )

        for triple_index, (d1, d2, d3) in enumerate(readout.degree_triples):
            start, end = readout.probe_offsets[triple_index : triple_index + 2]
            idx = probe_index[start:end]
            scale = probe_scale[start:end]
            ranks = (
                readout.bispectrum_ranks[d1 - 1],
                readout.bispectrum_ranks[d2 - 1],
                readout.bispectrum_ranks[d3 - 1],
            )
            i1, i2, i3 = np.unravel_index(idx, ranks)
            degenerate = (
                deg_proj[d1 - 1][i1] | deg_proj[d2 - 1][i2] | deg_proj[d3 - 1][i3]
            )
            noise = np.maximum(
                eps,
                rel_tol
                * scale
                * proj_rms[d1 - 1][i1]
                * proj_rms[d2 - 1][i2]
                * proj_rms[d3 - 1][i3],
            )
            floor_parts.append(np.where(degenerate, np.inf, noise))
            denom = math.sqrt((2 * d1 + 1) * (2 * d2 + 1) * (2 * d3 + 1))
            fallback_parts.append(
                scale
                * proj_s[d1 - 1][i1]
                * proj_s[d2 - 1][i2]
                * proj_s[d3 - 1][i3]
                / denom
            )

        q_deg = (deg_proj[1][:, None] | deg_proj[0][None, :]).reshape(-1)
        q_noise = np.maximum(
            eps,
            rel_tol
            * ((proj_rms[1][:, None] ** 2) * (proj_rms[0][None, :] ** 2)).reshape(-1),
        )
        floor_parts.append(np.where(q_deg, np.inf, q_noise))
        # For independent isotropic vectors v_a and STF matrices Q_b,
        # E[||Q_b v_a||_2^2] = (1/3) * E[||Q_b||_F^2] * E[||v_a||_2^2].
        fallback_parts.append(
            (
                (1.0 / 3.0) * (proj_s[1][:, None] ** 2) * (proj_s[0][None, :] ** 2)
            ).reshape(-1)
        )
        return np.concatenate(floor_parts), np.concatenate(fallback_parts)
