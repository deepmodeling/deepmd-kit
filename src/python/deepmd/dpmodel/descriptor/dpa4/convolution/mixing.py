# SPDX-License-Identifier: LGPL-3.0-or-later
"""Block linear maps and dynamic radial degree mixing in the reduced SO(2) layout."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    precision_name,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    compact_degree_kernel_blocks,
    compact_degree_kernel_entries,
    resolve_mmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    init_trunc_normal_fan_in_out,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    ARRAY_FUNCTIONS,
    DPA4Functions,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    parameter_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    check_layout,
    read_layer_record,
    restore_parameter_list,
    restore_weights,
)
from deepmd.dpmodel.options.descriptor.dpa4 import (
    radial_mixing,
)
from deepmd.tensors.array_api import (
    statically_compatible_shape,
    to_numpy_array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_matmul,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.tensors.array_api import (
        Array,
    )

__all__ = [
    "DynamicRadialDegreeMixer",
    "SO2Linear",
]


class SO2Linear(Module):
    """
    SO(2)-equivariant linear mixing in the edge-aligned local frame.

    Coefficient layout (m-major, truncated by mmax)
    ------------------------------------------------
    The coefficient axis D_m_trunc is ordered by |m| groups::

        [  m=0: l=0..lmax  |  m=1: (l,-1) then (l,+1)  |  ...  |  m=mmax: ... ]
         |___ lmax+1 ____|   |_______ 2*(lmax) ________|

    Each |m| group is contiguous and contracts independently.

    Block-diagonal weight structure
    -------------------------------
    For column vectors, the map at each focus has shape
    ``(D_m_trunc*Cout, D_m_trunc*Cin)`` and is block-diagonal over |m| groups::

        W = diag[W_m0, B_m1, B_m2, ..., B_mmax]

    - ``W_m0``: unconstrained ``(num_l*Cout, num_l*Cin)`` block for m=0.
      Cross-l mixing is allowed since m=0 coefficients are real scalars.

    - ``B_m`` (|m|>0): SO(2)-constrained 2x2 block coupling (-m, +m) pairs::

          B_m = [ W_u^T , -W_v^T ]     where W_u, W_v are learnable
                [ W_v^T ,  W_u^T ]     (num_l*Cin, num_l*Cout) each.

      This structure is the real-valued form of complex multiplication
      ``(u + iv)(a + ib) = (ua - vb) + i(va + ub)``, which guarantees
      SO(2) equivariance: rotating the input by angle phi around z
      rotates the output by the same angle.

    The implementation right-multiplies row vectors by the transposes of
    these blocks, with input channels first and focus folded into output. Reflection-preserving layers apply the shared real block
    directly. The focus-major layout (F, E, D_m, Cf) keeps the focus stream
    as the batch axis of each contraction.

    ``parity=True`` restricts local maps to the reflection-preserving
    operators required by the native-spin descriptor. The default keeps
    the unconstrained SO(3) parameterization.

    Parameters
    ----------
    lmax
        Maximum spherical harmonic degree.
    mmax
        Maximum SO(2) order (|m|) to mix. If None, defaults to ``lmax``.
    in_channels
        Number of input channels per (l, m) coefficient.
    out_channels
        Number of output channels per (l, m) coefficient.
    n_focus
        Number of independent focus streams. Each stream has its own
        weight matrices; the batched matmul vectorizes over all streams.
    precision
        Parameter precision.
    mlp_bias
        Whether to use bias for l=0 (scalar) components.
    seed
        Random seed for weight initialization.
    trainable
        Whether parameters are trainable.
    """

    def __init__(
        self,
        *,
        lmax: int,
        mmax: int | None = None,
        parity: bool = False,
        in_channels: int,
        out_channels: int,
        n_focus: int = 1,
        precision: str = DEFAULT_PRECISION,
        mlp_bias: bool = False,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__()
        self.parity = bool(parity)
        self.lmax = int(lmax)
        self.trainable = bool(trainable)
        self.mmax = resolve_mmax(self.lmax, mmax)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.n_focus = int(n_focus)
        self.precision = precision
        self.mlp_bias = bool(mlp_bias)
        prec = PRECISION_DICT[self.precision.lower()]

        # Each signed order occupies consecutive rows in the m-major layout.
        blocks = compact_degree_kernel_blocks(self.lmax, self.mmax)
        self._m_ranges = [(row, count) for row, _, count in blocks[1::2]]
        self.reduced_dim = blocks[-1][0] + blocks[-1][2]
        for name, group in (
            ("m0_idx", blocks[:1]),
            ("neg_indices", blocks[1::2]),
            ("pos_indices", blocks[2::2]),
        ):
            rows = [i for row, _, count in group for i in range(row, row + count)]
            set_buffer(self, name, np.asarray(rows, dtype=np.int64))

        # === Step 2. Learnable weight parameters ===
        # weight_m0: folded (num_l*Cin, F*num_l*Cout) storage — (in, out) convention.
        #   Runtime view: (num_l*Cin, F, num_l*Cout).
        #   Cross-l mixing is allowed because m=0 coefficients are real.
        num_m0 = self.lmax + 1
        num_in_m0 = num_m0 * self.in_channels
        num_out_m0 = num_m0 * self.out_channels
        weight_m0 = np.empty((num_in_m0, self.n_focus * num_out_m0), dtype=prec)
        weight_m0_view = weight_m0.reshape(num_in_m0, self.n_focus, num_out_m0)
        for focus_idx in range(self.n_focus):
            init_trunc_normal_fan_in_out(
                weight_m0_view[:, focus_idx, :], child_seed(seed, 1000 + focus_idx)
            )
        set_parameter(
            self,
            "weight_m0",
            weight_m0.astype(prec),
            trainable=self.trainable,
        )
        if self.mlp_bias:
            set_parameter(
                self,
                "bias0",
                np.zeros(self.n_focus * self.out_channels, dtype=prec),
                trainable=self.trainable,
            )
        else:
            self.bias0 = None

        # weight_m[i]: folded (num_l*Cin, F*2*num_l*Cout) storage — (in, out) convention.
        #   Runtime view: (num_l*Cin, F, 2*num_l*Cout).
        #   The factor of 2 comes from storing W_u and W_v concatenated along the
        #   output axis. _weight_blocks() fills the real 2x2 coupling.
        #   Scaling by 1/sqrt(2) compensates for the doubled parameter count.
        #   Reflection-preserving layers store only W_u: W_v couples opposite
        #   reflection parities within each real +/-m pair and is absent.
        weights: list[np.ndarray] = []
        for m, (_, num_l) in enumerate(self._m_ranges, start=1):
            num_in = num_l * self.in_channels
            num_out = (1 if self.parity else 2) * num_l * self.out_channels
            weight = np.empty((num_in, self.n_focus * num_out), dtype=prec)
            weight_view = weight.reshape(num_in, self.n_focus, num_out)
            for focus_idx in range(self.n_focus):
                init_trunc_normal_fan_in_out(
                    weight_view[:, focus_idx, :],
                    child_seed(seed, 2000 + m * 100 + focus_idx),
                )
            # Scale the two independent real components by 1/sqrt(2) at initialization.
            if not self.parity:
                weight *= 1.0 / math.sqrt(2.0)
            weights.append(weight.astype(prec))
        self.weight_m = parameter_list(self, weights, trainable=self.trainable)

        # Include the m=0 block and both signs of every nonzero order.
        self._block_diag_slices = [(0, num_in_m0, 0, num_out_m0)]
        for start, count in self._m_ranges:
            stop = start + 2 * count
            self._block_diag_slices.append(
                (
                    start * self.in_channels,
                    stop * self.in_channels,
                    start * self.out_channels,
                    stop * self.out_channels,
                )
            )

    def call(
        self,
        x: Array,
        bias_factor: Array | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Parameters
        ----------
        x
            Input with shape (F, E, D_m_trunc, Cin), where F is the focus stream
            (the matmul batch axis), E the edge count, and D_m_trunc the
            coefficient dimension of the m-major layout truncated by `mmax`.
        bias_factor
            Optional radial modulation of the scalar bias with shape (F, E, Cout).

        Returns
        -------
        Array
            Output with shape (F, E, D_m_trunc, Cout), where Cout is output channels.
        """
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        if self.parity:
            out = self._parity_linear(x)
        else:
            n_focus, n_edge = x.shape[:2]
            x_flat = xp.reshape(
                x, (n_focus, n_edge, self.reduced_dim * self.in_channels)
            )
            out = xp.reshape(
                self._block_diagonal_matmul(x_flat, functions=functions),
                (n_focus, n_edge, self.reduced_dim, self.out_channels),
            )

        # Only the scalar coefficient admits a bias.
        if self.mlp_bias:
            bias0 = xp.reshape(
                xp_asarray_nodetach(xp, self.bias0[...], device=device),
                (self.n_focus, self.out_channels),
            )
            bias = bias0[:, None, :]
            if bias_factor is not None:
                bias = bias * bias_factor
            out = xp.concat(
                [
                    xp.astype(
                        out[:, :, :1, :] + bias[:, :, None, :], out.dtype, copy=False
                    ),
                    out[:, :, 1:, :],
                ],
                axis=2,
            )
        return out

    def _parity_linear(self, x: Array) -> Array:
        """Apply shared reflection-preserving weights to stacked +/-m rows."""
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        n_focus, n_edge = x.shape[:2]
        weights = self._weight_blocks(xp, device, compact_parity=True)
        blocks = []
        for m, (weight, (start, stop, _, _)) in enumerate(
            zip(weights, self._block_diag_slices, strict=True)
        ):
            first, last = start // self.in_channels, stop // self.in_channels
            signs = 1 if m == 0 else 2
            rows = xp.reshape(
                x[:, :, first:last, :], (n_focus, n_edge * signs, weight.shape[0])
            )
            mixed = xp_matmul(rows, xp.permute_dims(weight, (1, 0, 2)))
            blocks.append(
                xp.reshape(mixed, (n_focus, n_edge, last - first, self.out_channels))
            )
        return xp.concat(blocks, axis=2)

    def _weight_blocks(
        self, xp: Any = None, device: Any = None, *, compact_parity: bool = False
    ) -> list[Array]:
        """Return one (input, focus, output) block per absolute order.

        Compact parity storage omits the repeated real block of a
        reflection-preserving map. Both signs then use the same matrix.
        """
        weight_m0 = self.weight_m0[...]
        if xp is None:
            xp = array_api_compat.array_namespace(weight_m0)
            device = array_api_compat.device(weight_m0)
        weight_m0 = xp_asarray_nodetach(xp, weight_m0, device=device)
        _, rows, _, cols = self._block_diag_slices[0]
        blocks = [xp.reshape(weight_m0, (rows, self.n_focus, cols))]
        for (_, count), weight in zip(self._m_ranges, self.weight_m, strict=True):
            rows = count * self.in_channels
            cols = count * self.out_channels
            neg = xp.reshape(
                xp_asarray_nodetach(xp, weight[...], device=device),
                (rows, self.n_focus, -1),
            )
            if self.parity and compact_parity:
                blocks.append(neg)
                continue
            if self.parity:
                neg = xp.concat((neg, xp.zeros_like(neg)), axis=2)
            # For row vectors, the negative and positive input rows carry
            # [W_u, W_v] and [-W_v, W_u], respectively.
            pos = xp.concat((-neg[:, :, cols:], neg[:, :, :cols]), axis=2)
            blocks.append(xp.concat((neg, pos), axis=0))
        return blocks

    def _build_so2_weight(self, xp: Any = None, device: Any = None) -> Array:
        """Assemble a dense block diagonal matrix for kernels that require it."""
        blocks = self._weight_blocks(xp, device)
        if len(blocks) == 1:
            return blocks[0]
        if xp is None:
            xp = array_api_compat.array_namespace(blocks[0])
            device = array_api_compat.device(blocks[0])
        width = self.reduced_dim * self.out_channels
        rows = []
        for block, (_, _, left, stop) in zip(
            blocks, self._block_diag_slices, strict=True
        ):
            shape = block.shape[:2]
            rows.append(
                xp.concat(
                    (
                        xp.zeros((*shape, left), dtype=block.dtype, device=device),
                        block,
                        xp.zeros(
                            (*shape, width - stop), dtype=block.dtype, device=device
                        ),
                    ),
                    axis=2,
                )
            )
        return xp.concat(rows, axis=0)

    def _block_diagonal_matmul(
        self, x_flat: Array, functions: DPA4Functions = ARRAY_FUNCTIONS
    ) -> Array:
        """Contract independent order blocks with the focus as batch axis."""
        if (operation := functions.layers.get(self)) is not None:
            result = operation(self, x_flat)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(x_flat)
        weights = self._weight_blocks(xp, array_api_compat.device(x_flat))
        return xp.concat(
            [
                xp_matmul(x_flat[:, :, start:stop], xp.permute_dims(w, (1, 0, 2)))
                for w, (start, stop, _, _) in zip(
                    weights, self._block_diag_slices, strict=True
                )
            ],
            axis=-1,
        )

    def serialize(self) -> dict[str, Any]:
        variables = {
            "m0_idx": to_numpy_array(self.m0_idx),
            "pos_indices": to_numpy_array(self.pos_indices),
            "neg_indices": to_numpy_array(self.neg_indices),
            "weight_m0": to_numpy_array(self.weight_m0),
        }
        if self.mlp_bias:
            variables["bias0"] = to_numpy_array(self.bias0)
        for i, w in enumerate(self.weight_m):
            variables[f"weight_m.{i}"] = to_numpy_array(w)
        return {
            "@class": "SO2Linear",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "parity": self.parity,
                "mmax": self.mmax,
                "in_channels": self.in_channels,
                "out_channels": self.out_channels,
                "n_focus": self.n_focus,
                "precision": precision_name(self.precision),
                "mlp_bias": self.mlp_bias,
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": variables,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SO2Linear:
        config, variables = read_layer_record(data, "SO2Linear")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        check_layout(self, variables, "m0_idx", "pos_indices", "neg_indices")
        names = ("weight_m0", "bias0") if self.mlp_bias else ("weight_m0",)
        restore_weights(self, variables, *names)
        restore_parameter_list(self, variables, "weight_m")

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.bias0 is not None:
            yield self.bias0, "adam"


class DynamicRadialDegreeMixer(Module):
    """
    Edge-conditioned degree mixer in the SO(2) reduced local layout.

    The mixer replaces per-degree scalar radial modulation by an edge-conditioned
    degree kernel without channel output mixing:

        degree:
            y[e, l_out, m, c] = sum_l_in W[e, l_in, l_out, |m|] x[e, l_in, m, c]
        degree_channel:
            y[e, l_out, m, c] = sum_l_in W[e, l_in, l_out, |m|, c] x[e, l_in, m, c]

    `mode="degree"` shares W across channels. `mode="degree_channel"` gives each
    channel its own W, optionally with a low-rank channel factorization

        W[e, l_in, l_out, |m|, c] = sum_r U[e, l_in, l_out, |m|, r] B[r, c],

    whose coefficients U are projected from the radial features and whose
    channel basis B is `channel_basis` with shape (rank, C).
    """

    def __init__(
        self,
        *,
        lmax: int,
        mmax: int | None = None,
        channels: int,
        mode: str,
        rank: int = 0,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.trainable = bool(trainable)
        self.mmax = resolve_mmax(self.lmax, mmax)
        self.channels = int(channels)
        if self.channels < 1:
            raise ValueError("`channels` must be positive")
        self.mode, self.rank = radial_mixing(mode, rank)
        if self.mode == "none":
            raise ValueError(
                "A radial mixer requires 'degree' or 'degree_channel' mode"
            )
        self.precision = precision
        prec = PRECISION_DICT[self.precision.lower()]

        self._kernel_blocks = compact_degree_kernel_blocks(self.lmax, self.mmax)
        row, slot, count = self._kernel_blocks[-1]
        self.reduced_dim = row + count
        self.degree_kernel_size = slot + count * count
        self.input_dim = (self.lmax + 1) * self.channels
        self._kernel_width = 1 if self.mode == "degree" else self.rank or self.channels
        self.proj_out_dim = self.degree_kernel_size * self._kernel_width

        weight = np.empty((self.input_dim, self.proj_out_dim), dtype=prec)
        init_trunc_normal_fan_in_out(weight, child_seed(seed, 0))
        set_parameter(self, "weight", weight.astype(prec), trainable=self.trainable)

        if self.mode == "degree_channel" and self.rank > 0:
            channel_basis = np.empty((self.rank, self.channels), dtype=prec)
            init_trunc_normal_fan_in_out(channel_basis, child_seed(seed, 1))
            set_parameter(
                self,
                "channel_basis",
                channel_basis.astype(prec),
                trainable=self.trainable,
            )
        else:
            self.channel_basis = None

        compact_idx, dense_idx = self._build_dense_scatter_indices()
        set_buffer(self, "kernel_compact_index", compact_idx)
        set_buffer(self, "kernel_dense_index", dense_idx)

    def _build_dense_scatter_indices(self) -> tuple[np.ndarray, np.ndarray]:
        entries = compact_degree_kernel_entries(self.lmax, self.mmax)
        # Store dense kernels in matmul layout (out, in) so forward can call
        # bmm/einsum without transposing the degree matrix.
        return (
            np.array([slot for slot, *_ in entries], dtype=np.int64),
            np.array(
                [
                    row_out * self.reduced_dim + row_in
                    for *_, row_in, row_out in entries
                ],
                dtype=np.int64,
            ),
        )

    def _project_radial(self, radial_feat: Array) -> Array:
        xp = array_api_compat.array_namespace(radial_feat)
        device = array_api_compat.device(radial_feat)
        radial_m0 = xp.reshape(radial_feat, (-1, self.input_dim))
        weight = xp_asarray_nodetach(xp, self.weight[...], device=device)
        return xp_matmul(radial_m0, weight)

    def _scatter_degree_kernel(self, compact: Array) -> Array:
        xp = array_api_compat.array_namespace(compact)
        device = array_api_compat.device(compact)
        n_edge = compact.shape[0]
        compact_index = xp_asarray_nodetach(
            xp, self.kernel_compact_index[...], device=device
        )
        dense_index = xp_asarray_nodetach(
            xp, self.kernel_dense_index[...], device=device
        )
        # Scatter compact slots into (l_out, l_in) rows. Rank and channel
        # axes stay contiguous, and both signs of an order read the same slot.
        tail = compact.shape[2:]
        swap = (1, 0, *range(2, compact.ndim))
        source = xp.take(compact, compact_index, axis=1)
        dense = xp.zeros(
            (self.reduced_dim**2, n_edge, *tail), dtype=compact.dtype, device=device
        )
        dense = xp_add_at(dense, dense_index, xp.permute_dims(source, swap))
        return xp.reshape(
            xp.permute_dims(dense, swap),
            (n_edge, self.reduced_dim, self.reduced_dim, *tail),
        )

    def call(
        self,
        x_local: Array,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Parameters
        ----------
        x_local
            Local reduced features with shape (E, D_m, C_wide).
        radial_feat
            Invariant radial/type features with shape (E, lmax+1, C_wide).
            In a reduced m-major layout, the first block contains these
            same features, one row per degree.
        """
        xp = array_api_compat.array_namespace(x_local)
        if x_local.ndim != 3 or radial_feat.ndim != 3:
            raise ValueError("DynamicRadialDegreeMixer inputs must have rank 3")
        radial_shape = (x_local.shape[0], self.lmax + 1, self.channels)
        if not statically_compatible_shape(radial_feat.shape, radial_shape):
            if not statically_compatible_shape(radial_feat.shape, x_local.shape):
                raise ValueError(
                    f"Expected radial shape {radial_shape} or {x_local.shape}, "
                    f"got {radial_feat.shape}"
                )
            radial_feat = radial_feat[:, : self.lmax + 1, :]
        if not statically_compatible_shape(
            x_local.shape[1:], (self.reduced_dim, self.channels)
        ):
            raise ValueError(
                f"Expected trailing shape {(self.reduced_dim, self.channels)}, "
                f"got {x_local.shape[1:]}"
            )

        compact = xp.reshape(
            self._project_radial(radial_feat),
            (x_local.shape[0], self.degree_kernel_size, self._kernel_width),
        )
        return self._mix_compact(compact, x_local, functions=functions)

    def _order_inputs(
        self, compact: torch.Tensor, x_local: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Split each operand once so backward joins the block gradients directly."""
        counts = [count for _, _, count in self._kernel_blocks]
        rows = x_local.split(counts, dim=1)
        slots = [count * count for count in counts[:1] + counts[1::2]]
        kernels = compact.split(slots, dim=1)
        return [(x, kernels[(i + 1) // 2]) for i, x in enumerate(rows)]

    def _mix_compact(
        self, compact: Array, x_local: Array, functions: DPA4Functions = ARRAY_FUNCTIONS
    ) -> Array:
        """Apply the per-order degree kernels, sharing slots across both signs."""
        if (operation := functions.layers.get(self)) is not None:
            result = operation(self, compact, x_local)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(compact)
        basis = (
            xp_asarray_nodetach(
                xp, self.channel_basis[...], device=array_api_compat.device(compact)
            )
            if self.channel_basis is not None
            else None
        )
        n_edge, _, width = compact.shape
        blocks = []
        for x, kernel in self._order_inputs(compact, x_local):
            count = x.shape[1]
            if self.mode == "degree_channel" and basis is None:
                kernel = xp.reshape(kernel, (n_edge, count, count, width))
                mixed = xp.sum(kernel * x[:, :, None, :], axis=1)
            else:
                # Contract l_in for all (l_out, rank) pairs in a single matmul.
                kernel = xp.reshape(kernel, (n_edge, count, count * width))
                mixed = xp_matmul(xp.matrix_transpose(kernel), x)
                if basis is not None:
                    mixed = xp.reshape(mixed, (n_edge, count, width, self.channels))
                    mixed = xp.sum(mixed * basis, axis=2)
            blocks.append(mixed)
        return xp.concat(blocks, axis=1)

    def _variables(self) -> dict[str, np.ndarray]:
        variables = {
            "weight": to_numpy_array(self.weight),
            "kernel_compact_index": to_numpy_array(self.kernel_compact_index),
            "kernel_dense_index": to_numpy_array(self.kernel_dense_index),
        }
        if self.channel_basis is not None:
            variables["channel_basis"] = to_numpy_array(self.channel_basis)
        return variables

    def serialize(self) -> dict[str, Any]:
        return {
            "@class": "DynamicRadialDegreeMixer",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "mmax": self.mmax,
                "channels": self.channels,
                "mode": self.mode,
                "rank": self.rank,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> DynamicRadialDegreeMixer:
        config, variables = read_layer_record(data, "DynamicRadialDegreeMixer")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        check_layout(self, variables, "kernel_compact_index", "kernel_dense_index")
        basis = ("channel_basis",) if self.channel_basis is not None else ()
        restore_weights(self, variables, "weight", *basis)
