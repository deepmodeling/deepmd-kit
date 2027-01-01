# SPDX-License-Identifier: LGPL-3.0-or-later
"""
SO(2)-equivariant message-passing layers for DPA4/SeZM.

This module defines the reduced-layout SO(2) linear operator and the
edge convolution used inside SeZM interaction blocks.
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_promoted_dtype,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.attention import (
    inverse_softplus,
    segment_envelope_gated_softmax,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    apply_edge_mask,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.cartesian import (
    EdgeCartesianTensorProduct,
    NodeCartesianTensorProduct,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.depth_attention import (
    DepthAttnRes,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.gating import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    build_rotate_inv_rescale,
    coefficient_layout,
    compact_degree_kernel_blocks,
    compact_degree_kernel_entries,
    compact_degree_kernel_size,
    expand_degree_axis,
    get_so3_dim_of_lmax,
    map_degree_idx,
    project_wigner,
    resolve_mmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.norm import (
    ReducedEquivariantRMSNorm,
    ScalarRMSNorm,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.so3 import (
    ChannelLinear,
    FocusLinear,
    SO3Linear,
    init_trunc_normal_fan_in_out,
)
from deepmd.dpmodel.descriptor.dpa4.grid.network import (
    S2GridNet,
    SO3GridNet,
    grid_operation,
)
from deepmd.dpmodel.descriptor.dpa4.grid.projection import (
    full_s2_grid_resolution,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    ARRAY_FUNCTIONS,
    DPA4Functions,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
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
    collect_module_variables,
    read_layer_record,
    restore_module_variables,
    restore_parameter_list,
    restore_weights,
)
from deepmd.dpmodel.options.descriptor.dpa4 import (
    normalize_mode,
    radial_mixing,
)
from deepmd.tensors.array_api import (
    statically_compatible_shape,
    to_numpy_array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_einsum,
    xp_matmul,
    xp_sigmoid,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.tensors.array_api import (
        Array,
    )

__all__ = [
    "DynamicRadialDegreeMixer",
    "SO2Convolution",
    "SO2Linear",
    "attention_layout",
    "compact_degree_kernel_blocks",
    "compact_degree_kernel_entries",
    "compact_degree_kernel_size",
    "destination_operand",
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


def _parse_node_cartesian(spec: str) -> tuple[bool, int]:
    """
    Parse the ``node_cartesian`` configuration string.

    Grammar: ``"<mode>:<layers>"`` where ``mode`` is ``"default"`` (the one-sided
    product ``Y N``) or ``"parity"`` (the symmetrized product ``Y N + N Y``), and
    ``layers`` is a non-negative integer. A bare mode defaults to one layer; a
    bare integer uses the default mode. ``"none"``, an empty string, or any zero
    layer count disables the per-node product.

    Parameters
    ----------
    spec : str
        The configuration string.

    Returns
    -------
    tuple[bool, int]
        Whether to symmetrize the product and the number of layers.
    """
    text = str(spec).strip().lower()
    if text in ("", "none"):
        return False, 0
    if ":" in text:
        mode, _, count = text.partition(":")
        mode = mode.strip() or "default"
    elif text.lstrip("-").isdigit():
        mode, count = "default", text
    else:
        mode, count = text, "1"
    if mode not in ("default", "parity"):
        raise ValueError(
            "`node_cartesian` mode must be 'default' or 'parity', got "
            f"'{mode}' (expected '<mode>:<layers>', 'none', or a layer count)"
        )
    error = f"Expected a non-negative layer count in node_cartesian, got {spec!r}."
    try:
        layers = int(count)
    except ValueError as exc:
        raise ValueError(error) from exc
    if layers < 0:
        raise ValueError(error)
    return mode == "parity", layers


def destination_operand(conv: Any, edge_cache: Any) -> Any | None:
    """Return the destination feature buffer added by a two-source convolution.

    A two-source convolution gathers ``x[src] + destination_message[dst]`` as
    the per-edge message. Single-source convolutions ignore
    ``edge_cache.destination_message`` and return ``None``; two-source
    convolutions require ``edge_cache.destination_message`` to be populated so
    no path can drop the destination term silently.

    Parameters
    ----------
    conv : Any
        Convolution module exposing the ``two_source_message`` attribute.
    edge_cache : Any
        Precomputed edge cache carrying ``destination_message`` when populated.

    Returns
    -------
    Any or None
        The destination feature array with shape (N, D, C_wide) for two-source
        convolutions, or ``None`` for single-source convolutions.

    Raises
    ------
    ValueError
        If ``conv.two_source_message`` is true and
        ``edge_cache.destination_message`` is ``None``.
    """
    if not getattr(conv, "two_source_message", False):
        return None
    destination = edge_cache.destination_message
    if destination is None:
        raise ValueError(
            "Two-source SO(2) convolution requires edge_cache.destination_message."
        )
    return destination


def attention_layout(
    channels: int, n_focus: int, focus_dim: int, n_atten_head: int, atten_f_mix: bool
) -> tuple[int, int]:
    """Resolve the number and width of the attention focus streams."""
    if n_focus < 1:
        raise ValueError("`n_focus` must be >= 1")
    if focus_dim < 0:
        raise ValueError("`focus_dim` must be >= 0")
    if n_atten_head < 0:
        raise ValueError("`n_atten_head` must be non-negative")
    width = focus_dim or channels
    if atten_f_mix and n_atten_head:
        width *= n_focus
        n_focus = 1
    if n_atten_head and width % n_atten_head:
        raise ValueError(
            f"`n_atten_head` must divide the attention width, "
            f"got {n_atten_head} heads and width {width}"
        )
    return n_focus, width


class SO2Convolution(Module):
    """
    SO(2)-equivariant edge convolution with cached geometry and rotations.

    This module consumes node features in packed SO(3) layout `(N, D, C)` and
    performs edge message passing in the reduced m-major local layout. The
    operation pipeline is:

    1. Project source and optional destination features independently to
       the SO(2) hidden width.
    2. rotate global -> local reduced basis with cached `D_to_m`.
    3. radial modulation in reduced layout.
    4. `mixing_layers` stacked local mixers:
       `inter_norm -> SO2Linear -> non_linearity -> residual(+LayerScale)`.
    5. rotate local -> global with cached `Dt_from_m`.
    6. edge aggregation (plain envelope scatter or envelope-aware grouped
       softmax attention with exact envelope-gated competition and
       output-side head gate).
    7. `post_focus_mix`: project aggregated hidden messages back to `(N, D, C)`.

    The endpoint and output projections preserve equivariance by mixing only
    channels, with the same weights for all orders of a given degree.

    ``parity=True`` restricts local maps to the reflection-preserving
    operators required by the native-spin descriptor. The default keeps
    the unconstrained SO(3) parameterization.

    Parameters
    ----------
    lmax
        Maximum degree.
    mmax
        Maximum SO(2) order (|m|). If None, defaults to lmax.
    kmax
        Maximum Wigner-D frame order (|k|) used by SO(3) grid branches.
    channels
        Number of channels per (l, m) coefficient.
    n_focus
        Number of focus streams inside the SO(2) branch.
    focus_dim
        Hidden width per focus stream inside SO(2).
        ``focus_dim=0`` means using ``channels``.
    focus_compete
        If True, apply cross-focus softmax competition in SO(2) local layout.
        Competition logits are constructed only from l=0 scalar channels and the
        resulting invariant weights are broadcast to all (l, m) components.
    focus_norm
        If True, RMS-normalize the competition l=0 scalars before the softmax.
        The edge envelope suppresses the aggregated contribution at the
        cutoff independently of the focus scores.
    so2_norm
        If True, apply intermediate ReducedEquivariantRMSNorm as pre-norm before
        each SO(2) mixing layer. The last SO(2) layer always uses Identity.
    mixing_layers
        Number of learnable mixing layers in the per-edge message core (SO2Linear
        layers for the SO(2) path, or refinement layers for ``edge_cartesian``).
        With zero mixing layers the SO(2) path skips rotations only when
        ``radial_so2_mode="none"`` and no node-wise grid product is active.
        The Cartesian path still applies one edge tensor product.
    so2_attn_res
        Depth-wise attention residual mode across the internal SO(2) layer
        history. Must be one of ``"none"``, ``"independent"``, or
        ``"dependent"``. The same scalar weights are broadcast to the full
        reduced equivariant tensor.
    layer_scale
        If True, apply per-layer learnable LayerScale (per-focus-channel,
        init 1e-3) on each SO(2) residual branch.
    n_atten_head
        Number of attention heads used during aggregation.
        - 0: plain envelope-weighted scatter-sum.
        - >0: envelope-gated grouped softmax attention with output-side head
          gates. Attention uses ``w**2 * exp(logit)`` in the numerator and
          ``zeta + sum(w**2 * exp(logit))`` in the denominator.
    atten_null_mass
        Initial null mass ``zeta`` of the attention denominator, or ``None``
        for a null mass of about one. The null mass is the share of a
        neighborhood that no neighbor claims, so a value near the envelope mass
        of the training neighborhoods keeps the message of a sparse
        neighborhood small.
    atten_f_mix
        If True, merge the internal focus streams into one attention stream
        after rotate-back. Attention heads then split the full hidden width
        ``n_focus * focus_dim`` instead of each focus stream independently.
    atten_v_proj
        If True, apply an explicit degree-aware value projection before
        attention aggregation.
    atten_o_proj
        If True, apply an explicit degree-aware output projection after the
        output-side attention gate.
    s2_activation
        Split the ``2 * focus_dim`` intermediate channels into two fields
        and multiply them on the S² grid. The scalar channels drive a sigmoid
        gate on all coefficients and a SwiGLU addition to degree zero.
    node_wise_grid_mlp
        If True, select the polynomial grid MLP operation for the node-wise
        source-destination grid product.
    node_wise_grid_branch
        Number of scalar-routed polynomial product branches for the node-wise
        grid product. ``0`` disables branch mixing; positive values take
        precedence over ``node_wise_grid_mlp``.
    message_node_grid_mlp
        If True, select the polynomial grid MLP operation for the message-node
        grid product.
    message_node_grid_branch
        Number of scalar-routed polynomial product branches for the
        message-node grid product. ``0`` disables branch mixing; positive
        values take precedence over ``message_node_grid_mlp``.
    node_wise_s2
        If True, add an edge-local S2 product branch between radial-fused source
        features and destination features in the same edge frame.
    node_wise_so3
        If True, use the corresponding edge-local SO(3) Wigner-D grid branch.
    message_node_s2
        If True, add a packed-layout S2 product branch between the aggregated
        hidden message and the destination node features before ``post_focus_mix``.
    message_node_so3
        If True, use the corresponding post-aggregation SO(3) Wigner-D grid
        branch.
    lebedev_quadrature
        If True, use Lebedev quadrature for the S2 projector.
    activation_function
        Activation function for the gated activation path when
        ``s2_activation=False``.
    mlp_bias
        Whether to use bias in SO2Linear (l=0 bias) and GatedActivation
        (gate linear bias).
    radial_so2_mode
        Dynamic radial degree mixer mode. ``"none"`` applies elementwise
        radial modulation, ``"degree"`` applies a channel-shared dynamic
        cross-degree kernel, and ``"degree_channel"`` applies a
        per-channel dynamic cross-degree kernel.
    radial_so2_rank
        Low-rank channel factorization rank for ``radial_so2_mode="degree_channel"``.
        ``0`` uses the full per-channel dynamic degree kernel.
    two_source_message
        A standalone convolution can project both endpoints and add them
        before the local rotation. This requires an SO(2) mixing layer.
        Preprojected inputs must provide the destination projection in the
        edge cache. The descriptor constructs single-source convolutions
        that ignore any destination operand.
    radial_preprojected
        A standalone convolution can accept radial features at the hidden
        width. The descriptor supplies the input width and lets each
        convolution construct any necessary projection.
    edge_cartesian
        If True, replace the rotate-to-local / ``SO2Linear`` stack / rotate-back
        core with the per-edge global-frame Cartesian rank-2 tensor product.
        Requires ``lmax`` in ``{1, 2}`` and is incompatible with the S2/SO(3)
        grid product branches. The dynamic radial degree mixer is bypassed
        because the radial edge condition is carried by the Cartesian edge tensor
        instead.
    node_cartesian
        Per-node global-frame Cartesian rank-2 tensor product applied to the
        aggregated message, coupling it with the destination node feature after
        the optional message-node grid product and before ``post_focus_mix``. The
        Cartesian analog of the message-node grid product. Configured by a string
        ``"<mode>:<layers>"`` where ``mode`` is ``"default"`` (one-sided product)
        or ``"parity"`` (symmetrized product), and ``layers`` is the stack depth;
        a bare integer ``N`` is shorthand for ``"default:N"``, and ``"none"`` (or
        ``0``) disables it. Requires ``lmax`` in ``{1, 2}`` and is orthogonal to
        ``edge_cartesian``.
    eps
        Small epsilon for normalization modules.
    precision
        Parameter precision.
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
        kmax: int = 1,
        channels: int,
        n_focus: int = 1,
        focus_dim: int = 0,
        focus_compete: bool = True,
        focus_norm: bool = True,
        so2_norm: bool = False,
        mixing_layers: int = 4,
        so2_attn_res: str = "none",
        layer_scale: bool = False,
        n_atten_head: int = 1,
        atten_null_mass: float | None = None,
        atten_f_mix: bool = False,
        atten_v_proj: bool = False,
        atten_o_proj: bool = False,
        s2_activation: bool = False,
        node_wise_grid_mlp: bool = False,
        node_wise_grid_branch: int = 0,
        message_node_grid_mlp: bool = False,
        message_node_grid_branch: int = 0,
        node_wise_s2: bool = False,
        node_wise_so3: bool = False,
        message_node_s2: bool = False,
        message_node_so3: bool = False,
        lebedev_quadrature: bool = False,
        activation_function: str = "silu",
        mlp_bias: bool = False,
        radial_so2_mode: str = "none",
        radial_so2_rank: int = 0,
        two_source_message: bool = False,
        radial_preprojected: bool = False,
        edge_cartesian: bool = False,
        node_cartesian: str | int = "none",
        eps: float = 1e-7,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None,
        trainable: bool,
    ) -> None:
        super().__init__()
        self.parity = bool(parity)
        self.lmax = int(lmax)
        self.trainable = bool(trainable)
        self.mmax = resolve_mmax(self.lmax, mmax)
        self.kmax = int(kmax)
        if self.kmax < 0:
            raise ValueError("`kmax` must be non-negative")
        self.channels = int(channels)
        self.n_focus = int(n_focus)
        self.focus_dim = int(focus_dim)
        self.so2_focus_dim = self.channels if self.focus_dim == 0 else self.focus_dim
        self.hidden_channels = int(self.n_focus * self.so2_focus_dim)
        self.use_hidden_projection = self.hidden_channels != self.channels
        self.focus_compete = bool(focus_compete)
        self.focus_norm = bool(focus_norm)
        self.focus_softmax_tau = 1.0
        self.focus_label_smoothing = 0.02
        self.so2_norm = bool(so2_norm)
        self.mixing_layers = int(mixing_layers)
        self.two_source_message = bool(two_source_message)
        self.radial_preprojected = bool(radial_preprojected)
        if self.two_source_message and (edge_cartesian or self.mixing_layers < 1):
            raise ValueError(
                "two_source_message requires an edge-frame SO(2) mixing layer"
            )
        if self.mixing_layers < 0:
            raise ValueError("`mixing_layers` must be >= 0")
        self.so2_attn_res_mode = normalize_mode("so2_attn_res", so2_attn_res)
        self.use_so2_attn_res = self.so2_attn_res_mode != "none"
        self.layer_scale = bool(layer_scale)
        self.n_atten_head = int(n_atten_head)
        self.atten_f_mix = bool(atten_f_mix)
        self.use_atten_v_proj = bool(atten_v_proj)
        self.use_atten_o_proj = bool(atten_o_proj)
        self.s2_activation = bool(s2_activation)
        self.node_wise_grid_mlp = bool(node_wise_grid_mlp)
        self.node_wise_grid_branch = int(node_wise_grid_branch)
        self.message_node_grid_mlp = bool(message_node_grid_mlp)
        self.message_node_grid_branch = int(message_node_grid_branch)
        if min(self.node_wise_grid_branch, self.message_node_grid_branch) < 0:
            raise ValueError("grid branch counts must be non-negative")
        self.node_wise_s2 = bool(node_wise_s2)
        self.node_wise_so3 = bool(node_wise_so3)
        self.message_node_s2 = bool(message_node_s2)
        self.message_node_so3 = bool(message_node_so3)
        self.lebedev_quadrature = bool(lebedev_quadrature)
        self.s2_grid_method = "lebedev" if self.lebedev_quadrature else "e3nn"
        self.activation_function = str(activation_function)
        self.attn_n_focus, self.attn_focus_dim = attention_layout(
            self.channels,
            self.n_focus,
            self.focus_dim,
            self.n_atten_head,
            self.atten_f_mix,
        )
        self.head_dim = (
            None
            if self.n_atten_head == 0
            else int(self.attn_focus_dim // self.n_atten_head)
        )
        self.mlp_bias = bool(mlp_bias)
        self.radial_so2_mode, self.radial_so2_rank = radial_mixing(
            radial_so2_mode, radial_so2_rank
        )
        self.edge_cartesian = bool(edge_cartesian)
        self.node_cartesian = str(node_cartesian)
        symmetric, node_layers = _parse_node_cartesian(self.node_cartesian)
        if self.edge_cartesian:
            if self.lmax not in (1, 2):
                raise ValueError("`edge_cartesian` requires lmax in {1, 2}")
            if (
                self.node_wise_s2
                or self.node_wise_so3
                or self.message_node_s2
                or self.message_node_so3
            ):
                raise ValueError(
                    "`edge_cartesian` is incompatible with the S2/SO(3) grid "
                    "product branches"
                )
        if node_layers and self.lmax not in (1, 2):
            raise ValueError("`node_cartesian` requires lmax in {1, 2}")
        self.eps = float(eps)
        self.ebed_dim_full = get_so3_dim_of_lmax(self.lmax)
        self.precision = precision
        self.compute_precision = np.dtype(
            get_promoted_dtype(PRECISION_DICT[precision])
        ).name

        # === Independent seeds for each projection ===
        seed_so2_stack = child_seed(seed, 0)
        seed_non_linearities = child_seed(seed, 1)
        seed_so3_pre = child_seed(seed, 2)
        seed_so3_post = child_seed(seed, 3)
        seed_gate = child_seed(seed, 4)
        seed_depth_attn = child_seed(seed, 5)
        seed_radial_hidden = child_seed(seed, 6)
        seed_radial_degree = child_seed(seed, 7)
        seed_node_wise_s2 = child_seed(seed, 8)
        seed_message_node_s2 = child_seed(seed, 9)
        seed_node_cartesian = child_seed(seed, 10)
        seed_so3_dst = child_seed(seed, 16)

        # === Edge mixing ===
        self.edge_cartesian_tp = None
        if self.edge_cartesian:
            self.so2_linears = None
            self.so2_inter_norms = None
            self.non_linearities = None
            self.so2_layer_attn_res = None
            self.adam_so2_layer_scales = None
            self.edge_cartesian_tp = EdgeCartesianTensorProduct(
                parity=self.parity,
                lmax=self.lmax,
                focus_dim=self.so2_focus_dim,
                n_focus=self.n_focus,
                n_layers=self.mixing_layers,
                activation_function=self.activation_function,
                mlp_bias=self.mlp_bias,
                eps=self.eps,
                precision=self.precision,
                seed=seed_so2_stack,
                trainable=trainable,
            )
        else:
            self._build_so2_mixing(
                seed_so2_stack=seed_so2_stack,
                seed_non_linearities=seed_non_linearities,
                seed_depth_attn=seed_depth_attn,
                trainable=trainable,
            )

        # === Cartesian mixing on the aggregated node message ===
        self.node_cartesian_tp: NodeCartesianTensorProduct | None = None
        if node_layers:
            self.node_cartesian_tp = NodeCartesianTensorProduct(
                lmax=self.lmax,
                focus_dim=self.so2_focus_dim,
                n_focus=self.n_focus,
                n_layers=node_layers,
                symmetric=symmetric or self.parity,
                activation_function=self.activation_function,
                mlp_bias=self.mlp_bias,
                precision=self.precision,
                seed=seed_node_cartesian,
                trainable=trainable,
            )

        self._build_attention(seed_gate, atten_null_mass)

        # === Cross-focus competition ===
        self.focus_compete_norm: ScalarRMSNorm | None = None
        self.adamw_focus_compete_w: np.ndarray | None = None
        self.focus_compete_bias: np.ndarray | None = None
        if self.focus_compete and self.n_focus > 1:
            if self.focus_norm:
                self.focus_compete_norm = ScalarRMSNorm(
                    channels=self.so2_focus_dim,
                    n_focus=self.n_focus,
                    eps=self.eps,
                    precision=self.compute_precision,
                    trainable=trainable,
                )
            set_parameter(
                self,
                "adamw_focus_compete_w",
                (
                    np.random.default_rng(child_seed(seed_gate, 4))
                    .normal(
                        0.0,
                        0.01,
                        size=(self.so2_focus_dim, self.n_focus),
                    )
                    .astype(PRECISION_DICT[self.compute_precision])
                ),
                trainable=self.trainable,
            )
            if self.mlp_bias:
                set_parameter(
                    self,
                    "focus_compete_bias",
                    np.zeros(
                        self.n_focus,
                        dtype=PRECISION_DICT[self.compute_precision],
                    ),
                    trainable=self.trainable,
                )

        # === Radial projections ===
        self.radial_hidden_proj: ChannelLinear | None = None
        if self.use_hidden_projection and not self.radial_preprojected:
            self.radial_hidden_proj = ChannelLinear(
                in_channels=self.channels,
                out_channels=self.hidden_channels,
                precision=self.precision,
                bias=False,
                seed=seed_radial_hidden,
                trainable=trainable,
            )
        self.radial_degree_mixer: DynamicRadialDegreeMixer | None = None
        if not self.edge_cartesian and self.radial_so2_mode != "none":
            self.radial_degree_mixer = DynamicRadialDegreeMixer(
                lmax=self.lmax,
                mmax=self.mmax,
                channels=self.hidden_channels,
                mode=self.radial_so2_mode,
                rank=self.radial_so2_rank,
                precision=self.precision,
                seed=seed_radial_degree,
                trainable=trainable,
            )

        # === Cross products in the edge and node bases ===
        self.node_wise_grid_product = self._cross_grid(
            m_major=True,
            s2=self.node_wise_s2,
            so3=self.node_wise_so3,
            mlp=self.node_wise_grid_mlp,
            branches=self.node_wise_grid_branch,
            seed=seed_node_wise_s2,
        )
        self.message_node_grid_product = self._cross_grid(
            m_major=False,
            s2=self.message_node_s2,
            so3=self.message_node_so3,
            mlp=self.message_node_grid_mlp,
            branches=self.message_node_grid_branch,
            seed=seed_message_node_s2,
        )

        # === Endpoint projections ===
        # This projects the full channel width before the SO(2) focus split.
        self.pre_focus_mix = SO3Linear(
            lmax=self.lmax,
            in_channels=self.channels,
            out_channels=self.hidden_channels,
            n_focus=1,
            precision=precision,
            mlp_bias=self.mlp_bias,
            trainable=trainable,
            seed=seed_so3_pre,
        )

        self.dst_focus_mix = None
        if self.two_source_message:
            self.dst_focus_mix = SO3Linear(
                lmax=self.lmax,
                in_channels=self.channels,
                out_channels=self.hidden_channels,
                precision=precision,
                mlp_bias=self.mlp_bias,
                trainable=trainable,
                seed=seed_so3_dst,
            )

        # === Output projection ===
        self.post_focus_mix = SO3Linear(
            lmax=self.lmax,
            in_channels=self.hidden_channels,
            out_channels=self.channels,
            n_focus=1,
            precision=precision,
            mlp_bias=self.mlp_bias,
            trainable=trainable,
            seed=seed_so3_post,
            init_std=0.0,
        )

        # === Edge-frame requirement ===
        self.needs_local_frame = (not self.edge_cartesian) and (
            self.mixing_layers > 0
            or self.radial_so2_mode != "none"
            or self.node_wise_grid_product is not None
        )

        self._packed_weight_names: set[str] = set()

    def _build_attention(
        self, seed: int | list[int] | None, null_mass: float | None
    ) -> None:
        """Build independent attention maps in checkpoint order."""
        self.attn_qk_norm = None
        self.attn_q_proj = None
        self.attn_k_proj = None
        self.attn_focus_mix = None
        self.attn_v_proj = None
        self.attn_o_proj = None
        self.adamw_attn_logit_w = None
        self.adamw_attn_z_bias_raw = None
        self.attn_output_gate_norm = None
        self.adamw_attn_gate_w = None
        if not self.n_atten_head:
            return

        width = self.attn_focus_dim
        focus = self.attn_n_focus
        precision = self.compute_precision
        dtype = PRECISION_DICT[precision]

        def norm() -> ScalarRMSNorm:
            return ScalarRMSNorm(
                channels=width,
                n_focus=focus,
                eps=self.eps,
                precision=precision,
                trainable=self.trainable,
            )

        def scalar_projection(slot: int) -> FocusLinear:
            return FocusLinear(
                in_channels=width,
                out_channels=width,
                n_focus=focus,
                precision=precision,
                bias=False,
                seed=child_seed(seed, slot),
                trainable=self.trainable,
            )

        def projection(slot: int) -> SO3Linear:
            return SO3Linear(
                lmax=self.lmax,
                in_channels=width,
                out_channels=width,
                n_focus=focus,
                precision=precision,
                mlp_bias=False,
                seed=child_seed(seed, slot),
                trainable=self.trainable,
            )

        def head_weights(slot: int) -> np.ndarray:
            rng = np.random.default_rng(child_seed(seed, slot))
            return rng.normal(0.0, 0.01, size=(width, focus, self.n_atten_head)).astype(
                dtype
            )

        self.attn_qk_norm = norm()
        self.attn_q_proj = scalar_projection(0)
        self.attn_k_proj = scalar_projection(1)
        if self.atten_f_mix:
            self.attn_focus_mix = projection(19)
        if self.use_atten_v_proj:
            self.attn_v_proj = projection(20)
        if self.use_atten_o_proj:
            self.attn_o_proj = projection(21)
        set_parameter(
            self, "adamw_attn_logit_w", head_weights(2), trainable=self.trainable
        )
        # The default raw bias gives a null mass of approximately one.
        raw = 0.5413 if null_mass is None else inverse_softplus(null_mass)
        set_parameter(
            self,
            "adamw_attn_z_bias_raw",
            np.full((focus, self.n_atten_head), raw, dtype=dtype),
            trainable=self.trainable,
        )
        self.attn_output_gate_norm = norm()
        set_parameter(
            self, "adamw_attn_gate_w", head_weights(3), trainable=self.trainable
        )

    def _cross_grid(
        self,
        *,
        m_major: bool,
        s2: bool,
        so3: bool,
        mlp: bool,
        branches: int,
        seed: int | list[int] | None,
    ) -> S2GridNet | SO3GridNet | None:
        """Use truncated m-major coefficients on edges and full packed nodes."""
        if not s2 and not so3:
            return None
        op, count = grid_operation(mlp, branches)
        options = {
            "parity": self.parity,
            "lmax": self.lmax,
            "mmax": self.mmax if m_major else self.lmax,
            "channels": self.so2_focus_dim,
            "n_focus": self.n_focus,
            "mode": "cross",
            "op_type": op,
            "precision": self.compute_precision,
            "layout": "flat",
            "coefficient_layout": "m_major" if m_major else "packed",
            "grid_branches": count,
            "mlp_bias": self.mlp_bias,
            "residual_scale_init": 1e-3,
            "trainable": self.trainable,
            "seed": seed,
        }
        if so3:
            return SO3GridNet(kmax=self.kmax, **options)
        return S2GridNet(
            grid_method=self.s2_grid_method,
            grid_resolution_list=None
            if m_major
            else full_s2_grid_resolution(self.lmax, method=self.s2_grid_method),
            **options,
        )

    def init_null_mass(self, mass: float | Array) -> None:
        """Initialize the attention null mass from the neighborhood density."""
        if self.adamw_attn_z_bias_raw is not None:
            self.adamw_attn_z_bias_raw[...] = inverse_softplus(float(mass))

    def project_endpoints(
        self, features: Array, edge_cache: EdgeCache
    ) -> tuple[Array, EdgeCache]:
        """Project node features before exchanging the source halo.

        Parameters
        ----------
        features : Array
            Node coefficients with shape (N, D, 1, C).
        edge_cache : EdgeCache
            Geometry shared by the convolutions of the current evaluation.

        Returns
        -------
        source : Array
            Projected source features with shape (N, D, 1, C_wide).
        edge_cache : EdgeCache
            For a two-source message, a shallow copy carrying this layer's
            destination features with shape (N, D, C_wide).
        """
        source = self.pre_focus_mix(features)
        if self.two_source_message:
            # Physical destinations are owned and need no halo exchange.
            # Masked edges can index ghosts, so the full node axis is retained.
            edge_cache = replace(
                edge_cache, destination_message=self.dst_focus_mix(features)[:, :, 0, :]
            )
        return source, edge_cache

    def call(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Parameters
        ----------
        x
            Node features with shape (N, D, C), where D=(lmax+1)^2 is the
            SO(3) coefficient dimension. An interaction block passes projected
            source rows with shape (N, D, 1, C_wide) after halo exchange.
            The singleton focus axis distinguishes the two layouts even when
            C_wide equals C.
        edge_cache
            Edge geometry for this block's lmax. For projected two-source
            inputs, the cache also carries the destination projection.
            Standalone masks require degrees computed over the valid edges.
        radial_feat
            Radial and endpoint type features with shape (E, lmax+1, C).
            With ``radial_preprojected=True``, the last axis has width C_wide.

        Returns
        -------
        Array
            Message updates with shape (N, D, C).
        """
        # === Step 1. Project standalone inputs before aggregation ===
        edge_cache = apply_edge_mask(edge_cache)
        if x.ndim == 3:
            x, edge_cache = self.project_endpoints(x[:, :, None, :], edge_cache)
        elif x.ndim != 4 or x.shape[2] != 1:
            raise ValueError(
                "Expected node features (N, D, C) or projected source rows "
                f"(N, D, 1, C_wide), got {x.shape}"
            )
        x = x[:, :, 0, :]

        # === Step 2. Node update from the edge messages ===
        if self.n_atten_head == 0:
            out = self._forward_envelope(
                x, edge_cache, radial_feat, functions=functions
            )
        else:
            out = self._forward_attention(
                x, edge_cache, radial_feat, functions=functions
            )
        # (N, D, C_wide)

        # === Step 3. Optional message-node grid product ===
        if self.message_node_grid_product is not None:
            out = out + self.message_node_grid_product(out, x, functions=functions)

        # === Step 4. Optional per-node Cartesian tensor-product mixing ===
        # Couples the aggregated message with the destination node feature ``x``,
        # the Cartesian analog of the message-node grid product.
        if self.node_cartesian_tp is not None:
            out = self.node_cartesian_tp(out, x)

        # === Step 5. Final channel mixing ===
        out = self.post_focus_mix(out[:, :, None, :])[:, :, 0, :]
        return out  # (N, D, C)

    def _forward_envelope(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Reduce the edge messages with the scalar envelope weight.

        The attention-free path: an envelope-weighted scatter add followed by the
        degree normalization.

        Parameters
        ----------
        x : Array
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : EdgeCache
            Precomputed edge cache.
        radial_feat : Array
            Per-edge radial and type features as in :meth:`call`.

        Returns
        -------
        Array
            Node update with shape (N, D, C_wide).
        """
        xp = array_api_compat.array_namespace(x)
        # === Step 1. Edge message in the global frame ===
        x_message, _ = self.edge_message(
            x, edge_cache, radial_feat, functions=functions
        )
        # (E, D, C_wide)

        # === Step 2. Envelope weighting ===
        # At a sparse cutoff the envelope can underflow in block precision
        # even when its ratio to the square root of the mass is of order one.
        compute_dtype = get_xp_precision(xp, self.compute_precision)
        weighted = xp.astype(x_message, compute_dtype, copy=False) * xp.astype(
            edge_cache.edge_env[..., None], compute_dtype, copy=False
        )

        # === Step 3. Destination reduction and degree normalization ===
        out = xp.zeros(
            x.shape,
            dtype=compute_dtype,
            device=array_api_compat.device(x),
        )
        out = xp_add_at(out, edge_cache.dst, weighted)
        out = out * xp.astype(edge_cache.inv_sqrt_deg, compute_dtype, copy=False)
        return xp.astype(out, get_xp_precision(xp, self.precision), copy=False)

    def _attention_focus(self, scalars: Array) -> Array:
        """Group node or edge scalars by focus in attention compute precision."""
        xp = array_api_compat.array_namespace(scalars)
        grouped = xp.reshape(
            scalars, (scalars.shape[0], self.attn_n_focus, self.attn_focus_dim)
        )
        return xp.astype(
            grouped, get_xp_precision(xp, self.compute_precision), copy=False
        )

    def _forward_attention(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """Aggregate global edge messages with head-wise attention."""
        if (conv := functions.layers.get(self)) is not None:
            result = conv.attention(self, x, edge_cache, radial_feat, functions)
            if result is not None:
                return result
        x_l0_node = x[:, 0, :]
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        dst = edge_cache.dst
        n_node = x.shape[0]
        compute_dtype = get_xp_precision(xp, self.compute_precision)

        # === Step 1. Global-frame edge message ===
        x_message, rad_feat = self.edge_message(
            x, edge_cache, radial_feat, functions=functions
        )
        n_edge = x_message.shape[0]

        # === Step 2. Attention weights ===
        attn_alpha = self._attention_weights(
            x_l0_node, edge_cache, self._radial_bias(rad_feat), functions=functions
        )  # (E, Fa, H)

        # === Step 3. Output-side head gate ===
        head_gate = self.attention_head_gate(x_l0_node)  # (N, Fa, H)

        # === Step 4. Value projection ===
        value_focus = xp.astype(
            xp.reshape(
                x_message,
                (n_edge, self.ebed_dim_full, self.attn_n_focus, self.attn_focus_dim),
            ),
            compute_dtype,
            copy=False,
        )  # (E, D, Fa, Ca)
        if self.attn_v_proj is not None:
            value_focus = self.attn_v_proj(value_focus)

        # === Step 5. Head-wise weighting and destination reduction ===
        value_heads = xp.reshape(
            value_focus,
            (
                n_edge,
                self.ebed_dim_full,
                self.attn_n_focus,
                self.n_atten_head,
                self.head_dim,
            ),
        )  # (E, D, Fa, H, Ch)
        weighted_value = value_heads * xp.reshape(
            attn_alpha, (n_edge, 1, self.attn_n_focus, self.n_atten_head, 1)
        )  # (E, D, Fa, H, Ch)
        out_heads = xp.zeros(
            (
                n_node,
                self.ebed_dim_full,
                self.attn_n_focus,
                self.n_atten_head,
                self.head_dim,
            ),
            dtype=compute_dtype,
            device=device,
        )  # (N, D, Fa, H, Ch)
        out_heads = xp_add_at(out_heads, dst, weighted_value)

        # === Step 6. Output-side head gate ===
        out_heads = out_heads * xp.reshape(
            head_gate,
            (n_node, 1, self.attn_n_focus, self.n_atten_head, 1),
        )  # (N, D, Fa, H, Ch)

        # === Step 7. Output projection and head merge ===
        out_focus = xp.reshape(
            out_heads,
            (n_node, self.ebed_dim_full, self.attn_n_focus, self.attn_focus_dim),
        )  # (N, D, Fa, Ca)
        if self.attn_o_proj is not None:
            out_focus = self.attn_o_proj(out_focus)
        out = xp.reshape(out_focus, (n_node, self.ebed_dim_full, self.hidden_channels))
        return xp.astype(out, get_xp_precision(xp, self.precision), copy=False)

    def attention_qk(self, x_l0_node: Array) -> tuple[Array, Array]:
        """
        Project the normalized scalar channels into queries and keys.

        Parameters
        ----------
        x_l0_node : Array
            Node scalars with shape (N, C_wide) or (N, Fa, Ca).

        Returns
        -------
        tuple[Array, Array]
            ``(q_node, k_node)``, each with shape (N, Fa, Ca).
        """
        qk_input = self.attn_qk_norm(self._attention_focus(x_l0_node))
        return self.attn_q_proj(qk_input), self.attn_k_proj(qk_input)

    def _attention_weights(
        self,
        x_l0_node: Array,
        edge_cache: EdgeCache,
        radial_bias: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Build envelope-gated attention weights from the scalar channels.

        The envelope enters both the numerator and the denominator of the
        softmax, so an edge at the cutoff drops out of the destination's
        normalization entirely.

        Parameters
        ----------
        x_l0_node : Array
            Node scalars with shape (N, C_wide) or (N, Fa, Ca).
        edge_cache : EdgeCache
            Precomputed edge cache.
        radial_bias : Array
            Projected scalar radial features with shape (E, Fa, H).

        Returns
        -------
        Array
            Attention weights with shape (E, Fa, H).
        """
        xp = array_api_compat.array_namespace(x_l0_node)
        src, dst = edge_cache.src, edge_cache.dst
        n_edge = src.shape[0]

        # === Step 1. Query-key logits on the edges ===
        q_node, k_node = self.attention_qk(x_l0_node)  # (N, Fa, Ca) each
        q_edge = xp.reshape(
            xp.take(q_node, dst, axis=0),
            (n_edge, self.attn_n_focus, self.n_atten_head, self.head_dim),
        )  # (E, Fa, H, Ch), Ca = H * Ch
        k_edge = xp.reshape(
            xp.take(k_node, src, axis=0),
            (n_edge, self.attn_n_focus, self.n_atten_head, self.head_dim),
        )  # (E, Fa, H, Ch)
        attn_logits = xp.sum(q_edge * k_edge, axis=-1) * (
            self.head_dim**-0.5
        )  # (E, Fa, H)

        # === Step 2. Radial logit bias ===
        attn_logits = attn_logits + radial_bias

        # === Step 3. Envelope-gated segment softmax with a null mass ===
        return self._attention_softmax(
            attn_logits, edge_cache, x_l0_node.shape[0], functions=functions
        )  # (E, Fa, H)

    def _radial_bias(self, radial: Array) -> Array:
        """Project the common (E, C_wide) scalar row onto the attention heads."""
        xp = array_api_compat.array_namespace(radial)
        scalars = self._attention_focus(radial[:, 0, :])
        weight = xp_asarray_nodetach(
            xp, self.adamw_attn_logit_w[...], device=array_api_compat.device(radial)
        )
        return xp_einsum("efi,ifo->efo", scalars, weight)

    def _attention_softmax(
        self,
        attn_logits: Array,
        edge_cache: EdgeCache,
        n_nodes: int,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Normalize the attention logits over each destination segment.

        Parameters
        ----------
        attn_logits : Array
            Attention logits with shape (E, Fa, H).
        edge_cache : EdgeCache
            Precomputed edge cache.
        n_nodes : int
            Number of destination nodes.

        Returns
        -------
        Array
            Attention weights with shape (E, Fa, H).
        """
        if (conv := functions.layers.get(self)) is not None:
            result = conv.attention_softmax(self, attn_logits, edge_cache, n_nodes)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(attn_logits)
        device = array_api_compat.device(attn_logits)
        return segment_envelope_gated_softmax(
            logits=attn_logits,
            edge_env=edge_cache.edge_env,
            dst=edge_cache.dst,
            n_nodes=n_nodes,
            z_bias_raw=xp_asarray_nodetach(
                xp, self.adamw_attn_z_bias_raw[...], device=device
            ),
            eps=self.eps,
        )

    def attention_head_gate(self, x_l0_node: Array) -> Array:
        """
        Build the output-side head gate from the scalar channels.

        Parameters
        ----------
        x_l0_node : Array
            Node scalars with shape (N, C_wide) or (N, Fa, Ca).

        Returns
        -------
        Array
            One gate per node, focus stream and head, with shape (N, Fa, H).
        """
        xp = array_api_compat.array_namespace(x_l0_node)
        device = array_api_compat.device(x_l0_node)
        normalized = self.attn_output_gate_norm(self._attention_focus(x_l0_node))
        return xp_sigmoid(
            xp_einsum(
                "nfi,ifo->nfo",
                normalized,
                xp_asarray_nodetach(xp, self.adamw_attn_gate_w[...], device=device),
            )
        )

    def broadcast_head_gate(self, head_gate: Array) -> Array:
        """
        Spread a per-head gate over the channels of its head.

        Parameters
        ----------
        head_gate : Array
            Gate with shape (N, Fa, H).

        Returns
        -------
        Array
            Gate with shape (N, C_wide), laid out as the packed hidden width
            ``c = f * Cf + h * head_dim + ch``.
        """
        xp = array_api_compat.array_namespace(head_gate)
        n_node = head_gate.shape[0]
        gate = xp.reshape(head_gate, (n_node, self.attn_n_focus, self.n_atten_head, 1))
        gate = xp.broadcast_to(
            gate,
            (n_node, self.attn_n_focus, self.n_atten_head, self.head_dim),
        )
        return xp.reshape(gate, (n_node, self.hidden_channels))

    def edge_message(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array]:
        """
        Build the edge message in the global frame.

        Dispatches to the Cartesian product, the SO(2) mixing stack, or the
        rotation-free radial message when no local-frame operation is needed.

        Parameters
        ----------
        x : Array
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : EdgeCache
            Precomputed edge cache.
        radial_feat : Array
            Per-edge radial and type features as in :meth:`call`.

        Returns
        -------
        tuple[Array, Array]
            Global messages with shape (E, D, C_wide) and radial features
            with shape (E, R, C_wide). Row zero holds scalar channels.
            R counts degrees or only the scalar row.
        """
        # === Step 1. Message construction ===
        if self.needs_local_frame:
            x_message, rad_feat = self.so2_message(
                x, edge_cache, radial_feat, functions=functions
            )
        else:
            x_message, rad_feat = self._global_message(x, edge_cache, radial_feat)

        # === Step 2. Optional focus mixing for the attention stream ===
        if self.attn_focus_mix is not None:
            xp = array_api_compat.array_namespace(x_message)
            projected = xp.astype(
                x_message, get_xp_precision(xp, self.compute_precision), copy=False
            )
            x_message = self.attn_focus_mix(projected[:, :, None, :])[:, :, 0, :]
        return x_message, rad_feat

    def _global_message(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
    ) -> tuple[Array, Array]:
        """Build a Cartesian product or per-degree radial scaling in the global basis."""
        xp = array_api_compat.array_namespace(x)
        n_edge = edge_cache.src.shape[0]
        x_src = xp.take(x, edge_cache.src, axis=0)
        rad_feat = radial_feat
        if self.radial_hidden_proj is not None:
            rad_feat = self.radial_hidden_proj(radial_feat)
        if self.edge_cartesian_tp is not None:
            x_message = self.edge_cartesian_tp(
                x_src, edge_cache.edge_vec, rad_feat, edge_cache.edge_len
            )
        else:
            # Scaling all orders of a degree equally commutes with rotation.
            degrees = xp_asarray_nodetach(
                xp, self.degree_index_full[...], device=array_api_compat.device(x)
            )
            x_message = x_src * xp.take(rad_feat, degrees, axis=1)

        if self.focus_compete and self.n_focus > 1:
            focus_gate_src = xp.reshape(
                x_src[:, 0, :] * rad_feat[:, 0, :],
                (n_edge, self.n_focus, self.so2_focus_dim),
            )  # (E, F, Cf)
            alpha = self._focus_alpha(focus_gate_src)
            x_message = xp.reshape(
                xp.reshape(
                    x_message,
                    (n_edge, self.ebed_dim_full, self.n_focus, self.so2_focus_dim),
                )
                * xp.astype(alpha, x_message.dtype)[:, None, :, None],
                (n_edge, self.ebed_dim_full, self.hidden_channels),
            )
        return x_message, rad_feat

    def so2_message(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array]:
        """
        Build edge messages by rotate-to-local, SO(2) mixing, and rotate-back.

        Parameters
        ----------
        x : Array
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : EdgeCache
            Precomputed edge cache.
        radial_feat : Array
            Per-edge radial and type features as in :meth:`call`.

        Returns
        -------
        tuple[Array, Array]
            Global messages with shape (E, D, C_wide) and radial features
            as in :meth:`edge_message`.
        """
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        n_edge = edge_cache.src.shape[0]
        x_local, rad_feat = self._local_message(
            x, edge_cache, radial_feat, functions=functions
        )

        # Rescale the retained orders after lifting them to the global basis.
        x_message = self._rotate_back(x_local, edge_cache, n_edge, functions=functions)
        x_message = x_message * xp.reshape(
            xp_asarray_nodetach(xp, self.rotate_inv_rescale_full[...], device=device),
            (1, -1, 1),
        )
        return x_message, rad_feat

    def _local_message(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array]:
        """Return the mixed local coefficients with shape (E, F, D_m, Cf)."""
        if (conv := functions.layers.get(self)) is not None:
            result = conv.local_message(self, x, edge_cache, radial_feat)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(x)
        device = array_api_compat.device(x)
        x_local, rad_feat = self._rotate_mix(
            x, edge_cache, radial_feat, functions=functions
        )
        # Dynamic degree mixing can change the scalar. Competition reads
        # this input to the stack, before any learned local updates.
        focus_gate_src = (
            x_local[:, :, 0, :] if self.focus_compete and self.n_focus > 1 else None
        )

        def so2_l0_extractor(v: Array) -> Array:
            """Extract scalar features from the edge-major layout (E, F, D_m, Cf)."""
            return xp.reshape(v[:, :, 0, :], (v.shape[0], self.hidden_channels))

        # Depth attention batches the history by edge. Linear layers
        # operate on the transposed, focus-major view.
        history = (
            [xp.permute_dims(x_local, (1, 0, 2, 3))] if self.use_so2_attn_res else None
        )
        for layer_idx, (so2_linear, inter_norm, non_linear) in enumerate(
            zip(
                self.so2_linears,
                self.so2_inter_norms,
                self.non_linearities,
                strict=True,
            )
        ):
            if history is not None:
                x_edge = self.so2_layer_attn_res[layer_idx](
                    sources=history,
                    scalar_extractor=so2_l0_extractor,
                    current_x=xp.permute_dims(x_local, (1, 0, 2, 3)),
                )
                x_local = xp.permute_dims(x_edge, (1, 0, 2, 3))
            residual = x_local
            bias_factor = None
            if layer_idx == 0 and so2_linear.bias0 is not None:
                bias_factor = self._scalar_bias_factor(
                    so2_linear, rad_feat[:, 0, :], edge_cache.edge_env
                )
            x_local = so2_linear(inter_norm(x_local), bias_factor, functions=functions)
            x_local = functions.apply(non_linear, x_local)
            if self.layer_scale:
                scale = xp.reshape(
                    xp_asarray_nodetach(
                        xp, self.adam_so2_layer_scales[layer_idx][...], device=device
                    ),
                    (self.n_focus, 1, 1, self.so2_focus_dim),
                )
                x_local = scale * x_local
            x_local = residual + x_local
            if history is not None:
                history.append(xp.permute_dims(x_local - residual, (1, 0, 2, 3)))

        if focus_gate_src is not None:
            alpha = self._focus_alpha(
                xp.permute_dims(focus_gate_src, (1, 0, 2))
            )  # (E, F)
            x_local = (
                x_local
                * xp.astype(xp.permute_dims(alpha, (1, 0)), x_local.dtype)[
                    ..., None, None
                ]
            )

        return xp.permute_dims(x_local, (1, 0, 2, 3)), rad_feat

    def _scalar_bias_factor(
        self, layer: SO2Linear, radial: Array, envelope: Array
    ) -> Array:
        """Modulate the first scalar bias before adding it to the projection."""
        xp = array_api_compat.array_namespace(radial)
        radial = xp.reshape(radial, (radial.shape[0], self.n_focus, self.so2_focus_dim))
        if layer.out_channels == 2 * self.so2_focus_dim:
            # Both operands of the intermediate grid GLU use the same factors.
            radial = xp.concat([radial, radial], axis=-1)
        return xp.permute_dims(radial, (1, 0, 2)) * xp.reshape(envelope, (1, -1, 1))

    def _rotate_to_local(
        self,
        x: Array,
        edge_cache: EdgeCache,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array | None]:
        """
        Rotate node features into the edge-aligned reduced local frame.

        Parameters
        ----------
        x : Array
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : EdgeCache
            Precomputed edge cache.

        Returns
        -------
        tuple[Array, Array | None]
            ``(x_local, x_dst_local)`` with shapes (E, D_m, C_wide). The
            destination-node projection is built only for the node-wise grid
            product and is ``None`` otherwise.
        """
        if (conv := functions.layers.get(self)) is not None:
            result = conv.rotate_to_local(self, x, edge_cache)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(x)
        D_full = edge_cache.D_full
        D_m_prime = project_wigner(
            D_full,
            self.coeff_index_m,
            edge_cache.D_to_m_cache,
            self.lmax,
            self.mmax,
            axis=1,
        )
        x_src = xp.take(x, edge_cache.src, axis=0)  # (E, D, C_wide)
        destination = destination_operand(self, edge_cache)
        if destination is not None:
            x_src = x_src + xp.take(destination, edge_cache.dst, axis=0)
        x_local = xp_matmul(D_m_prime, x_src)  # (E, D_m, C_wide)
        x_dst_local: Array | None = None
        if self.node_wise_grid_product is not None:
            x_dst = xp.take(x, edge_cache.dst, axis=0)  # (E, D, C_wide)
            x_dst_local = xp_matmul(D_m_prime, x_dst)  # (E, D_m, C_wide)
        return x_local, x_dst_local

    def _rotate_mix(
        self,
        x: Array,
        edge_cache: EdgeCache,
        radial_feat: Array,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array]:
        """
        Rotate the source features and apply the radial degree mixing.

        Each focus stream forms a batch of the order-wise matrix product.
        The local coefficients are transposed to this layout as a view.

        Parameters
        ----------
        x : Array
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : EdgeCache
            Precomputed edge cache.
        radial_feat : Array
            Per-edge radial and type features as in :meth:`call`.

        Returns
        -------
        tuple[Array, Array]
            The mixing-stack input with shape (F, E, D_m, Cf) and the
            radial features with shape (E, lmax+1, C_wide).
        """
        if (conv := functions.layers.get(self)) is not None:
            result = conv.rotate_mix(self, x, edge_cache, radial_feat)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(x)
        n_edge = edge_cache.src.shape[0]

        # === Step 1. Rotate to edge-aligned local frame ===
        x_local, x_dst_local = self._rotate_to_local(x, edge_cache, functions=functions)

        # === Step 2. Project one radial vector per degree ===
        rad_feat = radial_feat
        if self.radial_hidden_proj is not None:
            rad_feat = self.radial_hidden_proj(rad_feat)
        if self.radial_degree_mixer is None:
            scale = expand_degree_axis(rad_feat, self.lmax, self.mmax, axis=1)
            x_local = xp.astype(x_local * scale, x_local.dtype, copy=False)
        else:
            x_local = self.radial_degree_mixer(x_local, rad_feat, functions=functions)
        if self.node_wise_grid_product is not None:
            x_local = x_local + self.node_wise_grid_product(
                x_local, x_dst_local, functions=functions
            )

        # === Step 3. Cast to the focus-major SO(2) mixing layout ===
        x_local = xp.permute_dims(
            xp.reshape(
                x_local,
                (n_edge, self.reduced_dim, self.n_focus, self.so2_focus_dim),
            ),
            (2, 0, 1, 3),
        )  # (F, E, D_m, Cf), strided view
        return x_local, rad_feat

    def _rotate_back(
        self,
        x_local: Array,
        edge_cache: EdgeCache,
        n_edge: int,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """
        Rotate the SO(2) focus-layout features back to the global frame.

        Parameters
        ----------
        x_local : Array
            Local features with shape (E, F, D_m, Cf) in the SO(2) focus layout
            produced by the SO(2) mixing layers.
        edge_cache : EdgeCache
            Precomputed edge cache.
        n_edge : int
            Number of edges E.

        Returns
        -------
        Array
            Global-frame message with shape (E, D, C_wide), before the
            inverse-rotation degree rescale.
        """
        if (conv := functions.layers.get(self)) is not None:
            result = conv.rotate_back(self, x_local, edge_cache, n_edge)
            if result is not None:
                return result
        xp = array_api_compat.array_namespace(x_local)
        Dt_full = edge_cache.Dt_full
        # Restore reduced global layout (E, D_m, C_wide) for inverse rotation.
        x_local = xp.reshape(
            xp.permute_dims(x_local, (0, 2, 1, 3)),
            (n_edge, self.reduced_dim, self.hidden_channels),
        )
        Dt_from_m = project_wigner(
            Dt_full,
            self.coeff_index_m,
            edge_cache.Dt_from_m_cache,
            self.lmax,
            self.mmax,
            axis=2,
        )
        return xp_matmul(Dt_from_m, x_local)  # (E, D, C_wide)

    def _focus_alpha(self, focus_gate_src: Array) -> Array:
        """
        Compute per-focus softmax competition weights from l=0 scalars.

        Parameters
        ----------
        focus_gate_src : Array
            Per-edge l=0 scalar features with shape (E, F, Cf).

        Returns
        -------
        Array
            Label-smoothed competition weights with shape (E, F), in the compute
            dtype.
        """
        xp = array_api_compat.array_namespace(focus_gate_src)
        device = array_api_compat.device(focus_gate_src)
        focus_in = xp.astype(
            focus_gate_src, get_xp_precision(xp, self.compute_precision)
        )
        if self.focus_norm:
            focus_in = self.focus_compete_norm(focus_in)
        focus_logits = xp.sum(
            focus_in
            * xp.permute_dims(
                xp_asarray_nodetach(xp, self.adamw_focus_compete_w[...], device=device),
                (1, 0),
            )[None, :, :],
            axis=2,
        )
        if self.mlp_bias:
            focus_logits = (
                focus_logits
                + xp_asarray_nodetach(xp, self.focus_compete_bias[...], device=device)[
                    None, :
                ]
            )
        focus_logits = focus_logits / self.focus_softmax_tau
        alpha = xp.exp(focus_logits - xp.max(focus_logits, axis=1, keepdims=True))
        alpha = alpha / xp.sum(alpha, axis=1, keepdims=True)
        return alpha * (1.0 - self.focus_label_smoothing) + (
            self.focus_label_smoothing / float(self.n_focus)
        )

    def _build_so2_mixing(
        self,
        *,
        seed_so2_stack: int | list[int] | None,
        seed_non_linearities: int | list[int] | None,
        seed_depth_attn: int | list[int] | None,
        trainable: bool,
    ) -> None:
        """
        Build the SO(2) rotation-frame mixing stack.

        Populates the m-major reduced-layout buffers, the multi-layer
        ``SO2Linear`` stack, its intermediate norms and nonlinearities, the
        optional depth-wise attention residuals, and the optional per-layer
        LayerScale. These are the SO(2)-only tensors; they are skipped entirely
        when ``edge_cartesian`` is True.

        Parameters
        ----------
        seed_so2_stack : int | list[int] | None
            Seed for the ``SO2Linear`` layers.
        seed_non_linearities : int | list[int] | None
            Seed for the intermediate nonlinearities.
        seed_depth_attn : int | list[int] | None
            Seed for the depth-wise attention residuals.
        trainable : bool
            Whether parameters are trainable.
        """
        # === Step 1. Precompute coefficient indices for m-major reduced layout ===
        coeff_index_m, degree_index_m = coefficient_layout(
            self.lmax, self.mmax, m_major=True
        )
        degree_index_full = map_degree_idx(self.lmax)
        rotate_inv_rescale_full = build_rotate_inv_rescale(
            lmax=self.lmax,
            mmax=self.mmax,
            degree_index=degree_index_full,
        ).astype(PRECISION_DICT[self.compute_precision])
        set_buffer(self, "coeff_index_m", coeff_index_m)
        set_buffer(self, "degree_index_m", degree_index_m)
        # Packed (l, m) -> l index, used by the rotation-free radial message to
        # broadcast each degree's radial weight over its orders.
        set_buffer(self, "degree_index_full", degree_index_full)
        set_buffer(self, "rotate_inv_rescale_full", rotate_inv_rescale_full)
        self.reduced_dim = int(coeff_index_m.size)

        # === Step 2. Multiple SO2Linear layers ===
        linears = [
            SO2Linear(
                parity=self.parity,
                lmax=self.lmax,
                mmax=self.mmax,
                in_channels=self.so2_focus_dim,
                out_channels=(
                    2 * self.so2_focus_dim
                    if self.s2_activation and i < self.mixing_layers - 1
                    else self.so2_focus_dim
                ),
                n_focus=self.n_focus,
                precision=self.precision,
                mlp_bias=self.mlp_bias,
                seed=child_seed(seed_so2_stack, i),
                trainable=trainable,
            )
            for i in range(self.mixing_layers)
        ]
        self.so2_linears = ModuleList(linears)

        # === Step 3. Intermediate norms (the last layer always uses Identity) ===
        inter_norms: list[Module] = []
        for i in range(self.mixing_layers):
            if self.so2_norm and i < self.mixing_layers - 1:
                inter_norms.append(
                    ReducedEquivariantRMSNorm(
                        lmax=self.lmax,
                        mmax=self.mmax,
                        channels=self.so2_focus_dim,
                        degree_index_m=degree_index_m,
                        n_focus=self.n_focus,
                        precision=self.compute_precision,
                        trainable=trainable,
                    )
                )
            else:
                inter_norms.append(Identity())
        self.so2_inter_norms = ModuleList(inter_norms)

        # === Step 4. Intermediate non-linearity (the last layer stays linear) ===
        # Intermediate layers use an S² grid GLU or a coefficient gate
        # in focus-major layout.
        non_linearities: list[Module] = []
        for i in range(self.mixing_layers):
            if i >= self.mixing_layers - 1:
                non_linearities.append(Identity())
            elif self.s2_activation:
                non_linearities.append(
                    S2GridNet(
                        parity=self.parity,
                        lmax=self.lmax,
                        mmax=self.mmax,
                        channels=self.so2_focus_dim,
                        n_focus=self.n_focus,
                        mode="self",
                        op_type="glu",
                        precision=self.compute_precision,
                        layout="fndc",
                        coefficient_layout="m_major",
                        grid_method=self.s2_grid_method,
                        mlp_bias=self.mlp_bias,
                        trainable=trainable,
                        seed=child_seed(seed_non_linearities, i),
                    )
                )
            else:
                non_linearities.append(
                    GatedActivation(
                        lmax=self.lmax,
                        mmax=self.mmax,
                        channels=self.so2_focus_dim,
                        n_focus=self.n_focus,
                        precision=self.compute_precision,
                        activation_function=self.activation_function,
                        mlp_bias=self.mlp_bias,
                        layout="fndc",
                        trainable=trainable,
                        seed=child_seed(seed_non_linearities, i),
                    )
                )
        self.non_linearities = ModuleList(non_linearities)

        # === Step 5. Optional depth-wise attention residuals across SO(2) layers ===
        if self.use_so2_attn_res:
            attention = [
                DepthAttnRes(
                    channels=self.hidden_channels,
                    input_dependent=self.so2_attn_res_mode == "dependent",
                    eps=self.eps,
                    bias=self.mlp_bias,
                    precision=self.compute_precision,
                    trainable=trainable,
                    seed=child_seed(seed_depth_attn, i),
                )
                for i in range(self.mixing_layers)
            ]
            self.so2_layer_attn_res = ModuleList(attention)
        else:
            self.so2_layer_attn_res = None

        # === Step 6. Optional per-layer LayerScale for SO(2) residual branches ===
        if self.layer_scale:
            scales = [
                np.ones(
                    (self.n_focus, self.so2_focus_dim),
                    dtype=PRECISION_DICT[self.precision.lower()],
                )
                * 1e-3
                for _ in range(self.mixing_layers)
            ]
            self.adam_so2_layer_scales = parameter_list(
                self, scales, trainable=self.trainable
            )
        else:
            self.adam_so2_layer_scales = None

    _MIXING_STACK = (
        "so2_linears",
        "so2_inter_norms",
        "non_linearities",
        "so2_layer_attn_res",
    )
    _ATTENTION_VARIABLES = (
        "adamw_attn_logit_w",
        "adamw_attn_z_bias_raw",
        "adamw_attn_gate_w",
        "adamw_focus_compete_w",
        "focus_compete_bias",
    )

    _VARIABLE_MODULES = (
        "edge_cartesian_tp",
        "node_cartesian_tp",
        "attn_qk_norm",
        "attn_q_proj",
        "attn_k_proj",
        "attn_focus_mix",
        "attn_v_proj",
        "attn_o_proj",
        "attn_output_gate_norm",
        "focus_compete_norm",
        "radial_hidden_proj",
        "radial_degree_mixer",
        "node_wise_grid_product",
        "message_node_grid_product",
        "pre_focus_mix",
        "dst_focus_mix",
        "post_focus_mix",
    )

    def _variables(self) -> dict[str, np.ndarray]:
        """Collect variables under their PyTorch state-dict names."""
        variables = collect_module_variables(
            self, self._VARIABLE_MODULES, self._MIXING_STACK
        )
        if self.adam_so2_layer_scales is not None:
            for i, value in enumerate(self.adam_so2_layer_scales):
                variables[f"adam_so2_layer_scales.{i}"] = to_numpy_array(value)
        for name in self._ATTENTION_VARIABLES:
            value = getattr(self, name)
            if value is not None:
                variables[name] = to_numpy_array(value)
        return variables

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        """Load variables under their PyTorch state-dict names."""
        restore_module_variables(
            self, variables, self._VARIABLE_MODULES, self._MIXING_STACK
        )
        if self.adam_so2_layer_scales is not None:
            restore_parameter_list(self, variables, "adam_so2_layer_scales")
        for name in self._ATTENTION_VARIABLES:
            value = variables.get(name)
            if (value is None) != (getattr(self, name) is None):
                raise ValueError(
                    f"SO2Convolution weight {name!r} does not match the configuration"
                )
            if value is not None:
                restore_weights(self, variables, name)

    def serialize(self) -> dict[str, Any]:
        """Serialize the SO2Convolution to a dict."""
        return {
            "@class": "SO2Convolution",
            "@version": 1,
            "config": {
                "lmax": self.lmax,
                "parity": self.parity,
                "mmax": self.mmax,
                "kmax": self.kmax,
                "channels": self.channels,
                "n_focus": self.n_focus,
                "focus_dim": self.focus_dim,
                "focus_compete": self.focus_compete,
                "focus_norm": self.focus_norm,
                "so2_norm": self.so2_norm,
                "mixing_layers": self.mixing_layers,
                "so2_attn_res": self.so2_attn_res_mode,
                "layer_scale": self.layer_scale,
                "n_atten_head": self.n_atten_head,
                "atten_f_mix": self.atten_f_mix,
                "atten_v_proj": self.use_atten_v_proj,
                "atten_o_proj": self.use_atten_o_proj,
                "s2_activation": self.s2_activation,
                "node_wise_grid_mlp": self.node_wise_grid_mlp,
                "node_wise_grid_branch": self.node_wise_grid_branch,
                "message_node_grid_mlp": self.message_node_grid_mlp,
                "message_node_grid_branch": self.message_node_grid_branch,
                "node_wise_s2": self.node_wise_s2,
                "node_wise_so3": self.node_wise_so3,
                "message_node_s2": self.message_node_s2,
                "message_node_so3": self.message_node_so3,
                "lebedev_quadrature": self.lebedev_quadrature,
                "activation_function": self.activation_function,
                "mlp_bias": self.mlp_bias,
                "radial_so2_mode": self.radial_so2_mode,
                "radial_so2_rank": self.radial_so2_rank,
                **({"two_source_message": True} if self.two_source_message else {}),
                **({"radial_preprojected": True} if self.radial_preprojected else {}),
                "edge_cartesian": self.edge_cartesian,
                "node_cartesian": self.node_cartesian,
                "eps": self.eps,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SO2Convolution:
        """Deserialize an SO2Convolution from a dict."""
        config, variables = read_layer_record(data, "SO2Convolution")
        config = {**config, "precision": str(config["precision"])}
        obj = cls(**config)
        obj._load_variables(variables)
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.n_atten_head > 0:
            yield self.adamw_attn_logit_w, "adamw"
            yield self.adamw_attn_z_bias_raw, "adam"
            yield self.adamw_attn_gate_w, "adamw"
        if self.adamw_focus_compete_w is not None:
            yield self.adamw_focus_compete_w, "adamw"
        if self.focus_compete_bias is not None:
            yield self.focus_compete_bias, "adam"
        if self.adam_so2_layer_scales is not None:
            for scale in self.adam_so2_layer_scales:
                yield scale, "adam"

    def _register_inference_buffer(self, name: str, weight: torch.Tensor) -> None:
        """Keep prepared layouts separate from fixed geometric tables."""
        self.register_buffer(name, weight, persistent=False)
        self._packed_weight_names.add(name)

    def _clear_inference_weights(self) -> None:
        """Discard packed layouts derived from the convolution weights."""
        super()._clear_inference_weights()
        for name in self._packed_weight_names:
            delattr(self, name)
        self._packed_weight_names.clear()
