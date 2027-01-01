# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.composition.evaluation.computation import (
    RowExchange,
    has_local_mapping,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.descriptor.blocks.message_passing import (
    MessagePassingLayer,
    _cal_grrg,
    _cal_hg,
    _make_nei_g1,
    combine_updates,
    get_residual,
    local_feature_mapping,
    restore_block,
    symmetrization_op,
    validate_update,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    DescriptorBlock,
    FeatureMapping,
    neighbor_capacity,
    validate_axis_neuron,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
    compute_exp_sw,
    compute_smooth_weight,
    slot_env_mat,
    validate_switch,
)
from deepmd.dpmodel.neighbor.local.edge_pairs import (
    center_edge_pairs,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.selection import (
    mixed_slots,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.state.module import (
    parameter_list,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.stats.env_mat import (
    compute_env_stats,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    Array,
    statically_compatible_shape,
    to_numpy_array,
    xp_take_along_axis,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_sum,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa3.descriptor import (
        RepFlowArgs,
    )


ANGLE_EPS = 1e-6


def graph_angle_cos(
    angle_index: Array | tuple[Array, Array],
    edge_vec: Array,
    eps: float = ANGLE_EPS,
    *,
    length: Array | None = None,
) -> Array:
    """Compute the regularized cosine for each pair of edge vectors.

    Parameters
    ----------
    angle_index
        Edge indices with shape (2, A) or a pair of arrays with shape (A,).
    edge_vec
        Neighbor displacements with shape (E, 3).
    eps
        Added to each norm. The cosine is scaled by ``1 - eps``.
    length
        Optional differentiable norms of ``edge_vec`` with shape (E, 1).

    Returns
    -------
    Array
        Cosines with shape (A,). Padded pairs require masking before reduction.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    if length is None:
        length = safe_for_vector_norm(edge_vec, axis=-1, keepdims=True)
    # Each edge can participate in many pairs. Normalize on the edge axis.
    unit = edge_vec / (length + eps)
    if isinstance(angle_index, tuple):
        first, second = angle_index
    else:
        first, second = angle_index[0, :], angle_index[1, :]
    va = xp_take_rows(unit, first)
    vb = xp_take_rows(unit, second)
    return xp.sum(va * vb, axis=-1) * (1.0 - eps)


def validate_repflow(
    options: "RepFlowArgs | DescrptBlockRepflows",
) -> tuple[int, int]:
    """Check the update settings and resolve node and edge widths for angles."""
    validate_update(options.update_style, options.update_residual_init)
    if (
        options.n_dim <= 0
        or options.e_dim <= 0
        or (options.update_angle and options.a_dim <= 0)
    ):
        raise ValueError(
            "Active feature widths must be positive, got "
            f"n_dim={options.n_dim}, e_dim={options.e_dim}, a_dim={options.a_dim}."
        )
    if not np.isfinite(options.fix_stat_std) or options.fix_stat_std < 0:
        raise ValueError(
            f"Expected finite nonnegative fix_stat_std, got {options.fix_stat_std}."
        )
    if options.sequential_update and (
        not options.update_angle or options.update_style != "res_residual"
    ):
        raise ValueError(
            "sequential_update requires update_angle=True and "
            f"update_style='res_residual', got {options.update_angle} and "
            f"{options.update_style!r}."
        )
    if options.n_multi_edge_message < 1:
        raise ValueError(
            f"Expected n_multi_edge_message >= 1, got {options.n_multi_edge_message}."
        )
    if options.use_dynamic_sel and not options.smooth_edge_update:
        raise ValueError("use_dynamic_sel requires smooth_edge_update=True.")
    if not np.isfinite(options.sel_reduce_factor) or options.sel_reduce_factor <= 0:
        raise ValueError(
            f"sel_reduce_factor must be finite and positive, got {options.sel_reduce_factor}."
        )
    e_sel = options.e_sel
    if isinstance(e_sel, list):
        e_sel = neighbor_capacity(e_sel, "e_sel")
    if e_sel <= 0 or not 0 <= options.a_sel <= e_sel:
        raise ValueError(
            "e_sel must be positive and cover the angular prefix, "
            f"got e_sel={e_sel}, a_sel={options.a_sel}."
        )
    if options.a_rcut > options.e_rcut:
        raise ValueError(
            f"a_rcut ({options.a_rcut}) cannot exceed e_rcut ({options.e_rcut})."
        )
    rate = options.a_compress_rate
    edge_rate = options.a_compress_e_rate
    if not rate or not options.update_angle:
        return options.n_dim, options.e_dim
    if edge_rate < 0:
        raise ValueError(f"Expected nonnegative a_compress_e_rate, got {edge_rate}.")
    if rate < 0 or (options.a_dim * edge_rate) % (2 * rate):
        raise ValueError(
            "Angular compression requires a_dim * a_compress_e_rate to be "
            f"divisible by 2 * a_compress_rate, got {options.a_dim} * {edge_rate} "
            f"and 2 * {rate}."
        )
    # The node projection keeps whole channels. Split the corresponding
    # edge budget between ij and ik after applying the edge multiplier.
    node_width = options.a_dim // rate
    edge_width, remainder = divmod(node_width * edge_rate, 2)
    if remainder:
        raise ValueError(
            f"Cannot split {node_width * edge_rate} angular channels evenly "
            "between the two edges."
        )
    if options.a_compress_use_split and (
        node_width > options.n_dim or edge_width > options.e_dim
    ):
        raise ValueError(
            f"Angular splitting needs {node_width} node and {edge_width} edge "
            f"channels, got n_dim={options.n_dim} and e_dim={options.e_dim}."
        )
    return node_width, edge_width


def _effective_capacity(capacity: int, dynamic: bool, factor: float) -> float:
    """Normalize by the configured capacity independently of the edge layout."""
    return capacity / (factor if dynamic else 1.0)


def _graph_index(
    nlist: Array,
    nlist_mask: Array,
    pairs: Array | None,
    nall: int,
    use_loc_mapping: bool = True,
) -> tuple[Array, Array | None]:
    """Index flattened edge and angle messages in frame and slot order.

    Parameters
    ----------
    nlist
        Neighbor indices with shape (nf, nloc, nnei). Padding addresses
        atom zero. With local mapping, indices already address local owners.
    nlist_mask
        Valid edge slots with shape (nf, nloc, nnei).
    pairs
        Eligible edge pairs in the prefix, with shape (nf, nloc, na, na),
        or None for layers without angular messages.
    nall
        Number of extended atoms per frame.
    use_loc_mapping
        Whether neighbor indices refer to local atoms.

    Returns
    -------
    edge_index
        Center and neighbor rows with shape (2, E).
    angle_index
        Center rows and edge pairs (ij, ik) with shape (3, A). Both orders
        and the diagonal participate in the angular reduction. Omitted when
        no angular mask is supplied.
    """
    xp = array_api_compat.array_namespace(nlist, nlist_mask)
    nf, nloc, _ = nlist.shape
    dev = array_api_compat.device(nlist)
    centers = xp.arange(nf * nloc, dtype=nlist.dtype, device=dev)
    centers = xp.reshape(centers, (nf, nloc))
    offset = xp.arange(nf, dtype=nlist.dtype, device=dev) * (
        nloc if use_loc_mapping else nall
    )
    owner = xp.broadcast_to(centers[:, :, None], nlist.shape)
    neighbor = nlist + offset[:, None, None]
    valid = xp.astype(nlist_mask, xp.bool, copy=False)
    edge_index = xp.stack([owner[valid], neighbor[valid]])
    if pairs is None:
        return edge_index, None
    na = pairs.shape[2]
    # The prefix count gives the compact edge ID of every valid slot,
    # including when exclusions leave holes in the angular prefix.
    flags = xp.astype(xp.reshape(valid, (-1,)), nlist.dtype)
    slots = xp.cumulative_sum(flags, dtype=nlist.dtype) - 1
    prefix = xp.reshape(slots, nlist.shape)[:, :, :na]
    shape = pairs.shape
    center = xp.broadcast_to(centers[:, :, None, None], shape)
    ij = xp.broadcast_to(prefix[:, :, :, None], shape)
    ik = xp.broadcast_to(prefix[:, :, None, :], shape)
    angle_index = xp.stack([center[pairs], ij[pairs], ik[pairs]])
    return edge_index, angle_index


def _cal_hg_dynamic(
    flat_edge_ebd: Array,
    flat_h2: Array,
    flat_sw: Array,
    owner: Array,
    nb: int,
    nloc: int,
    scale_factor: float,
) -> Array:
    """Sum switch-weighted edge outer products by center.

    The owner indices address all frames together. Apply the normalization
    factor after restoring the shape (nb, nloc, 3, e_dim).
    """
    xp = array_api_compat.array_namespace(flat_edge_ebd, flat_h2, flat_sw, owner)
    e_dim = flat_edge_ebd.shape[-1]
    flat_edge_ebd = flat_edge_ebd * flat_sw[:, None]
    products = xp.reshape(
        flat_h2[:, :, None] * flat_edge_ebd[:, None, :], (-1, 3 * e_dim)
    )
    hg = segment_sum(products, owner, nb * nloc)
    return xp.reshape(hg, (nb, nloc, 3, e_dim)) * scale_factor


def _layer_options(owner: "DescrptBlockRepflows") -> dict:
    """Record the effective RepFlow settings for each layer."""
    return {
        "e_rcut": owner.e_rcut,
        "e_rcut_smth": owner.e_rcut_smth,
        "e_sel": owner.sel,
        "a_rcut": owner.a_rcut,
        "a_rcut_smth": owner.a_rcut_smth,
        "a_sel": owner.a_sel,
        "ntypes": owner.ntypes,
        "n_dim": owner.n_dim,
        "e_dim": owner.e_dim,
        "a_dim": owner.a_dim,
        "a_compress_rate": owner.a_compress_rate,
        "a_compress_e_rate": owner.a_compress_e_rate,
        "a_compress_use_split": owner.a_compress_use_split,
        "n_multi_edge_message": owner.n_multi_edge_message,
        "axis_neuron": owner.axis_neuron,
        "update_angle": owner.update_angle,
        "activation_function": owner.activation_function,
        "update_style": owner.update_style,
        "update_residual": owner.update_residual,
        "update_residual_init": owner.update_residual_init,
        "precision": owner.precision,
        "optim_update": owner.optim_update,
        "smooth_edge_update": owner.smooth_edge_update,
        "use_dynamic_sel": owner.use_dynamic_sel,
        "sel_reduce_factor": owner.sel_reduce_factor,
        "sequential_update": owner.sequential_update,
    }


class RepFlowLayer(MessagePassingLayer):
    r"""Residual node/edge/angle update :math:`(n,e,a)^{l+1}=\Phi_l(n,e,a)`."""

    _projections = (
        "node_self_mlp",
        "node_sym_linear",
        "node_edge_linear",
        "edge_self_linear",
        "a_compress_n_linear",
        "a_compress_e_linear",
        "edge_angle_linear1",
        "edge_angle_linear2",
        "angle_self_linear",
    )
    _residuals = ("n_residual", "e_residual", "a_residual")

    def __init__(
        self,
        block: "DescrptBlockRepflows",
        *,
        output_angles: bool,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.n_dim = n_dim = block.n_dim
        self.e_dim = e_dim = block.e_dim
        self.a_dim = block.a_dim
        self.a_sel = block.a_sel
        self.axis_neuron = block.axis_neuron
        self.n_multi_edge_message = block.n_multi_edge_message
        self.update_angle = block.update_angle
        self.output_angles = output_angles
        self.act = block.act
        self.update_style = block.update_style
        self.a_compress_rate = block.a_compress_rate
        self.a_compress_use_split = block.a_compress_use_split
        self.optim_update = block.optim_update
        self.smooth_edge_update = block.smooth_edge_update
        self.use_dynamic_sel = block.use_dynamic_sel
        self.sequential_update = block.sequential_update
        self.n_a_compress_dim = block.n_a_compress_dim
        self.e_a_compress_dim = block.e_a_compress_dim
        self.edge_norm = block.edge_norm
        self.angle_norm = block.angle_norm
        precision = block.precision
        residual = partial(
            get_residual,
            scale=block.update_residual,
            mode=block.update_residual_init,
            precision=precision,
            trainable=trainable,
        )
        n_residual = []
        e_residual = []
        a_residual = []
        self.edge_info_dim = self.n_dim * 2 + self.e_dim

        # node self mlp
        self.node_self_mlp = NativeLayer(
            n_dim,
            n_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            n_residual.append(residual(n_dim, seed=child_seed(seed, 1)))

        # node sym (grrg + drrd)
        self.n_sym_dim = n_dim * self.axis_neuron + e_dim * self.axis_neuron
        self.node_sym_linear = NativeLayer(
            self.n_sym_dim,
            n_dim,
            precision=precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            n_residual.append(residual(n_dim, seed=child_seed(seed, 3)))

        # node edge message
        self.node_edge_linear = NativeLayer(
            self.edge_info_dim,
            self.n_multi_edge_message * n_dim,
            precision=precision,
            seed=child_seed(seed, 4),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            for head_index in range(self.n_multi_edge_message):
                n_residual.append(
                    residual(n_dim, seed=child_seed(child_seed(seed, 5), head_index))
                )

        # edge self message
        self.edge_self_linear = NativeLayer(
            self.edge_info_dim,
            e_dim,
            precision=precision,
            seed=child_seed(seed, 6),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            e_residual.append(residual(e_dim, seed=child_seed(seed, 7)))

        self.a_compress_n_linear = None
        self.a_compress_e_linear = None
        if self.update_angle:
            if self.a_compress_rate and not self.a_compress_use_split:
                self.a_compress_n_linear = NativeLayer(
                    n_dim,
                    self.n_a_compress_dim,
                    precision=precision,
                    bias=False,
                    seed=child_seed(seed, 8),
                    trainable=trainable,
                )
                self.a_compress_e_linear = NativeLayer(
                    e_dim,
                    self.e_a_compress_dim,
                    precision=precision,
                    bias=False,
                    seed=child_seed(seed, 9),
                    trainable=trainable,
                )
            self.angle_dim = (
                self.a_dim + self.n_a_compress_dim + 2 * self.e_a_compress_dim
            )

            # edge angle message
            self.edge_angle_linear1 = NativeLayer(
                self.angle_dim,
                self.e_dim,
                precision=precision,
                seed=child_seed(seed, 10),
                trainable=trainable,
            )
            self.edge_angle_linear2 = NativeLayer(
                self.e_dim,
                self.e_dim,
                precision=precision,
                seed=child_seed(seed, 11),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                e_residual.append(residual(self.e_dim, seed=child_seed(seed, 12)))

            # angle self message
            self.angle_self_linear = NativeLayer(
                self.angle_dim,
                self.a_dim,
                precision=precision,
                seed=child_seed(seed, 13),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                a_residual.append(residual(self.a_dim, seed=child_seed(seed, 14)))
        else:
            self.angle_self_linear = None
            self.edge_angle_linear1 = None
            self.edge_angle_linear2 = None
            self.angle_dim = 0

        # Residual scales follow the projections in optimizer order and remain
        # trainable even when the projections are frozen.
        self.n_residual = parameter_list(self, n_residual)
        self.e_residual = parameter_list(self, e_residual)
        self.a_residual = parameter_list(self, a_residual)

    def _angle_projections(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        linear: NativeLayer,
    ) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
        """Project channels before expanding the node and edge axes to pairs."""
        xp = array_api_compat.array_namespace(angles, nodes, edges)
        assert linear is not None and linear.b is not None
        # The projection follows the concatenation order (angle, center, ik, ij).
        a = angles.shape[-1]
        n = a + nodes.shape[-1]
        k = n + edges.shape[-1]
        assert k + edges.shape[-1] == linear.w.shape[0]
        angle = xp.matmul(angles, linear.w[:a, :])
        center = xp.matmul(nodes, linear.w[a:n, :]) if self.n_a_compress_dim else None
        if self.e_a_compress_dim:
            ik = xp.matmul(edges, linear.w[n:k, :])
            ij = xp.matmul(edges, linear.w[k:, :])
        else:
            ik = ij = None
        return linear.b, angle, center, ik, ij

    def optim_angle_update(
        self,
        angle_ebd: Array,
        node_ebd: Array,
        edge_ebd: Array,
        linear: NativeLayer,
    ) -> Array:
        bias, angle, center, ik, ij = self._angle_projections(
            angle_ebd, node_ebd, edge_ebd, linear
        )
        result = bias
        if center is not None:
            result = result + center[:, :, None, None, :]
        if ik is not None and ij is not None:
            result = result + ik[:, :, None, :, :] + ij[:, :, :, None, :]
        return result + angle

    def optim_angle_update_dynamic(
        self,
        flat_angle_ebd: Array,
        node_ebd: Array,
        flat_edge_ebd: Array,
        n2a_index: Array,
        eij2a_index: Array,
        eik2a_index: Array,
        linear: NativeLayer,
        gather: Callable = xp_take_rows,
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, angle, center, ik, ij = self._angle_projections(
            flat_angle_ebd, node_ebd, flat_edge_ebd, linear
        )
        result = bias
        if center is not None:
            result = result + gather(
                xp.reshape(center, (-1, center.shape[-1])), n2a_index
            )
        if ik is not None and ij is not None:
            result = result + gather(ik, eik2a_index) + gather(ij, eij2a_index)
        return result + angle

    def _edge_weights(self, linear: NativeLayer) -> tuple[Array, Array, Array, Array]:
        """Partition the affine map by center, neighbor and edge channel."""
        n = self.n_dim
        assert linear.b is not None and linear.w.shape[0] == self.edge_info_dim
        return linear.b, linear.w[:n, :], linear.w[n : 2 * n, :], linear.w[2 * n :, :]

    def optim_edge_update(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        edge_ebd: Array,
        nlist: Array,
        linear: NativeLayer,
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, local, extended, edge = self._edge_weights(linear)
        center = xp.matmul(node_ebd, local)
        neighbor = _make_nei_g1(xp.matmul(node_ebd_ext, extended), nlist)
        return bias + center[:, :, None, :] + xp.matmul(edge_ebd, edge) + neighbor

    def optim_edge_update_dynamic(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        flat_edge_ebd: Array,
        n2e_index: Array,
        n_ext2e_index: Array,
        linear: NativeLayer,
        gather: Callable = xp_take_rows,
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, local, extended, edge = self._edge_weights(linear)
        center = xp.matmul(node_ebd, local)
        center = gather(xp.reshape(center, (-1, center.shape[-1])), n2e_index)
        neighbor = xp.matmul(node_ebd_ext, extended)
        neighbor = gather(xp.reshape(neighbor, (-1, neighbor.shape[-1])), n_ext2e_index)
        return bias + center + xp.matmul(flat_edge_ebd, edge) + neighbor

    def call(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        edge_ebd: Array,
        h2: Array,
        angle_ebd: Array | None,
        nlist: Array,
        nlist_mask: Array,
        sw: Array,
        a_nlist_mask: Array | None,
        a_sw: Array | None,
        edge_index: Array | None,
        angle_index: Array | None,
    ) -> tuple[Array, Array, Array | None]:
        """Update nodes, edges and optional angles in the neighbor-list layout.

        Node rows have shape (nf, nloc, n_dim) and neighbor indices address
        the extended node rows. Dense edges and their switch and mask use
        (nf, nloc, nnei), with three vector components in ``h2``. Angles use
        the square of the angular prefix at each center.

        Dynamic selection packs edge and angle features as (E, e_dim) and
        (A, a_dim). The rows of ``edge_index`` identify centers and neighbors.
        The rows of ``angle_index`` identify centers and edges ij and ik.
        Each returned feature retains the layout of its input.
        """
        nb, nloc, nnei = nlist.shape
        assert statically_compatible_shape(node_ebd.shape[:2], (nb, nloc))
        edge_rows = angle_rows = None
        if self.use_dynamic_sel:
            assert edge_index is not None
            owner = edge_index[0, :]
            assert statically_compatible_shape(h2.shape, (owner.shape[0], 3))
            edge_rows = (owner, edge_index[1, :])
            if angle_index is not None:
                angle_rows = (angle_index[0, :], angle_index[1, :], angle_index[2, :])
        else:
            assert statically_compatible_shape(h2.shape[:3], (nb, nloc, nnei))

        return self._update(
            node_ebd,
            node_ebd_ext,
            edge_ebd,
            h2,
            angle_ebd,
            sw,
            a_sw,
            a_nlist_mask,
            edge_index=edge_rows,
            angle_index=angle_rows,
            nlist=nlist,
            nlist_mask=nlist_mask,
        )

    def _update(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        edge_ebd: Array,
        h2: Array,
        angle_ebd: Array | None,
        sw: Array,
        a_sw: Array | None,
        angular: Array | None,
        *,
        edge_index: tuple[Array, Array] | None,
        angle_index: tuple[Array, Array, Array] | None,
        nlist: Array | None = None,
        nlist_mask: Array | None = None,
        gather: Callable = xp_take_rows,
    ) -> tuple[Array, Array, Array | None]:
        """Apply one RepFlow layer with either indexed or rectangular messages.

        Indexed edges carry (center, neighbor). The angle tuple holds the
        center index and the two edge IDs (ij, ik) for each angle.
        The storage layout is independent of the selection normalization.
        Sequential updates propagate each residual immediately, while
        parallel updates read the inputs of the layer throughout.
        """
        xp = array_api_compat.array_namespace(node_ebd)
        if edge_index is None:
            assert nlist is not None
            neighbors = _make_nei_g1(node_ebd_ext, nlist)
        else:
            neighbors = gather(
                xp.reshape(node_ebd_ext, (-1, self.n_dim)), edge_index[1]
            )

        # Parallel layers evaluate node messages on the input edges first.
        # Keeping the gather next to its reductions preserves their ordering
        # in the compiled backward of the force loss.
        node_inputs = (
            node_ebd,
            node_ebd_ext,
            neighbors,
            h2,
            sw,
            edge_index,
            nlist,
            nlist_mask,
        )
        if not self.sequential_update:
            node_updated = self._update_nodes(edge_ebd, *node_inputs, gather=gather)

        edge_self = self._edge_message(
            node_ebd,
            node_ebd_ext,
            edge_ebd,
            neighbors,
            edge_index,
            nlist,
            self.edge_self_linear,
            gather=gather,
        )
        if self.update_angle:
            assert angle_ebd is not None and a_sw is not None and angular is not None
            edges_for_angle = (
                edge_ebd + self.e_residual[0] * edge_self
                if self.sequential_update
                else edge_ebd
            )
            node_input, edge_input = self._prepare_angle_embeddings(
                node_ebd, edges_for_angle, angular if angle_index is None else None
            )
            if self.sequential_update:
                angle_ebd = self._update_angles(
                    angle_ebd, node_input, edge_input, angle_index, gather=gather
                )
            assert self.edge_angle_linear1 is not None
            edge_angle = self._reduce_angles(
                self._angle_message(
                    angle_ebd,
                    node_input,
                    edge_input,
                    angle_index,
                    self.edge_angle_linear1,
                    gather=gather,
                ),
                edges_for_angle,
                a_sw,
                angular,
                angle_index,
            )
            if self.sequential_update:
                edge_updated = edges_for_angle + self.e_residual[1] * edge_angle
            else:
                edge_updated = combine_updates(
                    [edge_ebd, edge_self, edge_angle],
                    self.update_style,
                    self.e_residual,
                )
                if self.output_angles:
                    angle_ebd = self._update_angles(
                        angle_ebd, node_input, edge_input, angle_index, gather=gather
                    )
        else:
            edge_updated = combine_updates(
                [edge_ebd, edge_self], self.update_style, self.e_residual
            )

        if self.sequential_update:
            node_updated = self._update_nodes(edge_updated, *node_inputs, gather=gather)
        return node_updated, edge_updated, angle_ebd

    def _update_nodes(
        self,
        edges: Array,
        node_ebd: Array,
        node_ebd_ext: Array,
        neighbors: Array,
        h2: Array,
        sw: Array,
        edge_index: tuple[Array, Array] | None,
        nlist: Array | None,
        nlist_mask: Array | None,
        gather: Callable = xp_take_rows,
    ) -> Array:
        """Combine node self, symmetrization and per-head edge messages."""
        xp = array_api_compat.array_namespace(node_ebd)
        node_updates = [node_ebd, self.act(self.node_self_mlp(node_ebd))]
        node_updates.append(
            self._node_sym(edges, neighbors, h2, sw, edge_index, nlist_mask, node_ebd)
        )
        message = self._edge_message(
            node_ebd,
            node_ebd_ext,
            edges,
            neighbors,
            edge_index,
            nlist,
            self.node_edge_linear,
            gather=gather,
        )
        message = message * sw[..., None]
        nb, nloc = node_ebd.shape[:2]
        if edge_index is None:
            message = xp.sum(message, axis=-2)
        else:
            message = segment_sum(message, edge_index[0], nb * nloc)
        message = (
            xp.reshape(message, (nb, nloc, self.n_multi_edge_message, self.n_dim))
            / self.edge_norm
        )
        for head in range(self.n_multi_edge_message):
            node_updates.append(message[:, :, head, :])
        return combine_updates(node_updates, self.update_style, self.n_residual)

    def _node_sym(
        self,
        edges: Array,
        neighbors: Array,
        h2: Array,
        sw: Array,
        edge_index: tuple[Array, Array] | None,
        nlist_mask: Array | None,
        node_ebd: Array,
    ) -> Array:
        """Contract edge and neighboring node channels with the same vectors."""
        xp = array_api_compat.array_namespace(edges)
        nb, nloc = node_ebd.shape[:2]
        invariants = []
        for features in (edges, neighbors):
            if edge_index is None:
                assert nlist_mask is not None
                sym = symmetrization_op(features, h2, nlist_mask, sw, self.axis_neuron)
            else:
                hg = _cal_hg_dynamic(
                    features, h2, sw, edge_index[0], nb, nloc, self.edge_norm ** (-0.5)
                )
                sym = _cal_grrg(hg, self.axis_neuron)
            invariants.append(sym)
        return self.act(self.node_sym_linear(xp.concat(invariants, axis=-1)))

    def _edge_message(
        self,
        nodes: Array,
        extended: Array,
        edges: Array,
        neighbors: Array,
        edge_index: tuple[Array, Array] | None,
        nlist: Array | None,
        linear: NativeLayer,
        gather: Callable = xp_take_rows,
    ) -> Array:
        """Project the center, neighbor and edge channels in checkpoint order."""
        if self.optim_update:
            if edge_index is not None:
                return self.act(
                    self.optim_edge_update_dynamic(
                        nodes, extended, edges, *edge_index, linear, gather=gather
                    )
                )
            assert nlist is not None
            return self.act(
                self.optim_edge_update(nodes, extended, edges, nlist, linear)
            )
        xp = array_api_compat.array_namespace(edges)
        if edge_index is None:
            centers = xp.broadcast_to(nodes[:, :, None, :], neighbors.shape)
        else:
            centers = gather(xp.reshape(nodes, (-1, self.n_dim)), edge_index[0])
        return self.act(linear(xp.concat([centers, neighbors, edges], axis=-1)))

    def _prepare_angle_embeddings(
        self,
        nodes: Array,
        edges: Array,
        slot_mask: Array | None,
    ) -> tuple[Array, Array]:
        """Compress angle channels and select the prefix for rectangular edges."""
        if self.a_compress_rate != 0:
            if self.a_compress_use_split:
                nodes = nodes[..., : self.n_a_compress_dim]
                edges = edges[..., : self.e_a_compress_dim]
            else:
                assert self.a_compress_n_linear is not None
                assert self.a_compress_e_linear is not None
                nodes = self.a_compress_n_linear(nodes)
                edges = self.a_compress_e_linear(edges)
        if slot_mask is not None:
            xp = array_api_compat.array_namespace(edges)
            edges = edges[..., : self.a_sel, :]
            edges = xp.where(slot_mask[..., None], edges, xp.zeros_like(edges))
        return nodes, edges

    def _update_angles(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        angle_index: tuple[Array, Array, Array] | None,
        gather: Callable = xp_take_rows,
    ) -> Array:
        assert self.angle_self_linear is not None
        message = self._angle_message(
            angles, nodes, edges, angle_index, self.angle_self_linear, gather=gather
        )
        return combine_updates([angles, message], self.update_style, self.a_residual)

    def _angle_message(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        angle_index: tuple[Array, Array, Array] | None,
        linear: NativeLayer,
        gather: Callable = xp_take_rows,
    ) -> Array:
        """Project (angle, center, ik, ij) for the message reduced onto ij."""
        if self.optim_update:
            if angle_index is not None:
                return self.act(
                    self.optim_angle_update_dynamic(
                        angles, nodes, edges, *angle_index, linear, gather=gather
                    )
                )
            return self.act(self.optim_angle_update(angles, nodes, edges, linear))

        xp = array_api_compat.array_namespace(angles)
        parts = [angles]
        if angle_index is None:
            shape = angles.shape[:-1]
            if self.n_a_compress_dim:
                parts.append(
                    xp.broadcast_to(
                        nodes[:, :, None, None, :], (*shape, nodes.shape[-1])
                    )
                )
            if self.e_a_compress_dim:
                parts.append(
                    xp.broadcast_to(edges[:, :, None, :, :], (*shape, edges.shape[-1]))
                )
                parts.append(
                    xp.broadcast_to(edges[:, :, :, None, :], (*shape, edges.shape[-1]))
                )
        else:
            owner, ij, ik = angle_index
            if self.n_a_compress_dim:
                flat_nodes = xp.reshape(
                    nodes, (nodes.shape[0] * nodes.shape[1], nodes.shape[-1])
                )
                parts.append(gather(flat_nodes, owner))
            if self.e_a_compress_dim:
                parts.append(gather(edges, ik))
                parts.append(gather(edges, ij))
        assert linear is not None
        features = parts[0] if len(parts) == 1 else xp.concat(parts, axis=-1)
        return self.act(linear(features))

    def _reduce_angles(
        self,
        message: Array,
        edges: Array,
        a_sw: Array,
        angular: Array,
        angle_index: tuple[Array, Array, Array] | None,
    ) -> Array:
        """Sum over k and restore the edge domain before the second projection."""
        xp = array_api_compat.array_namespace(edges)
        assert self.edge_angle_linear2 is not None
        if angle_index is None:
            weight = a_sw[:, :, :, None] * a_sw[:, :, None, :]
            reduced = xp.sum(weight[..., None] * message, axis=-2) / self.angle_norm
            suffix = edges[:, :, self.a_sel :, :]
            reduced = xp.concat([reduced, xp.zeros_like(suffix)], axis=2)
            if not self.smooth_edge_update:
                angular = xp.concat(
                    [angular, xp.zeros_like(suffix[..., 0], dtype=xp.bool)], axis=-1
                )
        else:
            reduced = (
                segment_sum(message * a_sw[:, None], angle_index[1], edges.shape[0])
                / self.angle_norm
            )

        # Edges outside the angular neighborhood receive the projected zero
        # row (including its bias) or the projected edge embedding.
        if not self.smooth_edge_update:
            reduced = xp.where(angular[..., None], reduced, edges)
        return self.act(self.edge_angle_linear2(reduced))


class DescrptBlockRepflows(DescriptorBlock):
    """Update node and edge features with optional angular messages.

    Each node update combines a self projection, rotational invariants and
    edge messages. Each angle couples two edges of the same center, including
    the diagonal. The edge and angular neighborhoods have separate cutoffs.
    See :class:`.dpa3.RepFlowArgs` for switching, normalization, residual
    weights and the order of the parallel and sequential updates.
    """

    def __init__(
        self,
        e_rcut: float,
        e_rcut_smth: float,
        e_sel: int,
        a_rcut: float,
        a_rcut_smth: float,
        a_sel: int,
        ntypes: int,
        nlayers: int = 6,
        n_dim: int = 128,
        e_dim: int = 64,
        a_dim: int = 64,
        a_compress_rate: int = 0,
        a_compress_e_rate: int = 1,
        a_compress_use_split: bool = False,
        n_multi_edge_message: int = 1,
        axis_neuron: int = 4,
        update_angle: bool = True,
        activation_function: str = "silu",
        update_style: str = "res_residual",
        update_residual: float = 0.1,
        update_residual_init: str = "const",
        set_davg_zero: bool = True,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        precision: str = "float64",
        fix_stat_std: float = 0.3,
        optim_update: bool = True,
        smooth_edge_update: bool = False,
        edge_init_use_dist: bool = False,
        use_exp_switch: bool = False,
        use_dynamic_sel: bool = False,
        sel_reduce_factor: float = 10.0,
        sequential_update: bool = False,
        use_loc_mapping: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.e_rcut = float(e_rcut)
        self.e_rcut_smth = float(e_rcut_smth)
        self.e_sel = e_sel
        self.a_rcut = float(a_rcut)
        self.a_rcut_smth = float(a_rcut_smth)
        self.a_sel = a_sel
        self.ntypes = ntypes
        if nlayers < 0:
            raise ValueError(f"Expected nlayers >= 0, got {nlayers}.")
        self.nlayers = nlayers
        sel = [e_sel] if isinstance(e_sel, int) else e_sel
        self.nnei = neighbor_capacity(sel, "e_sel")
        if len(sel) != 1:
            raise ValueError(f"RepFlow requires a single mixed e_sel, got {sel}.")
        self.sel = sel
        self.rcut = e_rcut
        self.rcut_smth = e_rcut_smth
        self.a_compress_rate = a_compress_rate
        self.a_compress_e_rate = a_compress_e_rate
        self.n_multi_edge_message = n_multi_edge_message
        self.axis_neuron = axis_neuron
        self.set_davg_zero = set_davg_zero
        self.fix_stat_std = fix_stat_std
        self.a_compress_use_split = a_compress_use_split
        self.optim_update = optim_update
        self.smooth_edge_update = smooth_edge_update
        self.edge_init_use_dist = edge_init_use_dist
        self.use_exp_switch = use_exp_switch
        self.use_dynamic_sel = use_dynamic_sel
        self.use_loc_mapping = use_loc_mapping
        self.sel_reduce_factor = sel_reduce_factor
        self.sequential_update = sequential_update
        self.n_dim = n_dim
        self.e_dim = e_dim
        self.a_dim = a_dim
        self.update_angle = update_angle

        self.activation_function = activation_function
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.act = get_activation_fn(self.activation_function)

        self.emask = PairExclusions(self.ntypes, exclude_types)
        self.env_protection = env_protection
        self.precision = precision

        self.n_a_compress_dim, self.e_a_compress_dim = validate_repflow(self)
        validate_switch(e_rcut_smth, e_rcut, exponential=use_exp_switch)
        if self.uses_angles:
            validate_switch(a_rcut_smth, a_rcut, exponential=use_exp_switch)
        dtype = PRECISION_DICT[self.precision]
        with np.errstate(over="ignore", under="ignore"):
            scale = np.asarray(self.initial_stddev, dtype=dtype)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"fix_stat_std={fix_stat_std} must remain finite and positive "
                f"in {self.precision}, or be zero to estimate the scale."
            )
        validate_axis_neuron(axis_neuron, n_dim, "n_dim")
        validate_axis_neuron(axis_neuron, e_dim, "e_dim")
        # An empty angular prefix contributes a biased projection of a zero sum.
        self.angle_norm = (
            _effective_capacity(a_sel, use_dynamic_sel, sel_reduce_factor) ** 0.5
            if a_sel
            else 1.0
        )
        self.edge_norm = _effective_capacity(
            self.nnei, use_dynamic_sel, sel_reduce_factor
        )
        self.edge_embd = NativeLayer(
            1,
            self.e_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.angle_embd = NativeLayer(
            1,
            self.a_dim,
            precision=precision,
            bias=False,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.layers = ModuleList(
            [
                RepFlowLayer(
                    self,
                    output_angles=ii + 1 < nlayers,
                    seed=child_seed(child_seed(seed, 1), ii),
                    trainable=trainable,
                )
                for ii in range(nlayers)
            ],
        )

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat_edge = EnvMat(
            self.e_rcut,
            self.e_rcut_smth,
            protection=self.env_protection,
            use_exp_switch=self.use_exp_switch,
        )
        self.env_mat_angle = EnvMat(
            self.a_rcut,
            self.a_rcut_smth,
            protection=self.env_protection,
            use_exp_switch=self.use_exp_switch,
        )
        self.set_stat_mean_and_stddev(
            np.zeros(wanted_shape, dtype=dtype),
            np.full(wanted_shape, scale, dtype=dtype),
        )

    def get_rcut(self) -> float:
        """Return the neighbor cutoff in Å."""
        return self.e_rcut

    def get_rcut_smth(self) -> float:
        """Return the smoothing radius in Å."""
        return self.e_rcut_smth

    def get_sel(self) -> list[int]:
        """Return the mixed-type neighbor capacity."""
        return self.sel

    def get_ntypes(self) -> int:
        """Return the number of element types."""
        return self.ntypes

    def get_dim_out(self) -> int:
        """Return the width of the node features."""
        return self.dim_out

    def get_dim_emb(self) -> int:
        """Return the number of rotation basis vectors."""
        return self.e_dim

    def mixed_types(self) -> bool:
        """Use a single neighbor list for all species."""
        return True

    def get_env_protection(self) -> float:
        """Return the distance offset in the environment matrix."""
        return self.env_protection

    @property
    def dim_out(self) -> int:
        """Return the width of the node features."""
        return self.n_dim

    @property
    def dim_in(self) -> int:
        """Return the width of the input node features."""
        return self.n_dim

    @property
    def dim_emb(self) -> int:
        """Return the number of rotation basis vectors."""
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Fit the variable normalization terms from cached or sampled moments."""
        compute_env_stats(self, merged, path)

    @property
    def uses_angles(self) -> bool:
        """Only layers with angle updates consume the angular prefix."""
        return self.update_angle and self.nlayers > 0

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        node_ebd: Array,
        comm_dict: RowExchange | None = None,
        gather: Callable = xp_take_rows,
    ) -> tuple[Array, Array]:
        """Update node embeddings using the bounded, distance-ordered graph.

        Parameters
        ----------
        graph
            Mixed neighborhood after the model selection and pair exclusions.
            Source indices address owner rows or explicit halo rows.
        atype
            Atom types with shape (N,).
        node_ebd
            Input embeddings, including any frame conditioning, with shape
            (N, n_dim).
        comm_dict
            Local owner indices for all frames or a single-frame inter-rank plan.
            Omit when edges address local owners directly.

        Returns
        -------
        Array
            Invariant node features with shape (N, n_dim).
        Array
            Rotation matrices with shape (N, e_dim, 3).
        """
        if (
            self.has_message_passing()
            and self.use_loc_mapping
            and comm_dict is not None
            and not has_local_mapping(comm_dict)
        ):
            raise RuntimeError(
                "RepFlow inter-rank exchange is incompatible with use_loc_mapping=True."
            )

        xp = array_api_compat.array_namespace(graph.edge_vec)
        n_nodes = atype.shape[0]
        # Descriptor exclusions leave holes in the angular prefix and in
        # slot-dependent statistics. Their switch vanishes in every reduction.
        keep = None
        if self.emask.excluded_pair_count:
            keep = self.emask.edge_keep_mask(graph.edge_index, atype) != 0
        group = mixed_slots(graph, n_nodes, keep=keep)
        rows = slot_env_mat(
            graph,
            atype,
            group.edges,
            group.slot,
            self.mean,
            self.stddev,
            self.e_rcut,
            self.e_rcut_smth,
            self.env_protection,
            precision=self.precision,
            use_exp_switch=self.use_exp_switch,
        )
        src = xp_take_rows(graph.edge_index[0, :], group.edges)
        edge_index = (rows.dst, src)
        sw, h2 = rows.sw[:, 0], rows.env[:, 1:]
        if self.edge_init_use_dist:
            edge_ebd = self.edge_embd(rows.length)
        else:
            edge_ebd = self.act(self.edge_embd(rows.env[:, :1]))

        angle_index = angle_ebd = a_sw = angular = None
        if self.uses_angles:
            distance = rows.length[:, 0]
            angular = (group.slot < self.a_sel) & (distance < self.a_rcut)
            ij, ik, _ = center_edge_pairs(rows.dst, angular, n_nodes, presorted=True)
            angle_index = (xp_take_rows(rows.dst, ij), ij, ik)
            weight = self._angle_switch(distance)
            a_sw = xp_take_rows(weight, ij) * xp_take_rows(weight, ik)

            cosine = graph_angle_cos((ij, ik), rows.vec, length=rows.length)
            angle_ebd = self.angle_embd(cosine[:, None] / (xp.pi**0.5))

        # Flat indices already include the frame offsets. The node axis is
        # shared by all frames, while each layer retains its batch axis.
        node_ebd = self.act(node_ebd)
        for layer in self.layers:
            if comm_dict is not None:
                node_ebd = comm_dict.exchange(node_ebd.contiguous())
            nodes = node_ebd[None, ...]
            updated, edge_ebd, angle_ebd = layer._update(
                nodes,
                nodes,
                edge_ebd,
                h2,
                angle_ebd,
                sw,
                a_sw,
                angular,
                edge_index=edge_index,
                angle_index=angle_index,
                gather=gather,
            )
            node_ebd = updated[0, ...]

        if not self.layers:
            # Only the rotation basis depends on geometry without node updates.
            node_ebd = node_ebd + xp.astype(graph.zero_edge_response(), node_ebd.dtype)
        hg = _cal_hg_dynamic(
            edge_ebd,
            h2,
            sw,
            rows.dst,
            nb=1,
            nloc=n_nodes,
            scale_factor=self.edge_norm ** (-0.5),
        )
        return node_ebd, xp.matrix_transpose(hg[0, ...])

    def _angle_switch(self, distance: Array) -> Array:
        angular = self.env_mat_angle
        switch = compute_exp_sw if angular.use_exp_switch else compute_smooth_weight
        return switch(distance, angular.rcut_smth, angular.rcut)

    def _angle_inputs(
        self, occupied: Array, diff: Array, distance: Array
    ) -> tuple[Array, Array, Array]:
        """Use the edge displacements and lengths for the angular prefix."""
        xp = array_api_compat.array_namespace(diff)
        valid = occupied[:, :, : self.a_sel] & (distance < self.a_rcut)
        sw = xp.where(valid, self._angle_switch(distance), xp.zeros_like(distance))
        # Match graph_angle_cos before scaling the angular input by 1 / sqrt(pi).
        vectors = xp.where(valid[..., None], diff[:, :, : self.a_sel, :], 0.0)
        vectors = vectors / (distance[..., None] + ANGLE_EPS)
        cosine = xp.matmul(vectors, xp.matrix_transpose(vectors)) * (1 - ANGLE_EPS)
        return cosine[..., None] / (xp.pi**0.5), sw, valid

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        del comm_dict, type_embedding
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        nframes, nloc, nnei = nlist.shape
        nall = atype_ext.shape[1]
        mapping = local_feature_mapping(mapping, nloc, nall, self.has_message_passing())
        nlist_mask = (nlist >= 0) & xp.astype(self.emask(nlist, atype_ext), xp.bool)
        feature_mapping = None
        neighbors = nlist
        if mapping is not None:
            # Keep image indices for geometry. Filter invalid owners before
            # adding a frame offset or forming any edge and angle messages.
            mapping = xp.reshape(mapping, (nframes, nall))
            images = xp.where(nlist_mask, nlist, xp.zeros_like(nlist))
            owners = xp_take_along_axis(
                mapping, xp.reshape(images, (nframes, nloc * nnei)), axis=1
            )
            owners = xp.reshape(owners, nlist.shape)
            nlist_mask = nlist_mask & (owners >= 0) & (owners < nloc)
            if self.use_loc_mapping:
                neighbors = owners
            else:
                mapping = xp.where(mapping < nloc, mapping, xp.full_like(mapping, -1))
                feature_mapping = FeatureMapping.from_mapping(mapping, self.n_dim)
        nlist = xp.where(nlist_mask, nlist, xp.full_like(nlist, -1))
        # nb x nloc x nnei x 4, nb x nloc x nnei x 3, nb x nloc x nnei x 1
        dmatrix, diff, sw = self.env_mat_edge.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean,
            self.stddev,
        )
        sw = xp.reshape(sw, (nframes, nloc, nnei))

        assert atype_embd_ext is not None
        atype_embd = xp_take_first_n(atype_embd_ext, 1, nloc)
        assert statically_compatible_shape(
            atype_embd.shape, (nframes, nloc, self.n_dim)
        )
        node_ebd = self.act(atype_embd)
        h2 = dmatrix[..., 1:]
        angle_input = a_sw = a_nlist_mask = None
        if self.edge_init_use_dist:
            edge_input = safe_for_vector_norm(diff, axis=-1, keepdims=True)
        else:
            edge_input = dmatrix[..., :1]
        if self.uses_angles:
            distance = (
                edge_input[:, :, : self.a_sel, 0]
                if self.edge_init_use_dist
                else safe_for_vector_norm(diff[:, :, : self.a_sel, :], axis=-1)
            )
            angle_input, a_sw, a_nlist_mask = self._angle_inputs(
                nlist_mask, diff, distance
            )

        nlist = xp.where(nlist_mask, neighbors, xp.zeros_like(neighbors))
        edge_index = angle_index = None
        if self.use_dynamic_sel:
            pairs = None
            if angle_input is not None:
                assert a_nlist_mask is not None and a_sw is not None
                pairs = a_nlist_mask[..., :, None] & a_nlist_mask[..., None, :]
                angle_input = angle_input[pairs]
                a_sw = (a_sw[..., :, None] * a_sw[..., None, :])[pairs]
            edge_index, angle_index = _graph_index(
                nlist, nlist_mask, pairs, nall, self.use_loc_mapping
            )
            edge_input = edge_input[nlist_mask]
            h2 = h2[nlist_mask]
            sw = sw[nlist_mask]

        edge_ebd = self.edge_embd(edge_input)
        if not self.edge_init_use_dist:
            edge_ebd = self.act(edge_ebd)
        angle_ebd = self.angle_embd(angle_input) if angle_input is not None else None

        for layer in self.layers:
            centers = node_ebd_ext = node_ebd
            if feature_mapping is not None:
                node_ebd_ext = feature_mapping.gather(node_ebd)
                centers = xp_take_first_n(node_ebd_ext, 1, nloc)
            node_ebd, edge_ebd, angle_ebd = layer(
                centers,
                node_ebd_ext,
                edge_ebd,
                h2,
                angle_ebd,
                nlist,
                nlist_mask,
                sw,
                a_nlist_mask,
                a_sw,
                edge_index=edge_index,
                angle_index=angle_index,
            )

        # nb x nloc x 3 x e_dim
        h2g2 = (
            _cal_hg(edge_ebd, h2, nlist_mask, sw)
            if edge_index is None
            else _cal_hg_dynamic(
                edge_ebd,
                h2,
                sw,
                owner=edge_index[0, :],
                nb=nframes,
                nloc=nloc,
                scale_factor=self.edge_norm ** (-0.5),
            )
        )
        # nb x nloc x e_dim x 3
        rot_mat = xp.matrix_transpose(h2g2)

        return node_ebd, edge_ebd, h2, rot_mat, sw

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return bool(self.layers)

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer node embeddings need MPI ghost exchange.

        Repflows passes ``node_ebd`` either in ``[nb, nloc, n_dim]`` layout
        (``use_loc_mapping=True``: messages stay within the rank's local atoms)
        or ``[nb, nall, n_dim]`` layout (``use_loc_mapping=False``: ghost slots
        must be filled by cross-rank exchange before each layer).
        """
        return self.has_message_passing() and not self.use_loc_mapping

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return True

    def _serialize_variables(self) -> dict:
        """Record the embeddings, message layers and normalization arrays."""
        return {
            "edge_embd": self.edge_embd.serialize(),
            "angle_embd": self.angle_embd.serialize(),
            "repflow_layers": [
                {
                    "@class": "RepFlowLayer",
                    "@version": 2,
                    **_layer_options(self),
                    **layer._serialize_variables(),
                }
                for layer in self.layers
            ],
            "@variables": {
                "davg": to_numpy_array(self.mean),
                "dstd": to_numpy_array(self.stddev),
            },
        }

    def _restore_variables(self, data: dict) -> None:
        """Restore the descriptor weights and normalization arrays."""
        restore_block(self, data, "repflow_layers", ("edge_embd", "angle_embd"))
