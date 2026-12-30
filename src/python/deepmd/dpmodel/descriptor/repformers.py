# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
    NamedTuple,
    Self,
)

import array_api_compat
import numpy as np

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    statically_compatible_shape,
    to_numpy_array,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    layers,
    module_list,
    parameter_list,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    center_edge_pairs,
    edge_env_mat,
    segment_softmax,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.pairs import (
    grouped_edge_pairs,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    slot_occupancy,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    TypeSlots,
    subslots,
)
from deepmd.dpmodel.nn.network import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)
from deepmd.dpmodel.stats.env_mat import (
    compute_env_stats,
)

from .attention import (
    masked_softmax,
)
from .descriptor import (
    DescriptorBlock,
    FeatureMapping,
    neighbor_capacity,
    validate_axis_neuron,
)
from .message_passing import (
    _DEGREE_EPS,
    MessagePassingLayer,
    _apply_nlist_mask,
    _cal_grrg,
    _cal_hg,
    _make_nei_g1,
    _neighbor_scale,
    combine_updates,
    get_residual,
    local_feature_mapping,
    restore_layers,
    symmetrization_op,
    validate_update,
)


def _cal_hg_graph(
    g: Array,
    h: Array,
    edge_mask: Array,
    sw: Array,
    dst: Array,
    n_total: int,
    nnei: int,
    smooth: bool = True,
    epsilon: float = _DEGREE_EPS,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Graph twin of :func:`_cal_hg`: hg[n, a, b] = sum_{e: dst(e)=n} h_e[a] g_e[b].

    Parameters
    ----------
    g
        Flat edge-wise invariant rep, with shape [n_edge, ng].
    h
        Flat edge-wise equivariant rep, with shape [n_edge, 3].
    edge_mask
        Edge mask, where zero means no edge, with shape [n_edge].
    sw
        The switch function per edge, with shape [n_edge].
    dst
        Destination (center) node index of each edge, with shape [n_edge].
    n_total
        Total number of nodes.
    nnei
        The block width used for smooth normalization.
    smooth
        Whether to use the smooth (sw-weighted, sel-normalized) branch.
    epsilon
        Degree-normalization protection for the non-smooth branch.
    use_sqrt_nnei
        Whether to normalize by sqrt(nnei) instead of nnei.

    Returns
    -------
    hg : Array
        Transposed rotation matrix per node, with shape [n_total, 3, ng].
    """
    xp = array_api_compat.array_namespace(g, h)
    g = g * xp.astype(edge_mask[:, None], g.dtype)
    degree = None
    if smooth:
        g = g * sw[:, None]
    else:
        degree = segment_sum(xp.astype(edge_mask, g.dtype), dst, n_total)[:, None, None]
    scale = _neighbor_scale(nnei, degree, use_sqrt_nnei, epsilon)
    hg = segment_sum(h[:, :, None] * g[:, None, :], dst, n_total)
    return hg * scale


def symmetrization_op_graph(
    g: Array,
    h: Array,
    edge_mask: Array,
    sw: Array,
    dst: Array,
    n_total: int,
    nnei: int,
    axis_neuron: int,
    smooth: bool = True,
    epsilon: float = _DEGREE_EPS,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Compute rotational invariants by reducing edges onto their centers."""
    hg = _cal_hg_graph(
        g,
        h,
        edge_mask,
        sw,
        dst,
        n_total,
        nnei,
        smooth=smooth,
        epsilon=epsilon,
        use_sqrt_nnei=use_sqrt_nnei,
    )
    return _cal_grrg(hg, axis_neuron)


class _SmoothAttention(NamedTuple):
    """Cutoff envelopes and slot occupancy shared by all layers of a block."""

    key_switch: Array
    vacant_count: Array
    occupancy: Array | None = None
    query_switch: Array | None = None

    @classmethod
    def full(cls, sw: Array, dst: Array, n_total: int, capacity: int) -> Self:
        """Assign slots once per center, with zero switch on masked edges."""
        occupancy, vacant = slot_occupancy(sw, dst, n_total, capacity)
        return cls(sw, vacant, occupancy)

    def for_pairs(self, dst: Array, query: Array, key: Array) -> Self:
        """Each edge query sees all keys of its center, including itself."""
        return type(self)(
            xp_take_rows(self.key_switch, key),
            xp_take_rows(self.vacant_count, dst),
            None if self.occupancy is None else xp_take_rows(self.occupancy, key),
            xp_take_rows(self.key_switch, query),
        )

    def normalize(
        self, logits: Array, query: Array, mask: Array, n_queries: int, shift: float
    ) -> Array:
        """Apply the envelopes before and after the segmented softmax.

        An edge query carries an envelope constant across its row. At a
        vanishing key envelope the logit reaches the vacant logit -shift.
        """
        logits = logits + shift
        if self.query_switch is not None:
            logits = logits * self.query_switch[:, None]
        logits = logits * self.key_switch[:, None] - shift
        weights = segment_softmax(
            logits,
            query,
            n_queries,
            mask=mask,
            phantom_logit=-shift,
            vacant_count=self.vacant_count,
            occupancy=self.occupancy,
        )
        if self.query_switch is not None:
            weights = weights * self.query_switch[:, None]
        return weights * self.key_switch[:, None]


class Atten2Map(NativeOP):
    r"""Masked and smoothed angular attention map.

    Define the raw logits and the (not necessarily unit-vector) angular factor
    by

    .. math::

        L_{ijk}^{(h)}=\frac{q_{ij}^{(h)}\cdot k_{ik}^{(h)}}{\sqrt d},
        \qquad
        G_{ijk}=\mathbf h_{ij}\cdot\mathbf h_{ik}.

    When ``has_gate=True``, :math:`G_{ijk}` also gates the logits, so let
    :math:`\widetilde L=L G`; otherwise let :math:`\widetilde L=L`.  In the
    smooth path the normalized attention and returned map are

    .. math::

        \overline A_{ijk}^{(h)}=\operatorname{softmax}_k\!\left(
        (\widetilde L_{ijk}^{(h)}+c)s_{ij}s_{ik}-c\right),\qquad
        M_{ijk}^{(h)}=s_{ij}s_{ik}\overline A_{ijk}^{(h)}
        \frac{G_{ijk}}{\sqrt 3}.

    Without smoothing, masked softmax replaces the first expression and the
    cutoff factors are omitted.  Invalid query and key entries are zeroed.  The
    factor :math:`G_{ijk}/\sqrt 3` multiplies the returned map unconditionally,
    including when ``has_gate=False``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        head_num: int,
        has_gate: bool = False,  # apply gate to attn map
        smooth: bool = True,
        attnw_shift: float = 20.0,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Return neighbor-wise multi-head self-attention maps, with gate mechanism."""
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_num = head_num
        self.mapqk = layers(self).NativeLayer(
            input_dim,
            hidden_dim * 2 * head_num,
            bias=False,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.has_gate = has_gate
        self.smooth = smooth
        self.attnw_shift = attnw_shift
        self.precision = precision

    def call(
        self,
        g2: Array,  # nf x nloc x nnei x ng2
        h2: Array,  # nf x nloc x nnei x 3
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        xp = array_api_compat.array_namespace(g2, h2, nlist_mask, sw)
        (
            nf,
            nloc,
            nnei,
            _,
        ) = g2.shape
        nd, nh = self.hidden_dim, self.head_num
        # nf x nloc x nnei x nd x (nh x 2)
        g2qk = self.mapqk(g2)
        g2qk = xp.reshape(g2qk, (nf, nloc, nnei, nd, nh * 2))
        # nf x nloc x (nh x 2) x nnei x nd
        g2qk = xp.permute_dims(g2qk, (0, 1, 4, 2, 3))
        # nf x nloc x nh x nnei x nd
        g2q = g2qk[:, :, :nh, :, :]
        g2k = g2qk[:, :, nh:, :, :]
        # nf x nloc x nh x nnei x nnei
        attnw = xp.matmul(g2q, xp.matrix_transpose(g2k)) / nd**0.5
        h2h2t = xp.matmul(h2, xp.matrix_transpose(h2))
        if self.has_gate:
            attnw = attnw * h2h2t[:, :, None, :, :]
        # mask the attenmap, nf x nloc x 1 x 1 x nnei
        attnw_mask = ~xp.expand_dims(xp.expand_dims(nlist_mask, axis=2), axis=2)
        # mask the attenmap, nf x nloc x 1 x nnei x 1
        attnw_mask_c = ~xp.expand_dims(xp.expand_dims(nlist_mask, axis=2), axis=-1)
        if self.smooth:
            attnw = (attnw + self.attnw_shift) * sw[:, :, None, :, None] * sw[
                :, :, None, None, :
            ] - self.attnw_shift
        else:
            attnw = xp.where(attnw_mask, xp.full_like(attnw, -xp.inf), attnw)
        attnw = masked_softmax(attnw, axis=-1)
        attnw = xp.where(attnw_mask, xp.zeros_like(attnw), attnw)
        # nf x nloc x nh x nnei x nnei
        attnw = xp.where(attnw_mask_c, xp.zeros_like(attnw), attnw)
        if self.smooth:
            attnw = attnw * sw[:, :, None, :, None] * sw[:, :, None, None, :]
        # The same angular product gates logits and weights the output.
        weights = attnw * (h2h2t[:, :, None, :, :] / 3.0**0.5)
        return xp.permute_dims(weights, (0, 1, 3, 4, 2))

    def call_graph(
        self,
        g2: Array,
        h2: Array,
        q_e: Array,
        k_e: Array,
        pair_mask: Array,
        e_tot: int,
        attention: _SmoothAttention | None,
    ) -> Array:
        """Compute attention between pairs of edges that share a center.

        Each query edge attends to all edges of its center, including
        itself. The pair mask selects entries for which both query and
        key edges are active.

        Parameters
        ----------
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        pair_mask
            Pair validity (both edges real), with shape [n_pair].
        e_tot
            Total number of edges (the number of softmax segments).
        attention
            Smooth attention inputs per query edge, or None for ordinary softmax.

        Returns
        -------
        attn : Array
            Attention map on the flat pair axis, with shape [n_pair, nh].

        Notes
        -----
        Smooth attention includes every vacant key in the denominator at
        ``exp(-attnw_shift)``. Full neighborhoods share fractional slot
        occupancy as edges cross the cutoff beyond ``sel``.
        """
        xp = array_api_compat.array_namespace(g2, h2)
        e_ax = g2.shape[0]
        nd, nh = self.hidden_dim, self.head_num
        g2qk = self.mapqk(g2)  # (E, nd * nh * 2)
        g2qk = xp.reshape(g2qk, (e_ax, nd, nh * 2))  # heads LAST, dense order
        g2q = g2qk[:, :, :nh]  # (E, nd, nh)
        g2k = g2qk[:, :, nh:]  # (E, nd, nh)
        # per-pair, per-head logits
        attnw = (
            xp.sum(xp.take(g2q, q_e, axis=0) * xp.take(g2k, k_e, axis=0), axis=1)
            / nd**0.5
        )  # (P, nh)
        h2h2t = xp.sum(xp.take(h2, q_e, axis=0) * xp.take(h2, k_e, axis=0), axis=-1)
        if self.has_gate:
            attnw = attnw * h2h2t[:, None]
        if attention is not None:
            attnw = attention.normalize(attnw, q_e, pair_mask, e_tot, self.attnw_shift)
        else:
            attnw = segment_softmax(attnw, q_e, e_tot, mask=pair_mask)
        return attnw * (h2h2t[:, None] / 3.0**0.5)

    def serialize(self) -> dict:
        return {
            "@class": "Atten2Map",
            "@version": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "head_num": self.head_num,
            "has_gate": self.has_gate,
            "smooth": self.smooth,
            "attnw_shift": self.attnw_shift,
            "precision": self.precision,
            "mapqk": self.mapqk.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2Map":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapqk = data.pop("mapqk")
        obj = cls(**data)
        obj.mapqk = layers(cls).NativeLayer.deserialize(mapqk)
        return obj


class Atten2MultiHeadApply(NativeOP):
    r"""Multi-head attention application.

    ``Atten2Map`` has already applied masking, smoothing, and softmax.  This
    stage therefore computes the value aggregation and head projection only:

    .. math::
        O_{ij}^{(h)}=\sum_k A_{ijk}^{(h)}V_{ik}^{(h)},\qquad
        O_{ij}=\operatorname{HeadMap}\!\left(\operatorname{concat}_h
        O_{ij}^{(h)}\right).
    """

    def __init__(
        self,
        input_dim: int,
        head_num: int,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.head_num = head_num
        self.mapv = layers(self).NativeLayer(
            input_dim,
            input_dim * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.head_map = layers(self).NativeLayer(
            input_dim * head_num,
            input_dim,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.precision = precision

    def call(
        self,
        AA: Array,  # nf x nloc x nnei x nnei x nh
        g2: Array,  # nf x nloc x nnei x ng2
    ) -> Array:
        xp = array_api_compat.array_namespace(AA, g2)
        nf, nloc, nnei, ng2 = g2.shape
        nh = self.head_num
        # nf x nloc x nnei x ng2 x nh
        g2v = self.mapv(g2)
        g2v = xp.reshape(g2v, (nf, nloc, nnei, ng2, nh))
        # nf x nloc x nh x nnei x ng2
        g2v = xp.permute_dims(g2v, (0, 1, 4, 2, 3))
        # nf x nloc x nh x nnei x nnei
        AA = xp.permute_dims(AA, (0, 1, 4, 2, 3))
        # nf x nloc x nh x nnei x ng2
        ret = xp.matmul(AA, g2v)
        # nf x nloc x nnei x ng2 x nh
        ret = xp.permute_dims(ret, (0, 1, 3, 4, 2))
        ret = xp.reshape(ret, (nf, nloc, nnei, (ng2 * nh)))
        # nf x nloc x nnei x ng2
        return self.head_map(ret)

    def call_graph(
        self, AA: Array, g2: Array, q_e: Array, k_e: Array, e_tot: int
    ) -> Array:
        """Graph twin of :meth:`call`: out[q] = sum_k AA[q,k] g2v[k] per head.

        Parameters
        ----------
        AA
            Attention map on the flat pair axis, with shape [n_pair, nh].
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        e_tot
            Total number of edges.

        Returns
        -------
        g2_new : Array
            Attention-updated edge channel, with shape [n_edge, ng2].
        """
        xp = array_api_compat.array_namespace(AA, g2)
        e_ax, ng2 = g2.shape
        nh = self.head_num
        g2v = xp.reshape(self.mapv(g2), (e_ax, ng2, nh))
        contrib = AA[:, None, :] * xp.take(g2v, k_e, axis=0)  # (P, ng2, nh)
        ret = segment_sum(contrib, q_e, e_tot)  # (E, ng2, nh)
        ret = xp.reshape(ret, (e_ax, ng2 * nh))  # nh-fastest == dense reshape
        return self.head_map(ret)  # (E, ng2)

    def serialize(self) -> dict:
        return {
            "@class": "Atten2MultiHeadApply",
            "@version": 1,
            "input_dim": self.input_dim,
            "head_num": self.head_num,
            "precision": self.precision,
            "mapv": self.mapv.serialize(),
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2MultiHeadApply":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapv = data.pop("mapv")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.mapv = layers(cls).NativeLayer.deserialize(mapv)
        obj.head_map = layers(cls).NativeLayer.deserialize(head_map)
        return obj


class Atten2EquiVarApply(NativeOP):
    r"""Equivariant attention application preserving rotation laws.

    ``input_dim`` records the invariant pair width. The head map combines
    attention heads independently for each Cartesian component.

    For attention matrix :math:`A_{ijk}^{(h)}` and equivariant neighbor vectors
    :math:`\mathbf h_{ik}`, each head produces

    .. math::
        \mathbf u_{ij}^{(h)} = \sum_k A_{ijk}^{(h)}\mathbf h_{ik},
        \qquad
        \mathbf u_{ij} = \sum_h w_h\mathbf u_{ij}^{(h)}.

    The attention weights and head mixing coefficients are scalars, so the
    output follows the same rotation law as :math:`\mathbf h`.
    """

    def __init__(
        self,
        input_dim: int,
        head_num: int,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.head_num = head_num
        self.head_map = layers(self).NativeLayer(
            head_num,
            1,
            bias=False,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.precision = precision

    def call(
        self,
        AA: Array,  # nf x nloc x nnei x nnei x nh
        h2: Array,  # nf x nloc x nnei x 3
    ) -> Array:
        xp = array_api_compat.array_namespace(AA, h2)
        # Broadcast each Cartesian vector over the attention heads.
        AA = xp.permute_dims(AA, (0, 1, 4, 2, 3))
        ret = xp.matmul(AA, h2[:, :, None, :, :])
        # nf x nloc x nnei x 3 x nh
        ret = xp.permute_dims(ret, (0, 1, 3, 4, 2))
        # nf x nloc x nnei x 3
        return xp.squeeze(self.head_map(ret), axis=-1)

    def call_graph(
        self, AA: Array, h2: Array, q_e: Array, k_e: Array, e_tot: int
    ) -> Array:
        """Graph twin of :meth:`call` (heads applied to the equivariant channel).

        Parameters
        ----------
        AA
            Attention map on the flat pair axis, with shape [n_pair, nh].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        e_tot
            Total number of edges.

        Returns
        -------
        h2_new : Array
            Attention-updated equivariant edge channel, with shape
            [n_edge, 3].
        """
        xp = array_api_compat.array_namespace(AA, h2)
        contrib = AA[:, None, :] * xp.take(h2, k_e, axis=0)[:, :, None]  # (P, 3, nh)
        ret = segment_sum(contrib, q_e, e_tot)  # (E, 3, nh)
        return xp.squeeze(self.head_map(ret), axis=-1)  # (E, 3)

    def serialize(self) -> dict:
        return {
            "@class": "Atten2EquiVarApply",
            "@version": 1,
            "input_dim": self.input_dim,
            "head_num": self.head_num,
            "precision": self.precision,
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2EquiVarApply":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.head_map = layers(cls).NativeLayer.deserialize(head_map)
        return obj


class LocalAtten(NativeOP):
    r"""Local attention with masked, smoothed softmax weights.

    For each head, the query is formed from the destination feature and keys
    and values from its neighbors.  The logits use the standard scaling and
    the cutoff-smoothed softmax when enabled:

    .. math::
        L_{ij}^{(h)}=q_i^{(h)}\cdot k_{ij}^{(h)}/\sqrt{d},\qquad
        A_{ij}^{(h)}=s_{ij}\operatorname{softmax}_j\!\left(
        (L_{ij}^{(h)}+c)s_{ij}-c\right),\qquad
        O_i=\operatorname{HeadMap}\!\left(\operatorname{concat}_h
        \sum_j A_{ij}^{(h)}v_{ij}^{(h)}\right).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        head_num: int,
        smooth: bool = True,
        attnw_shift: float = 20.0,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_num = head_num
        self.mapq = layers(self).NativeLayer(
            input_dim,
            hidden_dim * 1 * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.mapkv = layers(self).NativeLayer(
            input_dim,
            (hidden_dim + input_dim) * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.head_map = layers(self).NativeLayer(
            input_dim * head_num,
            input_dim,
            precision=precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        self.smooth = smooth
        self.attnw_shift = attnw_shift
        self.precision = precision

    def call(
        self,
        g1: Array,  # nf x nloc x ng1
        gg1: Array,  # nf x nloc x nnei x ng1
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        xp = array_api_compat.array_namespace(g1, gg1, nlist_mask, sw)
        nf, nloc, nnei = nlist_mask.shape
        ni, nd, nh = self.input_dim, self.hidden_dim, self.head_num
        assert ni == g1.shape[-1]
        assert ni == gg1.shape[-1]
        # nf x nloc x nd x nh
        g1q = self.mapq(g1)
        g1q = xp.reshape(g1q, (nf, nloc, nd, nh))
        # nf x nloc x nh x nd
        g1q = xp.matrix_transpose(g1q)
        # nf x nloc x nnei x (nd+ni) x nh
        gg1kv = self.mapkv(gg1)
        gg1kv = xp.reshape(gg1kv, (nf, nloc, nnei, nd + ni, nh))
        gg1kv = xp.permute_dims(gg1kv, (0, 1, 4, 2, 3))
        # nf x nloc x nh x nnei x nd, nf x nloc x nh x nnei x ng1
        gg1k = gg1kv[:, :, :, :, :nd]
        gg1v = gg1kv[:, :, :, :, nd:]

        # nf x nloc x nh x 1 x nnei
        attnw = (
            xp.matmul(xp.expand_dims(g1q, axis=-2), xp.matrix_transpose(gg1k)) / nd**0.5
        )
        # nf x nloc x nh x nnei
        attnw = xp.squeeze(attnw, axis=-2)
        # mask the attenmap, nf x nloc x 1 x nnei
        attnw_mask = ~xp.expand_dims(nlist_mask, axis=-2)
        # nf x nloc x nh x nnei
        if self.smooth:
            attnw = (attnw + self.attnw_shift) * xp.expand_dims(
                sw, axis=-2
            ) - self.attnw_shift
        else:
            attnw = xp.where(attnw_mask, xp.full_like(attnw, -xp.inf), attnw)
        attnw = masked_softmax(attnw, axis=-1)
        attnw = xp.where(attnw_mask, xp.zeros_like(attnw), attnw)
        if self.smooth:
            attnw = attnw * xp.expand_dims(sw, axis=-2)

        # nf x nloc x nh x ng1
        ret = xp.matmul(xp.expand_dims(attnw, axis=-2), gg1v)
        ret = xp.squeeze(ret, axis=-2)
        ret = xp.reshape(ret, (nf, nloc, nh * ni))
        # nf x nloc x ng1
        ret = self.head_map(ret)
        return ret

    def call_graph(
        self,
        g1: Array,
        gg1: Array,
        edge_mask: Array,
        dst: Array,
        n_total: int,
        attention: _SmoothAttention | None,
    ) -> Array:
        """Compute attention over the incoming edges of each center.

        Parameters
        ----------
        g1
            Flat node-wise atomic invariant rep, with shape [n_total, ng1].
        gg1
            Neighbor (source-node) g1 gathered per edge, with shape
            [n_edge, ng1].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape
            [n_edge].
        n_total
            Total number of nodes (the number of softmax segments).
        attention
            Smooth attention inputs per center, or None for ordinary softmax.

        Returns
        -------
        g1_attn : Array
            Attention-updated node channel, with shape [n_total, ng1].

        Notes
        -----
        The denominator follows :meth:`Atten2Map.call_graph`, with one
        query per center.
        """
        xp = array_api_compat.array_namespace(g1, gg1)
        ni, nd, nh = self.input_dim, self.hidden_dim, self.head_num
        g1q = xp.reshape(self.mapq(g1), (n_total, nd, nh))
        gg1kv = xp.reshape(self.mapkv(gg1), (gg1.shape[0], nd + ni, nh))
        gg1k = gg1kv[:, :nd, :]  # (E, nd, nh)
        gg1v = gg1kv[:, nd:, :]  # (E, ni, nh)
        attnw = xp.sum(xp.take(g1q, dst, axis=0) * gg1k, axis=1) / nd**0.5  # (E, nh)
        if attention is not None:
            attnw = attention.normalize(
                attnw, dst, edge_mask, n_total, self.attnw_shift
            )
        else:
            attnw = segment_softmax(attnw, dst, n_total, mask=edge_mask)
        # out[n, h, :] = sum_{e in n} w[e, h] v[e, :, h]  (head-major, dense order)
        contrib = attnw[:, :, None] * xp.matrix_transpose(gg1v)  # (E, nh, ni)
        ret = segment_sum(contrib, dst, n_total)  # (N, nh, ni)
        ret = xp.reshape(ret, (n_total, nh * ni))
        return self.head_map(ret)  # (N, ng1)

    def serialize(self) -> dict:
        return {
            "@class": "LocalAtten",
            "@version": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "head_num": self.head_num,
            "smooth": self.smooth,
            "attnw_shift": self.attnw_shift,
            "precision": self.precision,
            "mapq": self.mapq.serialize(),
            "mapkv": self.mapkv.serialize(),
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "LocalAtten":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapq = data.pop("mapq")
        mapkv = data.pop("mapkv")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.mapq = layers(cls).NativeLayer.deserialize(mapq)
        obj.mapkv = layers(cls).NativeLayer.deserialize(mapkv)
        obj.head_map = layers(cls).NativeLayer.deserialize(head_map)
        return obj


def _layer_options(owner: "RepformerLayer | DescrptBlockRepformers") -> dict:
    """Use the same settings for layer construction and standalone records."""
    return {
        "rcut": owner.rcut,
        "rcut_smth": owner.rcut_smth,
        "sel": owner.sel,
        "ntypes": owner.ntypes,
        "g1_dim": owner.g1_dim,
        "g2_dim": owner.g2_dim,
        "axis_neuron": owner.axis_neuron,
        "update_g1_has_conv": owner.update_g1_has_conv,
        "update_g1_has_drrd": owner.update_g1_has_drrd,
        "update_g1_has_grrg": owner.update_g1_has_grrg,
        "update_g1_has_attn": owner.update_g1_has_attn,
        "update_g2_has_g1g1": owner.update_g2_has_g1g1,
        "update_g2_has_attn": owner.update_g2_has_attn,
        "update_h2": owner.update_h2,
        "attn1_hidden": owner.attn1_hidden,
        "attn1_nhead": owner.attn1_nhead,
        "attn2_hidden": owner.attn2_hidden,
        "attn2_nhead": owner.attn2_nhead,
        "attn2_has_gate": owner.attn2_has_gate,
        "activation_function": owner.activation_function,
        "update_style": owner.update_style,
        "smooth": owner.smooth,
        "precision": owner.precision,
        "trainable_ln": owner.trainable_ln,
        "use_sqrt_nnei": owner.use_sqrt_nnei,
        "g1_out_conv": owner.g1_out_conv,
        "g1_out_mlp": owner.g1_out_mlp,
        "ln_eps": owner.ln_eps,
    }


class RepformerLayer(MessagePassingLayer):
    r"""Residual representation update :math:`(G_1,G_2,H_2)^{l+1}=\Phi_l(...)`."""

    _projections = (
        "linear1",
        "linear2",
        "g1_self_mlp",
        "proj_g1g2",
        "proj_g1g1g2",
        "attn2g_map",
        "attn2_mh_apply",
        "attn2_lm",
        "attn2_ev_apply",
        "loc_attn",
    )
    _residuals = ("g1_residual", "g2_residual", "h2_residual")
    _attn2g_map_cls = Atten2Map
    _attn2_mh_apply_cls = Atten2MultiHeadApply
    _attn2_ev_apply_cls = Atten2EquiVarApply
    _loc_attn_cls = LocalAtten

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: int,
        ntypes: int,
        g1_dim: int = 128,
        g2_dim: int = 16,
        axis_neuron: int = 4,
        update_chnnl_2: bool = True,
        update_g1_has_conv: bool = True,
        update_g1_has_drrd: bool = True,
        update_g1_has_grrg: bool = True,
        update_g1_has_attn: bool = True,
        update_g2_has_g1g1: bool = True,
        update_g2_has_attn: bool = True,
        update_h2: bool = False,
        attn1_hidden: int = 64,
        attn1_nhead: int = 4,
        attn2_hidden: int = 16,
        attn2_nhead: int = 4,
        attn2_has_gate: bool = False,
        activation_function: str = "tanh",
        update_style: str = "res_avg",
        update_residual: float = 0.001,
        update_residual_init: str = "norm",
        smooth: bool = True,
        precision: str = "float64",
        trainable_ln: bool = True,
        use_sqrt_nnei: bool = True,
        g1_out_conv: bool = True,
        g1_out_mlp: bool = True,
        ln_eps: float | None = 1e-5,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.ntypes = ntypes
        sel = [sel] if isinstance(sel, int) else sel
        assert len(sel) == 1
        self.sel = sel
        self.axis_neuron = axis_neuron
        self.activation_function = activation_function
        self.act = get_activation_fn(self.activation_function)
        self.update_g1_has_grrg = update_g1_has_grrg
        self.update_g1_has_drrd = update_g1_has_drrd
        self.update_g1_has_conv = update_g1_has_conv
        self.update_g1_has_attn = update_g1_has_attn
        self.update_chnnl_2 = update_chnnl_2
        self.update_g2_has_g1g1 = update_g2_has_g1g1 if self.update_chnnl_2 else False
        self.update_g2_has_attn = update_g2_has_attn if self.update_chnnl_2 else False
        self.update_h2 = update_h2 if self.update_chnnl_2 else False
        del update_g2_has_g1g1, update_g2_has_attn, update_h2
        self.attn1_hidden = attn1_hidden
        self.attn1_nhead = attn1_nhead
        self.attn2_hidden = attn2_hidden
        self.attn2_nhead = attn2_nhead
        self.attn2_has_gate = attn2_has_gate
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.smooth = smooth
        self.g1_dim = g1_dim
        self.g2_dim = g2_dim
        self.trainable_ln = trainable_ln
        self.use_sqrt_nnei = use_sqrt_nnei
        self.g1_out_conv = g1_out_conv
        self.g1_out_mlp = g1_out_mlp
        self.ln_eps = ln_eps
        self.precision = precision

        validate_update(update_style, update_residual_init)
        if update_g1_has_grrg:
            validate_axis_neuron(axis_neuron, g2_dim, "g2_dim")
        if update_g1_has_drrd:
            validate_axis_neuron(axis_neuron, g1_dim, "g1_dim")
        residual = partial(
            get_residual,
            scale=update_residual,
            mode=update_residual_init,
            precision=precision,
            trainable=trainable,
        )
        g1_residual = []
        g2_residual = []
        h2_residual = []

        g1_in_dim = self.cal_1_dim(g1_dim, g2_dim, self.axis_neuron)
        linear = layers(self).NativeLayer
        if g1_in_dim > 0:
            if self.update_style == "res_residual":
                g1_residual.append(residual(g1_dim, seed=child_seed(seed, 0)))
            self.linear1 = linear(
                g1_in_dim,
                g1_dim,
                precision=precision,
                seed=child_seed(seed, 1),
                trainable=trainable,
            )
        else:
            self.linear1 = None
        self.linear2 = None
        self.proj_g1g2 = None
        self.proj_g1g1g2 = None
        self.attn2g_map = None
        self.attn2_mh_apply = None
        self.attn2_lm = None
        self.attn2_ev_apply = None
        self.loc_attn = None

        if self.update_chnnl_2:
            self.linear2 = linear(
                g2_dim,
                g2_dim,
                precision=precision,
                seed=child_seed(seed, 2),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g2_residual.append(residual(g2_dim, seed=child_seed(seed, 3)))
        if self.g1_out_mlp:
            self.g1_self_mlp = linear(
                g1_dim,
                g1_dim,
                precision=precision,
                seed=child_seed(seed, 15),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g1_residual.append(residual(g1_dim, seed=child_seed(seed, 16)))
        else:
            self.g1_self_mlp = None
        if self.update_g1_has_conv:
            if not self.g1_out_conv:
                self.proj_g1g2 = linear(
                    g1_dim,
                    g2_dim,
                    bias=False,
                    precision=precision,
                    seed=child_seed(seed, 4),
                    trainable=trainable,
                )
            else:
                self.proj_g1g2 = linear(
                    g2_dim,
                    g1_dim,
                    bias=False,
                    precision=precision,
                    seed=child_seed(seed, 4),
                    trainable=trainable,
                )
                if self.update_style == "res_residual":
                    g1_residual.append(residual(g1_dim, seed=child_seed(seed, 17)))
        if self.update_g2_has_g1g1:
            self.proj_g1g1g2 = linear(
                g1_dim,
                g2_dim,
                bias=False,
                precision=precision,
                seed=child_seed(seed, 5),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g2_residual.append(residual(g2_dim, seed=child_seed(seed, 6)))
        if self.update_g2_has_attn or self.update_h2:
            self.attn2g_map = self._attn2g_map_cls(
                g2_dim,
                attn2_hidden,
                attn2_nhead,
                attn2_has_gate,
                self.smooth,
                precision=precision,
                seed=child_seed(seed, 7),
                trainable=trainable,
            )
            if self.update_g2_has_attn:
                self.attn2_mh_apply = self._attn2_mh_apply_cls(
                    g2_dim,
                    attn2_nhead,
                    precision=precision,
                    seed=child_seed(seed, 8),
                    trainable=trainable,
                )
                self.attn2_lm = layers(self).LayerNorm(
                    g2_dim,
                    eps=ln_eps,
                    trainable=trainable_ln,
                    precision=precision,
                    seed=child_seed(seed, 9),
                )
                if self.update_style == "res_residual":
                    g2_residual.append(residual(g2_dim, seed=child_seed(seed, 10)))

            if self.update_h2:
                self.attn2_ev_apply = self._attn2_ev_apply_cls(
                    g2_dim,
                    attn2_nhead,
                    precision=precision,
                    seed=child_seed(seed, 11),
                    trainable=trainable,
                )
                if self.update_style == "res_residual":
                    h2_residual.append(residual(1, seed=child_seed(seed, 12)))
        if self.update_g1_has_attn:
            self.loc_attn = self._loc_attn_cls(
                g1_dim,
                attn1_hidden,
                attn1_nhead,
                self.smooth,
                precision=precision,
                seed=child_seed(seed, 13),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g1_residual.append(residual(g1_dim, seed=child_seed(seed, 14)))

        # Residual scales follow the projections in optimizer order and remain
        # trainable even when the projections are frozen.
        self.g1_residual = parameter_list(self, g1_residual)
        self.g2_residual = parameter_list(self, g2_residual)
        self.h2_residual = parameter_list(self, h2_residual)

    def cal_1_dim(self, g1d: int, g2d: int, ax: int) -> int:
        ret = g1d if not self.g1_out_mlp else 0
        if self.update_g1_has_grrg:
            ret += g2d * ax
        if self.update_g1_has_drrd:
            ret += g1d * ax
        if self.update_g1_has_conv and not self.g1_out_conv:
            ret += g2d
        return ret

    def _convolution_features(self, gg1: Array, g2: Array) -> tuple[Array, Array]:
        """Match widths before the elementwise convolution product."""
        assert self.proj_g1g2 is not None
        if self.g1_out_conv:
            return gg1, self.proj_g1g2(g2)
        return self.proj_g1g2(gg1), g2

    def _update_g1_conv(
        self,
        gg1: Array,
        g2: Array,
        nlist_mask: Array,
        sw: Array,
    ) -> Array:
        """Sum masked products over the fixed neighbor slots."""
        xp = array_api_compat.array_namespace(gg1, g2, nlist_mask, sw)
        gg1, g2 = self._convolution_features(gg1, g2)
        gg1 = _apply_nlist_mask(gg1, nlist_mask)
        degree = None
        if self.smooth:
            gg1 = gg1 * sw[..., None]
        else:
            degree = xp.sum(xp.astype(nlist_mask, gg1.dtype), axis=-1)[..., None]
        scale = _neighbor_scale(g2.shape[2], degree, use_sqrt=False)
        return xp.sum(g2 * gg1, axis=2) * scale

    def _update_g1_conv_graph(
        self,
        gg1: Array,
        g2: Array,
        edge_mask: Array,
        sw: Array,
        dst: Array,
        n_total: int,
        nnei: int,
    ) -> Array:
        """Sum products by center, using capacity ``nnei`` for smooth normalization.

        The output width is ng1 for a separate convolution update and ng2
        for the concatenated update.
        """
        xp = array_api_compat.array_namespace(gg1, g2, edge_mask, sw)
        gg1, g2 = self._convolution_features(gg1, g2)
        gg1 = gg1 * xp.astype(edge_mask[:, None], gg1.dtype)
        degree = None
        if self.smooth:
            gg1 = gg1 * sw[:, None]
        else:
            degree = segment_sum(xp.astype(edge_mask, gg1.dtype), dst, n_total)[:, None]
        scale = _neighbor_scale(nnei, degree, use_sqrt=False)
        return segment_sum(g2 * gg1, dst, n_total) * scale

    def _update_g2_g1g1(
        self,
        g1: Array,  # nf x nloc x ng1
        gg1: Array,  # nf x nloc x nnei x ng1
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        """Multiply endpoint features and zero the unoccupied neighbor slots."""
        ret = _apply_nlist_mask(g1[..., None, :] * gg1, nlist_mask)
        return ret * sw[..., None] if self.smooth else ret

    def _update_g2_g1g1_graph(
        self,
        g1: Array,
        gg1: Array,
        dst: Array,
        edge_mask: Array,
        sw: Array,
    ) -> Array:
        """Multiply each center row by its gathered neighbor features."""
        xp = array_api_compat.array_namespace(g1, gg1, edge_mask, sw)
        ret = xp.take(g1, dst, axis=0) * gg1
        ret = ret * xp.astype(edge_mask[:, None], ret.dtype)
        return ret * sw[:, None] if self.smooth else ret

    @property
    def _needs_neighbors(self) -> bool:
        return (
            self.update_g1_has_drrd
            or self.update_g1_has_conv
            or self.update_g1_has_attn
            or self.update_g2_has_g1g1
        )

    def _combine(
        self,
        g1: Array,
        g2: Array,
        h2: Array,
        *,
        convolution: Array | None,
        grrg: Array | None,
        drrd: Array | None,
        local_attention: Array | None,
        endpoint_product: Array | None,
        pair_attention: Array | None,
        vector_attention: Array | None,
    ) -> tuple[Array, Array, Array]:
        """Assemble projection inputs and residuals in checkpoint order."""
        xp = array_api_compat.array_namespace(g1, g2, h2)
        # Node residuals follow the active self projection, separate
        # convolution, joint projection and local attention, in that order.
        node_updates = [g1]
        mlp = []
        if self.g1_self_mlp is None:
            mlp.append(g1)
        else:
            node_updates.append(self.act(self.g1_self_mlp(g1)))
        if convolution is not None:
            if self.g1_out_conv:
                node_updates.append(convolution)
            else:
                mlp.append(convolution)
        if grrg is not None:
            mlp.append(grrg)
        if drrd is not None:
            mlp.append(drrd)
        if self.linear1 is not None:
            node_updates.append(self.act(self.linear1(xp.concat(mlp, axis=-1))))
        if local_attention is not None:
            node_updates.append(local_attention)

        if self.linear2 is not None:
            pair_updates = [g2, self.act(self.linear2(g2))]
            if endpoint_product is not None:
                assert self.proj_g1g1g2 is not None
                pair_updates.append(self.proj_g1g1g2(endpoint_product))
            if pair_attention is not None:
                assert self.attn2_lm is not None
                pair_updates.append(self.attn2_lm(pair_attention))
            g2 = combine_updates(pair_updates, self.update_style, self.g2_residual)
            vectors = [h2]
            if vector_attention is not None:
                vectors.append(vector_attention)
            h2 = combine_updates(vectors, self.update_style, self.h2_residual)
        g1 = combine_updates(node_updates, self.update_style, self.g1_residual)
        return g1, g2, h2

    def call(
        self,
        g1_ext: Array,  # nf x nall x ng1
        g2: Array,  # nf x nloc x nnei x ng2
        h2: Array,  # nf x nloc x nnei x 3
        nlist: Array,  # nf x nloc x nnei
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # switch func, nf x nloc x nnei
    ) -> tuple[Array, Array, Array]:
        """Apply one layer to local nodes and their fixed-width neighbor slots.

        ``nlist`` addresses the extended node features. The result contains
        invariant nodes with shape (nf, nloc, ng1), invariant pairs with shape
        (nf, nloc, nnei, ng2) and vectors with shape (nf, nloc, nnei, 3).
        """
        nf, nloc, nnei, _ = g2.shape
        g1 = xp_take_first_n(g1_ext, 1, nloc)
        assert statically_compatible_shape(g1.shape[:2], (nf, nloc))
        assert statically_compatible_shape(h2.shape[:3], (nf, nloc, nnei))
        gg1 = _make_nei_g1(g1_ext, nlist) if self._needs_neighbors else None
        product = pair = vector = None
        if self.proj_g1g1g2 is not None:
            assert gg1 is not None
            product = self._update_g2_g1g1(g1, gg1, nlist_mask, sw)
        if self.attn2g_map is not None:
            weights = self.attn2g_map(g2, h2, nlist_mask, sw)
            if self.attn2_mh_apply is not None:
                pair = self.attn2_mh_apply(weights, g2)
            if self.attn2_ev_apply is not None:
                vector = self.attn2_ev_apply(weights, h2)

        def invariant(features: Array) -> Array:
            return symmetrization_op(
                features,
                h2,
                nlist_mask,
                sw,
                self.axis_neuron,
                smooth=self.smooth,
                use_sqrt_nnei=self.use_sqrt_nnei,
            )

        conv = drrd = attention = None
        if gg1 is not None:
            if self.update_g1_has_conv:
                conv = self._update_g1_conv(gg1, g2, nlist_mask, sw)
            if self.update_g1_has_drrd:
                drrd = invariant(gg1)
            if self.loc_attn is not None:
                attention = self.loc_attn(g1, gg1, nlist_mask, sw)
        return self._combine(
            g1,
            g2,
            h2,
            convolution=conv,
            grrg=invariant(g2) if self.update_g1_has_grrg else None,
            drrd=drrd,
            local_attention=attention,
            endpoint_product=product,
            pair_attention=pair,
            vector_attention=vector,
        )

    def call_graph(
        self,
        g1: Array,
        g2: Array,
        h2: Array,
        src: Array,
        dst: Array,
        edge_mask: Array,
        sw: Array,
        n_total: int,
        nnei: int,
        pairs: tuple[Array, Array, Array] | None = None,
        *,
        node_attention: _SmoothAttention | None,
        edge_attention: _SmoothAttention | None,
    ) -> tuple[Array, Array, Array]:
        """Apply one message layer using segmented reductions over ``dst``.

        Parameters
        ----------
        g1
            Flat node-wise atomic invariant rep, with shape [n_total, ng1].
            All rows participate, including halo rows that the next
            communication step replaces with their owners' features.
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        src
            Source (neighbor) node index of each edge, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape [n_edge].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        sw
            The switch function, with shape [n_edge].
        n_total
            Total number of nodes.
        nnei
            Capacity for smooth normalization and attention denominators.
        pairs
            ``(q_e, k_e, pair_mask)`` from
            :func:`~deepmd.dpmodel.neighbor.graph.center_edge_pairs`.
            Required for invariant or equivariant pair attention.
        node_attention, edge_attention
            Cutoff and slot data per center and per edge query, respectively.

        Returns
        -------
        g1_new : [n_total, ng1]     updated node channel
        g2_new : [n_edge, ng2]      updated edge channel, invariant
        h2_new : [n_edge, 3]        updated edge channel, equivariant
        """
        xp = array_api_compat.array_namespace(g1, g2, h2)
        gg1 = xp.take(g1, src, axis=0) if self._needs_neighbors else None
        product = pair = vector = None
        if self.proj_g1g1g2 is not None:
            assert gg1 is not None
            product = self._update_g2_g1g1_graph(g1, gg1, dst, edge_mask, sw)
        if self.attn2g_map is not None:
            assert pairs is not None, "Edge attention requires pairs sharing a center."
            q_e, k_e, pair_mask = pairs
            e_tot = g2.shape[0]
            weights = self.attn2g_map.call_graph(
                g2, h2, q_e, k_e, pair_mask, e_tot, edge_attention
            )
            if self.attn2_mh_apply is not None:
                pair = self.attn2_mh_apply.call_graph(weights, g2, q_e, k_e, e_tot)
            if self.attn2_ev_apply is not None:
                vector = self.attn2_ev_apply.call_graph(weights, h2, q_e, k_e, e_tot)

        def invariant(features: Array) -> Array:
            return symmetrization_op_graph(
                features,
                h2,
                edge_mask,
                sw,
                dst,
                n_total,
                nnei,
                self.axis_neuron,
                smooth=self.smooth,
                use_sqrt_nnei=self.use_sqrt_nnei,
            )

        conv = drrd = attention = None
        if gg1 is not None:
            if self.update_g1_has_conv:
                conv = self._update_g1_conv_graph(
                    gg1, g2, edge_mask, sw, dst, n_total, nnei
                )
            if self.update_g1_has_drrd:
                drrd = invariant(gg1)
            if self.loc_attn is not None:
                attention = self.loc_attn.call_graph(
                    g1, gg1, edge_mask, dst, n_total, node_attention
                )
        return self._combine(
            g1,
            g2,
            h2,
            convolution=conv,
            grrg=invariant(g2) if self.update_g1_has_grrg else None,
            drrd=drrd,
            local_attention=attention,
            endpoint_product=product,
            pair_attention=pair,
            vector_attention=vector,
        )

    def serialize(self) -> dict:
        """Record the layer configuration, active projections and residual weights."""
        return {
            "@class": "RepformerLayer",
            "@version": 2,
            **_layer_options(self),
            "update_chnnl_2": self.update_chnnl_2,
            **self._serialize_variables(),
        }


class DescrptBlockRepformers(DescriptorBlock):
    """Update invariant node features and invariant and equivariant pair features.

    Each layer can combine convolution, invariant contractions and local
    attention to update nodes. Optional pair updates project the elementwise
    product of endpoint features or mix pairs with attention weights. The
    final layer updates nodes only. With ``direct_dist``, the initial pair
    features are distance and displacement divided by ``rcut``.
    See :class:`.dpa2.RepformerArgs` for switching and residual weights.
    """

    _layer_cls = RepformerLayer
    _pair_exclude_mask_cls = PairExcludeMask

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: int,
        ntypes: int,
        nlayers: int = 3,
        g1_dim: int = 128,
        g2_dim: int = 16,
        axis_neuron: int = 4,
        direct_dist: bool = False,
        update_g1_has_conv: bool = True,
        update_g1_has_drrd: bool = True,
        update_g1_has_grrg: bool = True,
        update_g1_has_attn: bool = True,
        update_g2_has_g1g1: bool = True,
        update_g2_has_attn: bool = True,
        update_h2: bool = False,
        attn1_hidden: int = 64,
        attn1_nhead: int = 4,
        attn2_hidden: int = 16,
        attn2_nhead: int = 4,
        attn2_has_gate: bool = False,
        activation_function: str = "tanh",
        update_style: str = "res_avg",
        update_residual: float = 0.001,
        update_residual_init: str = "norm",
        set_davg_zero: bool = True,
        smooth: bool = True,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        precision: str = "float64",
        trainable_ln: bool = True,
        use_sqrt_nnei: bool = True,
        g1_out_conv: bool = True,
        g1_out_mlp: bool = True,
        ln_eps: float | None = 1e-5,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.ntypes = ntypes
        if nlayers < 0:
            raise ValueError(f"Expected nlayers >= 0, got {nlayers}.")
        self.nlayers = nlayers
        sel = [sel] if isinstance(sel, int) else sel
        self.nnei = neighbor_capacity(sel)
        assert len(sel) == 1
        self.sel = sel
        self.axis_neuron = axis_neuron
        self.set_davg_zero = set_davg_zero
        self.g1_dim = g1_dim
        self.g2_dim = g2_dim
        self.update_g1_has_conv = update_g1_has_conv
        self.update_g1_has_drrd = update_g1_has_drrd
        self.update_g1_has_grrg = update_g1_has_grrg
        self.update_g1_has_attn = update_g1_has_attn
        self.update_g2_has_g1g1 = update_g2_has_g1g1
        self.update_g2_has_attn = update_g2_has_attn
        self.update_h2 = update_h2
        self.attn1_hidden = attn1_hidden
        self.attn1_nhead = attn1_nhead
        self.attn2_has_gate = attn2_has_gate
        self.attn2_hidden = attn2_hidden
        self.attn2_nhead = attn2_nhead
        self.activation_function = activation_function
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.direct_dist = direct_dist
        self.act = get_activation_fn(self.activation_function)
        self.smooth = smooth
        self.emask = self._pair_exclude_mask_cls(self.ntypes, exclude_types)
        self.env_protection = env_protection
        self.precision = precision
        self.trainable_ln = trainable_ln
        self.use_sqrt_nnei = use_sqrt_nnei
        self.g1_out_conv = g1_out_conv
        self.g1_out_mlp = g1_out_mlp
        self.ln_eps = ln_eps

        self.g2_embd = layers(self).NativeLayer(
            1,
            self.g2_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        options = _layer_options(self)
        self.layers = module_list(
            self,
            [
                self._layer_cls(
                    **options,
                    update_chnnl_2=(ii != nlayers - 1),
                    update_residual=update_residual,
                    update_residual_init=update_residual_init,
                    seed=child_seed(child_seed(seed, 1), ii),
                    trainable=trainable,
                )
                for ii in range(nlayers)
            ],
        )

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        self["davg"] = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self["dstd"] = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])

    def get_rcut(self) -> float:
        """Return the neighbor cutoff in Å."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Return the smoothing radius in Å."""
        return self.rcut_smth

    def get_env_protection(self) -> float:
        """Return the distance offset in the environment matrix."""
        return self.env_protection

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
        return self.g2_dim

    def mixed_types(self) -> bool:
        """Use a single neighbor list for all species."""
        return True

    @property
    def dim_out(self) -> int:
        """Return the width of the node features."""
        return self.g1_dim

    @property
    def dim_in(self) -> int:
        """Return the width of the input node features."""
        return self.g1_dim

    @property
    def dim_emb(self) -> int:
        """Return the number of rotation basis vectors."""
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Fit the variable normalization terms from cached or sampled moments."""
        compute_env_stats(self, merged, path)

    def uses_edge_pairs(self) -> bool:
        """Only layers updating edge channels can require attention pairs."""
        return any(layer.update_g2_has_attn or layer.update_h2 for layer in self.layers)

    @staticmethod
    def _exchange_ghosts_graph(rows: Array, comm_dict: dict) -> Array:
        """Refresh halo rows of a single frame before a message-passing layer."""
        raise NotImplementedError(
            "Graph communication requires a backend with halo exchange."
        )

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        g1_input: Array,
        comm_dict: dict | None = None,
        static_nnei: int | None = None,
        *,
        slots: TypeSlots | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Update node and edge features on the graph.

        Parameters
        ----------
        graph
            A :class:`~deepmd.dpmodel.neighbor.graph.NeighborGraph` whose
            ``edge_index = [src, dst]`` (src = neighbor or halo, dst = center),
            ``edge_vec = r_src - r_dst`` and ``edge_mask`` marks real edges.
        atype
            (N,) flat node atom types (``N = sum(graph.n_node)``).
        g1_input
            Node features before activation with shape (N, g1_dim).
        comm_dict
            Local owner indices or a single-frame inter-rank exchange plan.
            Omit when edges address local owners directly.
        static_nnei
            When the graph uses the shape-static center-major layout
            (``graph_from_dense_quartet`` / ``from_dense_quartet(compact=False)``,
            ``E = n_center * nnei``), pass ``nnei`` so the attention edge-pair
            enumeration avoids ``nonzero`` during export. ``None``
            (carry-all / compact graphs) selects the dynamic eager form.
        slots
            Occupied slots after the block cutoff and neighbor limit. Block
            exclusions keep the slot numbers of the remaining neighbors.
            Edge outputs follow the surviving slots.

        Returns
        -------
        g1 : Array
            (N, dim_out) updated node channel.
        g2 : Array
            (E, ng2) updated edge channel, invariant.
        h2 : Array
            (E, 3) updated edge channel, equivariant.
        rot_mat : Array
            (N, dim_emb, 3) rotationally equivariant single-particle
            representation.
        sw : Array
            (E,) smooth switch, zeroed on padding edges.
        """
        xp = array_api_compat.array_namespace(graph.edge_vec, atype)
        n_total = atype.shape[0]
        graph = apply_pair_exclusion(graph, atype, self.emask)
        if slots is None:
            src, dst = graph.edge_index[0, :], graph.edge_index[1, :]
            edge_mask = graph.edge_mask
            vec, length = graph.edge_vec, None
            rr, sw_e = edge_env_mat(
                vec,
                xp.take(atype, dst, axis=0),
                self.mean[:, 0, :],
                self.stddev[:, 0, :],
                self.rcut,
                self.rcut_smth,
                protection=self.env_protection,
                edge_mask=edge_mask,
                return_sw=True,
            )
        else:
            # Every reduction masks vacant slots, even when normalization
            # gives them nonzero features. Only smooth attention counts
            # their keys in its fixed-width softmax denominator.
            if self.emask.get_exclude_types():
                keep = xp_take_rows(graph.edge_mask, slots.edges)
                slots = subslots(graph, slots, keep)
            rows = slot_env_mat(
                graph,
                atype,
                slots.edges,
                slots.slot,
                self.mean,
                self.stddev,
                self.rcut,
                self.rcut_smth,
                self.env_protection,
                precision=self.precision,
            )
            src = xp_take_rows(graph.edge_index[0, :], slots.edges)
            dst = rows.dst
            edge_mask = xp.ones_like(dst, dtype=xp.bool)
            vec, length = rows.vec, rows.length
            rr, sw_e = rows.env, rows.sw
        sw = sw_e[:, 0]
        g1 = self.act(g1_input)  # (N, g1_dim)
        if self.direct_dist:
            if length is None:
                length = safe_for_vector_norm(vec, axis=-1, keepdims=True)
            g2, h2 = length / self.rcut, vec / self.rcut
        else:
            g2, h2 = rr[:, :1], rr[:, 1:]
        g2 = self.act(self.g2_embd(g2))  # (E, ng2)
        pairs = None
        # All attention layers share the ordered pairs, including the diagonal.
        if self.uses_edge_pairs():
            if slots is None:
                pairs = center_edge_pairs(
                    dst,
                    edge_mask,
                    n_total,
                    static_nnei=static_nnei,
                    presorted=graph.destination_sorted,
                )
            else:
                query, key = grouped_edge_pairs(dst, slots.count)
                pairs = query, key, xp.ones_like(query, dtype=xp.bool)
        # Bounded keys leave explicit vacancies. In a full neighborhood
        # the same fractional slot assignment serves all queries of a center.
        node_attention = edge_attention = None
        if self.smooth and (pairs is not None or self.update_g1_has_attn):
            if slots is not None:
                node_attention = _SmoothAttention(sw, self.nnei - slots.count)
            elif static_nnei is not None and static_nnei <= self.nnei:
                degree = segment_sum(xp.astype(edge_mask, xp.int64), dst, n_total)
                node_attention = _SmoothAttention(sw, self.nnei - degree)
            else:
                node_attention = _SmoothAttention.full(sw, dst, n_total, self.nnei)
            if pairs is not None:
                edge_attention = node_attention.for_pairs(dst, pairs[0], pairs[1])
        for ll in self.layers:
            if comm_dict is not None:
                g1 = self._exchange_ghosts_graph(g1, comm_dict)
            g1, g2, h2 = ll.call_graph(
                g1,
                g2,
                h2,
                src,
                dst,
                edge_mask,
                sw,
                n_total,
                self.nnei,
                pairs,
                node_attention=node_attention,
                edge_attention=edge_attention,
            )
        h2g2 = _cal_hg_graph(
            g2,
            h2,
            edge_mask,
            sw,
            dst,
            n_total,
            self.nnei,
            smooth=self.smooth,
            use_sqrt_nnei=self.use_sqrt_nnei,
        )  # (N, 3, ng2)
        rot_mat = xp.matrix_transpose(h2g2)  # (N, ng2, 3)
        return g1, g2, h2, rot_mat, sw

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        del comm_dict, type_embedding
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        exclude_mask = self.emask(nlist, atype_ext)
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nf x nloc x nnei x 4
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean,
            self.stddev,
        )
        nf, nloc, nnei, _ = dmatrix.shape
        # nf x nloc x nnei
        nlist_mask = nlist != -1
        # nf x nloc x nnei
        sw = xp.reshape(sw, (nf, nloc, nnei))
        sw = xp.where(nlist_mask, sw, xp.zeros_like(sw))
        assert atype_embd_ext is not None
        atype_embd = xp_take_first_n(atype_embd_ext, 1, nloc)
        assert statically_compatible_shape(atype_embd.shape, (nf, nloc, self.g1_dim))

        g1 = self.act(atype_embd)
        # nf x nloc x nnei x 1,  nf x nloc x nnei x 3
        if not self.direct_dist:
            g2, h2 = dmatrix[..., :1], dmatrix[..., 1:]
        else:
            g2, h2 = safe_for_vector_norm(diff, axis=-1, keepdims=True), diff
            g2 = g2 / self.rcut
            h2 = h2 / self.rcut
        # nf x nloc x nnei x ng2
        g2 = self.act(self.g2_embd(g2))
        # Masked slots use index zero for a valid gather.
        nlist = xp.where(nlist_mask, nlist, xp.zeros_like(nlist))
        mapping = local_feature_mapping(mapping, nloc, atype_ext.shape[1], self.nlayers)
        feature_mapping = (
            FeatureMapping.from_mapping(mapping, self.g1_dim)
            if mapping is not None
            else None
        )
        for layer in self.layers:
            extended = feature_mapping.gather(g1) if feature_mapping is not None else g1
            g1, g2, h2 = layer(extended, g2, h2, nlist, nlist_mask, sw)

        # nf x nloc x 3 x ng2
        h2g2 = _cal_hg(
            g2,
            h2,
            nlist_mask,
            sw,
            smooth=self.smooth,
            use_sqrt_nnei=self.use_sqrt_nnei,
        )
        return g1, g2, h2, xp.matrix_transpose(h2g2), sw

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return True

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer g1 needs MPI ghost exchange.

        Repformers has no ``use_loc_mapping`` opt-out; it always passes
        ``g1`` in ``[nb, nall, n_dim]`` layout, so multi-rank always needs
        cross-rank exchange of the per-atom feature tensor.
        """
        return True

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return False

    def _serialize_variables(self) -> dict:
        """Record the embeddings, message layers and normalization arrays."""
        return {
            "g2_embd": self.g2_embd.serialize(),
            "repformer_layers": [layer.serialize() for layer in self.layers],
            "@variables": {
                "davg": to_numpy_array(self.mean),
                "dstd": to_numpy_array(self.stddev),
            },
        }

    def _restore_variables(self, data: dict) -> None:
        """Restore weights and normalization from a descriptor or standalone block."""
        self.g2_embd = layers(self).NativeLayer.deserialize(data["g2_embd"])
        self.layers = restore_layers(self, data["repformer_layers"])
        variables = data["@variables"]
        self.set_stat_mean_and_stddev(variables["davg"], variables["dstd"])

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "DescrptBlockRepformers":
        """Deserialize the descriptor block."""
        config = data.copy()
        for key in ("g2_embd", "repformer_layers", "@variables"):
            config.pop(key)
        env_mat = config.pop("env_mat")
        obj = cls(**config)
        obj._restore_variables(data)
        obj.env_mat = EnvMat.deserialize(env_mat)
        return obj

    def serialize(self) -> dict[str, Any]:
        """Serialize the descriptor block."""
        return {
            **_layer_options(self),
            "nlayers": self.nlayers,
            "direct_dist": self.direct_dist,
            "update_residual": self.update_residual,
            "update_residual_init": self.update_residual_init,
            "set_davg_zero": self.set_davg_zero,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "env_mat": self.env_mat.serialize(),
            **self._serialize_variables(),
        }
