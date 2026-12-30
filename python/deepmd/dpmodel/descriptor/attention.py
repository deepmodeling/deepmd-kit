# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gated neighbor attention and stripped embeddings for DPA1 and DPA2 RepInit."""

import math
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
    NamedTuple,
    Union,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.binding import (
    layers,
    module_list,
    parameter_list,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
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
from deepmd.dpmodel.neighbor.graph.attention import (
    AttentionTiles,
    attention_tiles,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    TypeSlots,
    vacant_neighbor_types,
    vacant_rows,
)
from deepmd.dpmodel.nn.network import (
    NetworkCollection,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.type_embed import (
    remap_atype_to_padding,
    take_type_embedding,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .descriptor import (
    DescriptorBlock,
    neighbor_capacity,
)
from .se import (
    project_edges,
)

_ATTENTION_SHIFT = 20.0
_DEGREE_GAIN_INIT_STD = 0.1


class AttentionTables(NamedTuple):
    """Frozen type gates and optional radial lookup for a stripped embedding."""

    type_table: Array
    radial: Callable[[Array], Array] | None


def serialize_attention_tables(descriptor: Any) -> dict:
    """Store the stripped embedding in the descriptor's portable record."""
    variables = {"type_embd_data": to_numpy_array(descriptor.type_embd_data)}
    if descriptor.geo_compress:
        variables["compress_data"] = [
            to_numpy_array(d) for d in descriptor.compress_data
        ]
        variables["compress_info"] = [
            to_numpy_array(i) for i in descriptor.compress_info
        ]
    return {"@variables": variables, "geo_compress": descriptor.geo_compress}


def load_attention_tables(descriptor: Any, compress: dict) -> None:
    """Restore frozen type gates and optional radial tables on the descriptor."""
    variables = compress["@variables"]
    set_buffer(descriptor, "type_embd_data", variables["type_embd_data"])
    descriptor.geo_compress = compress.get("geo_compress", False)
    if descriptor.geo_compress:
        descriptor.compress_data = parameter_list(
            descriptor, variables["compress_data"], trainable=False
        )
        descriptor.compress_info = parameter_list(
            descriptor, variables["compress_info"], trainable=False
        )
    descriptor.compress = True


def attention_tables(descriptor: Any) -> AttentionTables | None:
    """Bind the embedding tables shared by DPA1 and the DPA2 RepInit block."""
    if not descriptor.compress:
        return None
    radial = None
    if descriptor.geo_compress:
        radial = partial(
            descriptor._tabulate_points,
            descriptor.compress_data,
            descriptor.compress_info,
        )
    return AttentionTables(descriptor.type_embd_data, radial)


class _AttentionRows(NamedTuple):
    """Moment contributions and the subset that participates in attention."""

    nei_type: Array
    dst: Array
    env: Array
    sw: Array
    basis: Array
    active: Array
    multiplicity: Array | None

    def moments(self, embedding: Array, n_nodes: int, *, bounded: bool) -> Array:
        """Sum the embedding and basis outer products at each center."""
        xp = array_api_compat.array_namespace(embedding)
        dst, basis = self.dst, self.basis
        if self.multiplicity is not None:
            weight = xp.astype(self.multiplicity[:, None], embedding.dtype, copy=False)
            embedding = embedding * weight
        if not bounded:
            outer = embedding[:, :, None] * basis[:, None, :]
            return segment_sum(outer, dst, n_nodes)

        # Merge the vacant and occupied runs in center order. Each local
        # block contracts before the center reduction, avoiding an edge
        # tensor with both the embedding and moment axes.
        if self.multiplicity is not None:
            order = xp.argsort(dst, stable=True)
            dst = xp_take_rows(dst, order)
            basis = xp_take_rows(basis, order)
            embedding = xp_take_rows(embedding, order)
        count = segment_sum(xp.ones_like(dst, dtype=xp.int64), dst, n_nodes)
        return xp.matrix_transpose(project_edges(dst, count, basis, embedding))


class _AttentionPairs(NamedTuple):
    """Scalar pair operations over explicit query and key edge indices."""

    q: Array
    k: Array
    valid: Array
    n_edges: int

    def query(self, values: Array) -> Array:
        return xp_take_rows(values, self.q)

    def key(self, values: Array) -> Array:
        return xp_take_rows(values, self.k)

    def dot(self, query: Array, key: Array) -> Array:
        xp = array_api_compat.array_namespace(query)
        return xp.sum(self.query(query) * self.key(key), axis=-1)

    def softmax(
        self,
        logits: Array,
        *,
        vacant_count: Array | None = None,
        phantom_logit: float | None = None,
    ) -> Array:
        # In a static layout the padding pairs carry the vacant logit
        # explicitly. Smooth attention includes them in the denominator.
        mask = self.valid if phantom_logit is None else None
        return segment_softmax(
            logits,
            self.q,
            self.n_edges,
            mask=mask,
            vacant_count=vacant_count,
            phantom_logit=0.0 if phantom_logit is None else phantom_logit,
        )

    def combine(self, weight: Array, value: Array) -> Array:
        return segment_sum(weight[:, None] * self.key(value), self.q, self.n_edges)


class _GraphAttentionMask(NamedTuple):
    """Query-key pairs and geometric factors shared by all attention layers."""

    pairs: _AttentionPairs | AttentionTiles
    sw_q: Array | None
    sw_k: Array | None
    angular: Array | None
    vacant_count: Array | None


def np_softmax(x: Array, axis: int = -1) -> Array:
    """Normalize attention logits, assigning zero weight to fully masked rows."""
    xp = array_api_compat.array_namespace(x)
    x = xp.where(xp.isnan(x), xp.zeros_like(x), x)
    maximum = xp.max(x, axis=axis, keepdims=True)
    # An isolated center has only -inf keys. A finite shift gives each key
    # zero mass, and a unit denominator keeps the backward pass finite.
    empty = maximum == -xp.inf
    shifted = x - xp.where(empty, xp.zeros_like(maximum), maximum)
    weight = xp.exp(shifted)
    total = xp.sum(weight, axis=axis, keepdims=True)
    return weight / xp.where(empty, xp.ones_like(total), total)


def np_normalize(x: Array, axis: int = -1) -> Array:
    """Normalize nonzero attention projections and preserve zero vectors."""
    xp = array_api_compat.array_namespace(x)
    # Small half-precision components can underflow when squared, even
    # though the vector length itself is representable.
    if x.dtype == getattr(xp, "float16", None):
        values = xp.astype(x, xp.float32)
        norm = safe_for_vector_norm(values, axis=axis, keepdims=True)
        norm = xp.astype(norm, x.dtype)
    else:
        norm = safe_for_vector_norm(x, axis=axis, keepdims=True)
    return x / xp.where(norm == 0, xp.ones_like(norm), norm)


def _attention_direction(env: Array) -> Array:
    """Normalize the three directional channels of each environment row."""
    xp = array_api_compat.array_namespace(env)
    direction = env[..., 1:4]
    # Every nonzero float16 direction is longer than the 1e-12 floor.
    if direction.dtype == getattr(xp, "float16", None):
        return np_normalize(direction)
    norm = safe_for_vector_norm(direction, axis=-1, keepdims=True)
    return direction / xp.maximum(norm, xp.full_like(norm, 1e-12))


def build_dpa1_moment_basis(
    rr: Array,
    diff: Array,
    switch: Array,
    radial_stddev: Array,
    valid_mask: Array,
    lmax: int,
    protection: float,
) -> Array:
    """Build the DPA1 Cartesian moment basis through angular degree ``lmax``.

    Parameters
    ----------
    rr
        Normalized environment matrix with shape ``(..., 4)``.
    diff
        Neighbor displacement vectors with shape ``(..., 3)``.
    switch
        Smooth cutoff values with shape ``(..., 1)``.
    radial_stddev
        Scalar environment standard deviation with shape ``(..., 1)``.
    valid_mask
        Valid non-excluded neighbor mask with shape ``(...)``.
    lmax
        Maximum angular degree. Supported values are 1 through 4.
    protection
        Distance protection added to the radial denominator.

    Returns
    -------
    Array
        Moment basis with shape ``(..., (lmax + 1) ** 2)``.
    """
    if lmax == 1:
        return rr

    xp = array_api_compat.array_namespace(rr, diff, switch, radial_stddev)
    distance_squared = xp.sum(diff * diff, axis=-1, keepdims=True)
    direction_mask = distance_squared > 0.0
    safe_distance = xp.sqrt(
        xp.where(direction_mask, distance_squared, xp.ones_like(distance_squared))
    )
    basis_mask = valid_mask[..., None] & direction_mask
    denominator = xp.where(
        basis_mask,
        safe_distance + protection,
        xp.ones_like(safe_distance),
    )
    direction = diff / denominator * xp.astype(basis_mask, diff.dtype)
    radial = switch / denominator / radial_stddev * xp.astype(basis_mask, switch.dtype)

    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    q = x * x + y * y + z * z
    sqrt_three = math.sqrt(3.0)
    degree_two = xp.stack(
        [
            sqrt_three * x * y,
            sqrt_three * y * z,
            0.5 * (3.0 * z * z - q),
            sqrt_three * x * z,
            0.5 * sqrt_three * (x * x - y * y),
        ],
        axis=-1,
    )
    blocks = [rr, radial * degree_two]
    if lmax >= 3:
        degree_three = xp.stack(
            [
                math.sqrt(5.0 / 8.0) * y * (3.0 * x * x - y * y),
                math.sqrt(15.0) * x * y * z,
                math.sqrt(3.0 / 8.0) * y * (5.0 * z * z - q),
                0.5 * z * (5.0 * z * z - 3.0 * q),
                math.sqrt(3.0 / 8.0) * x * (5.0 * z * z - q),
                0.5 * math.sqrt(15.0) * z * (x * x - y * y),
                math.sqrt(5.0 / 8.0) * x * (x * x - 3.0 * y * y),
            ],
            axis=-1,
        )
        blocks.append(radial * degree_three)
    if lmax >= 4:
        z2 = z * z
        x2_minus_y2 = x * x - y * y
        degree_four = xp.stack(
            [
                0.5 * math.sqrt(35.0) * x * y * x2_minus_y2,
                0.25 * math.sqrt(70.0) * y * z * (3.0 * x * x - y * y),
                0.5 * math.sqrt(5.0) * x * y * (7.0 * z2 - q),
                0.25 * math.sqrt(10.0) * y * z * (7.0 * z2 - 3.0 * q),
                0.125 * (35.0 * z2 * z2 - 30.0 * z2 * q + 3.0 * q * q),
                0.25 * math.sqrt(10.0) * x * z * (7.0 * z2 - 3.0 * q),
                0.25 * math.sqrt(5.0) * x2_minus_y2 * (7.0 * z2 - q),
                0.25 * math.sqrt(70.0) * x * z * (x * x - 3.0 * y * y),
                0.125 * math.sqrt(35.0) * (x**4 - 6.0 * x * x * y * y + y**4),
            ],
            axis=-1,
        )
        blocks.append(radial * degree_four)
    return xp.concat(blocks, axis=-1)


def build_dpa1_degree_weights(
    raw_gain: Array,
    lmax: int,
    reference: Array,
) -> Array:
    """Expand non-negative per-degree Gram weights to packed moment rows."""
    xp = array_api_compat.array_namespace(raw_gain, reference)
    device = array_api_compat.device(reference)
    blocks = [xp.ones((4,), dtype=reference.dtype, device=device)]
    for degree in range(2, lmax + 1):
        weight = raw_gain[degree - 2] * raw_gain[degree - 2]
        blocks.append(xp.broadcast_to(weight, (2 * degree + 1,)))
    return xp.concat(blocks)


class GatedAttentionLayer(NativeOP):
    r"""Projected gated self-attention output.

    With projected queries, keys, and values, the layer returns only the
    attention output (the residual connection is applied by
    :class:`NeighborGatedAttentionLayer`):

    .. math::
        Q,K,V=\operatorname{split}(H W_{\mathrm{in}}),\qquad
        L=\alpha\,\widetilde Q\widetilde K^T,\qquad
        S_{ij}=s_i s_j,

    .. math::

        \overline L_{ij}=(L_{ij}+c)S_{ij}-c,\qquad
        \overline A_{ij}=\operatorname{softmax}_{j}(\overline L_{ij}),
        \qquad A_{ij}=S_{ij}\overline A_{ij},

        O=\operatorname{reshape}((A\odot R)V)W_{\mathrm{out}}.

    Here the tildes denote optional per-vector normalization of :math:`Q`,
    :math:`K`, and :math:`V`.  The implementation uses
    :math:`\alpha=(d\,s)^{-1/2}` for ``scaling_factor`` :math:`s`, or the
    configured ``temperature`` value when it is provided.  Neighbor masks and
    cutoff smoothing modifies both the logits before softmax and, through
    :math:`S`, the attention amplitude afterward.  Without smoothing, invalid
    keys are masked before softmax and invalid query rows are zeroed.  The
    optional angular matrix :math:`R` is applied after these operations.
    """

    def __init__(
        self,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int = 1,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        bias: bool = True,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a multi-head neighbor-wise attention net."""
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dotr = dotr
        self.do_mask = do_mask
        self.bias = bias
        self.smooth = smooth
        self.scaling_factor = scaling_factor
        self.temperature = temperature
        self.precision = precision
        self.scaling = (
            (self.head_dim * scaling_factor) ** -0.5
            if temperature is None
            else temperature
        )
        self.normalize = normalize
        self.in_proj = layers(self).NativeLayer(
            embed_dim,
            hidden_dim * 3,
            bias=bias,
            use_timestep=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.out_proj = layers(self).NativeLayer(
            hidden_dim,
            embed_dim,
            bias=bias,
            use_timestep=False,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )

    def _split_qkv(self, projected: Array) -> tuple[Array, Array, Array]:
        """Split, normalize and scale the projected attention vectors."""
        width = self.head_dim
        q = projected[..., :width]
        k = projected[..., width : 2 * width]
        v = projected[..., 2 * width : 3 * width]
        if self.normalize:
            q = np_normalize(q)
            k = np_normalize(k)
            v = np_normalize(v)
        return q * self.scaling, k, v

    def _graph_weights(
        self, q: Array, k: Array, mask: _GraphAttentionMask, shift: float
    ) -> Array:
        """Normalize over ordered keys, including the mass of vacant slots."""
        if self.num_heads != 1:
            raise NotImplementedError("DPA1 graph attention requires a single head")
        logits = mask.pairs.dot(q, k)
        if self.smooth:
            logits = (logits + shift) * mask.sw_q * mask.sw_k - shift
            weights = mask.pairs.softmax(
                logits, vacant_count=mask.vacant_count, phantom_logit=-shift
            )
            weights = weights * mask.sw_q * mask.sw_k
        else:
            weights = mask.pairs.softmax(logits)
        if self.dotr:
            weights = weights * mask.angular
        return weights

    def call(
        self,
        query: Array,
        nei_mask: Array | _GraphAttentionMask,
        input_r: Array | None = None,
        sw: Array | None = None,
        attnw_shift: float = _ATTENTION_SHIFT,
    ) -> tuple[Array, Array]:
        q, k, v = self._split_qkv(self.in_proj(query))
        if isinstance(nei_mask, _GraphAttentionMask):
            weights = self._graph_weights(q, k, nei_mask, attnw_shift)
            return self.out_proj(nei_mask.pairs.combine(weights, v)), weights

        xp = array_api_compat.array_namespace(query, nei_mask)
        # (nf * nloc, num_heads, nnei, head_dim)
        shape = (-1, self.nnei, self.num_heads, self.head_dim)
        q = xp.permute_dims(xp.reshape(q, shape), (0, 2, 1, 3))
        k = xp.permute_dims(xp.reshape(k, shape), (0, 2, 1, 3))
        v = xp.permute_dims(xp.reshape(v, shape), (0, 2, 1, 3))
        # Attention weights
        # (nf x nloc) x num_heads x nnei x nnei
        attn_weights = q @ xp.permute_dims(k, (0, 1, 3, 2))
        nei_mask = xp.reshape(nei_mask, (-1, self.nnei))
        if self.smooth:
            sw = xp.reshape(sw, (-1, 1, self.nnei))
            attn_weights = (attn_weights + attnw_shift) * sw[:, :, :, None] * sw[
                :, :, None, :
            ] - attnw_shift
        else:
            attn_weights = xp.where(
                nei_mask[:, None, None, :],
                attn_weights,
                xp.full_like(attn_weights, -xp.inf),
            )
        attn_weights = np_softmax(attn_weights, axis=-1)
        attn_weights = xp.where(
            nei_mask[:, None, :, None], attn_weights, xp.zeros_like(attn_weights)
        )
        if self.smooth:
            attn_weights = attn_weights * sw[:, :, :, None] * sw[:, :, None, :]
        if self.dotr:
            angular_weight = xp.reshape(
                input_r @ xp.permute_dims(input_r, (0, 2, 1)),
                (-1, 1, self.nnei, self.nnei),
            )
            attn_weights = attn_weights * angular_weight
        # Output projection
        # (nf x nloc) x num_heads x nnei x head_dim
        o = attn_weights @ v
        # (nf x nloc) x nnei x (num_heads x head_dim)
        o = xp.reshape(
            xp.permute_dims(o, (0, 2, 1, 3)), (-1, self.nnei, self.hidden_dim)
        )
        output = self.out_proj(o)
        return output, attn_weights

    def serialize(self) -> dict:
        return {
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "bias": self.bias,
            "smooth": self.smooth,
            "precision": self.precision,
            "in_proj": self.in_proj.serialize(),
            "out_proj": self.out_proj.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "GatedAttentionLayer":
        data = data.copy()
        in_proj = data.pop("in_proj")
        out_proj = data.pop("out_proj")
        obj = cls(**data)
        obj.in_proj = layers(cls).NativeLayer.deserialize(in_proj)
        obj.out_proj = layers(cls).NativeLayer.deserialize(out_proj)
        return obj


class NeighborGatedAttentionLayer(NativeOP):
    r"""Single gated neighbor-attention residual layer.

    For neighbor features :math:`\mathbf X`, the layer applies gated attention,
    adds a residual connection, and normalizes the result:

    .. math::
        \mathbf X' = \operatorname{LayerNorm}\!\left(
        \mathbf X + \operatorname{GatedAttention}
        (\mathbf X, \mathbf M, \mathbf R, \mathbf S)\right),

    where :math:`\mathbf M` is the neighbor mask and the optional
    :math:`\mathbf R` and :math:`\mathbf S` supply directional and switching
    information.
    """

    _attention_cls = GatedAttentionLayer

    def __init__(
        self,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float = 1e-5,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a neighbor-wise attention layer."""
        super().__init__()
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dotr = dotr
        self.do_mask = do_mask
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.precision = precision
        self.attention_layer = self._attention_cls(
            nnei,
            embed_dim,
            hidden_dim,
            dotr=dotr,
            do_mask=do_mask,
            scaling_factor=scaling_factor,
            normalize=normalize,
            temperature=temperature,
            smooth=smooth,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.attn_layer_norm = layers(self).LayerNorm(
            self.embed_dim,
            eps=ln_eps,
            trainable=self.trainable_ln,
            precision=precision,
            seed=child_seed(seed, 1),
        )

    def call(
        self,
        x: Array,
        nei_mask: Array | _GraphAttentionMask,
        input_r: Array | None = None,
        sw: Array | None = None,
    ) -> Array:
        r"""Apply attention, its residual connection, and layer normalization.

        .. math::
            H_{\mathrm{out}}=\operatorname{LayerNorm}
            \left(H+\operatorname{GatedAttention}(H,M,R,S)\right).
        """
        residual = x
        x, _ = self.attention_layer(x, nei_mask, input_r=input_r, sw=sw)
        x = residual + x
        x = self.attn_layer_norm(x)
        return x

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "precision": self.precision,
            "attention_layer": self.attention_layer.serialize(),
            "attn_layer_norm": self.attn_layer_norm.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttentionLayer":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        attention_layer = data.pop("attention_layer")
        attn_layer_norm = data.pop("attn_layer_norm")
        obj = cls(**data)
        obj.attention_layer = cls._attention_cls.deserialize(attention_layer)
        obj.attn_layer_norm = layers(cls).LayerNorm.deserialize(attn_layer_norm)
        return obj


class NeighborGatedAttention(NativeOP):
    r"""Gated neighbor aggregation :math:`h_i'=h_i+\sum_j a_{ij}v_{ij}`."""

    network_type = NeighborGatedAttentionLayer

    def __init__(
        self,
        layer_num: int,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float = 1e-5,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a neighbor-wise attention net."""
        super().__init__()
        self.layer_num = layer_num
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dotr = dotr
        self.do_mask = do_mask
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.smooth = smooth
        self.precision = precision

        attention_layers = [
            self.network_type(
                nnei,
                embed_dim,
                hidden_dim,
                dotr=dotr,
                do_mask=do_mask,
                scaling_factor=scaling_factor,
                normalize=normalize,
                temperature=temperature,
                trainable_ln=trainable_ln,
                ln_eps=ln_eps,
                smooth=smooth,
                precision=precision,
                seed=child_seed(seed, ii),
                trainable=trainable,
            )
            for ii in range(layer_num)
        ]
        self.attention_layers = module_list(self, attention_layers)

    def call(
        self,
        input_G: Array,
        nei_mask: Array | _GraphAttentionMask,
        input_r: Array | None = None,
        sw: Array | None = None,
    ) -> Array:
        out = input_G
        for layer in self.attention_layers:
            out = layer(out, nei_mask, input_r=input_r, sw=sw)
        return out

    def __getitem__(self, key: int) -> "NeighborGatedAttentionLayer":
        if isinstance(key, int):
            return self.attention_layers[key]
        else:
            raise TypeError(key)

    def __setitem__(
        self, key: int, value: Union["NeighborGatedAttentionLayer", dict]
    ) -> None:
        if not isinstance(key, int):
            raise TypeError(key)
        if isinstance(value, self.network_type):
            pass
        elif isinstance(value, dict):
            value = self.network_type.deserialize(value)
        else:
            raise TypeError(value)
        self.attention_layers[key] = value

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "NeighborGatedAttention",
            "@version": 1,
            "layer_num": self.layer_num,
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "precision": self.precision,
            "attention_layers": [layer.serialize() for layer in self.attention_layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttention":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        attention_layers = data.pop("attention_layers")
        obj = cls(**data)
        obj.attention_layers = module_list(
            obj, [cls.network_type.deserialize(layer) for layer in attention_layers]
        )
        return obj


class DescrptBlockSeAtten(DescriptorBlock):
    r"""The attention-based descriptor block.

    This block computes an embedding matrix using attention mechanism and type embedding.
    The descriptor is computed as:

    .. math::
        \mathcal{D}^i = \frac{1}{N_c^2}(\hat{\mathcal{G}}^i)^T \mathcal{R}^i (\mathcal{R}^i)^T \hat{\mathcal{G}}^i_<,

    where :math:`\hat{\mathcal{G}}^i` is the embedding matrix after self-attention layers,
    :math:`\mathcal{R}^i` is the coordinate matrix, and :math:`\hat{\mathcal{G}}^i_<` denotes
    the first `axis_neuron` columns of :math:`\hat{\mathcal{G}}^i`.

    The embedding matrix :math:`\mathcal{G}^i` is computed by:

    .. math::
        (\mathcal{G}^i)_j = \mathcal{N}(s(r_{ji}), \mathcal{T}_i, \mathcal{T}_j),

    where :math:`\mathcal{N}` is the embedding network, :math:`s(r_{ji})` is the smoothed
    radial distance, and :math:`\mathcal{T}` denotes type embedding.

    Parameters
    ----------
    rcut : float
        The cut-off radius.
    rcut_smth : float
        Where to start smoothing.
    sel : Union[list[int], int]
        Maximally possible number of selected neighbors.
    ntypes : int
        Number of element types.
    neuron : list[int], optional
        Number of neurons in each hidden layer of the embedding net.
    axis_neuron : int, optional
        Size of the submatrix of the embedding matrix.
    tebd_dim : int, optional
        Dimension of the type embedding.
    tebd_input_mode : str, optional
        The input mode of the type embedding. Supported modes are ["concat", "strip"].
    resnet_dt : bool, optional
        Time-step `dt` in the resnet construction.
    type_one_side : bool, optional
        If True, only type embeddings of neighbor atoms are considered.
    attn : int, optional
        Hidden dimension of the attention vectors.
    attn_layer : int, optional
        Number of attention layers.
    attn_dotr : bool, optional
        If True, dot the angular gate to the attention weights.
    attn_mask : bool, optional
        If True, mask the diagonal of attention weights.
    exclude_types : list[tuple[int, int]], optional
        The excluded pairs of types which have no interaction.
    env_protection : float, optional
        Protection parameter to prevent division by zero.
    set_davg_zero : bool, optional
        Set the shift of embedding net input to zero.
    activation_function : str, optional
        The activation function in the embedding net.
    precision : str, optional
        The precision of the embedding net parameters.
    scaling_factor : float, optional
        The scaling factor of normalization in attention weights calculation.
    normalize : bool, optional
        Whether to normalize the hidden vectors in attention weights calculation.
    temperature : float, optional
        If not None, the scaling of attention weights is `temperature` itself.
    trainable_ln : bool, optional
        Whether to use trainable shift and scale weights in layer normalization.
    ln_eps : float, optional
        The epsilon value for layer normalization.
    smooth : bool, optional
        Whether to use smoothness in attention weights calculation.
    seed : int, optional
        Random seed for parameter initialization.
    trainable : bool, optional
        If the parameters are trainable.
    lmax : int, optional
        Maximum angular degree of the Cartesian moment basis. Supported values
        are 1 through 4.
    """

    _pair_exclude_mask_cls = PairExcludeMask
    _attention_cls = NeighborGatedAttention

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int] | int,
        ntypes: int,
        neuron: list[int] = [25, 50, 100],
        axis_neuron: int = 8,
        tebd_dim: int = 8,
        tebd_input_mode: str = "concat",
        resnet_dt: bool = False,
        type_one_side: bool = False,
        attn: int = 128,
        attn_layer: int = 2,
        attn_dotr: bool = True,
        attn_mask: bool = False,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        set_davg_zero: bool = False,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float | None = 1e-5,
        smooth: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool = True,
        lmax: int = 1,
    ) -> None:
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        if isinstance(sel, int):
            sel = [sel]
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self.ndescrpt = self.nnei * 4
        self.ntypes = ntypes
        self.neuron = neuron
        self.filter_neuron = self.neuron
        self.axis_neuron = axis_neuron
        if lmax not in (1, 2, 3, 4):
            raise ValueError(f"`lmax` must be between 1 and 4, got {lmax}")
        self.lmax = int(lmax)
        self.tebd_dim = tebd_dim
        self.tebd_input_mode = tebd_input_mode
        self.resnet_dt = resnet_dt
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.type_one_side = type_one_side
        self.attn = attn
        self.attn_layer = attn_layer
        self.attn_dotr = attn_dotr
        self.attn_mask = attn_mask
        self.exclude_types = exclude_types
        self.env_protection = env_protection
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.smooth = smooth
        self.trainable = bool(trainable)
        degree_gain = None
        if self.lmax > 1:
            gain_rng = np.random.default_rng(child_seed(seed, 3))
            degree_gain = gain_rng.normal(
                loc=0.0,
                scale=_DEGREE_GAIN_INIT_STD,
                size=(self.lmax - 1,),
            ).astype(PRECISION_DICT[self.precision])
        set_parameter(
            self, "adam_degree_gain_raw", degree_gain, trainable=self.trainable
        )
        self.emask = self._pair_exclude_mask_cls(self.ntypes, self.exclude_types)

        self.tebd_dim_input = self.tebd_dim if self.type_one_side else self.tebd_dim * 2
        if self.tebd_input_mode in ["concat"]:
            self.embd_input_dim = 1 + self.tebd_dim_input
        else:
            self.embd_input_dim = 1
        self.embeddings = self._embedding_network(
            self.embd_input_dim, child_seed(seed, 0)
        )
        self.embeddings_strip = (
            self._embedding_network(self.tebd_dim_input, child_seed(seed, 1))
            if self.tebd_input_mode == "strip"
            else None
        )
        self.dpa1_attention = self._attention_cls(
            self.attn_layer,
            self.nnei,
            self.filter_neuron[-1],
            self.attn,
            dotr=self.attn_dotr,
            scaling_factor=self.scaling_factor,
            normalize=self.normalize,
            temperature=self.temperature,
            trainable_ln=self.trainable_ln,
            ln_eps=self.ln_eps,
            smooth=self.smooth,
            precision=self.precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        self["davg"] = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self["dstd"] = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.orig_sel = self.sel

    def _embedding_network(
        self, input_dim: int, seed: list[int] | None
    ) -> NetworkCollection:
        """Build a shared embedding for all pairs of element types."""
        network = layers(self)
        embedding = network.EmbeddingNet(
            input_dim,
            self.neuron,
            self.activation_function,
            self.resnet_dt,
            self.precision,
            seed=seed,
            trainable=self.trainable,
        )
        return network.NetworkCollection(
            ndim=0,
            ntypes=self.ntypes,
            network_type="embedding_network",
            networks=[embedding],
        )

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.rcut_smth

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return sum(self.sel)

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.sel

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.ntypes

    def get_dim_in(self) -> int:
        """Returns the input dimension."""
        return self.dim_in

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return self.dim_out

    def get_dim_emb(self) -> int:
        """Returns the output dimension of embedding."""
        return self.filter_neuron[-1]

    def __setitem__(self, key: str, value: Array) -> None:
        if key in ("avg", "data_avg", "davg"):
            set_buffer(self, "mean", value)
        elif key in ("std", "data_std", "dstd"):
            set_buffer(self, "stddev", value)
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Array:
        if key in ("avg", "data_avg", "davg"):
            return self.mean
        elif key in ("std", "data_std", "dstd"):
            return self.stddev
        else:
            raise KeyError(key)

    def mixed_types(self) -> bool:
        """If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        """
        return True

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.env_protection

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.filter_neuron[-1] * self.axis_neuron

    @property
    def dim_in(self) -> int:
        """Returns the atomic input dimension of this descriptor."""
        return self.tebd_dim

    @property
    def dim_emb(self) -> int:
        """Returns the output dimension of embedding."""
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """
        Compute the input statistics (e.g. mean and stddev) for the descriptors from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            One dictionary of sampled arrays per system, or a callable that
            loads the samples only when the statistics need to be computed.
        path : Optional[DPPath]
            The path to the stat file.

        """
        # Statistics count vacant and excluded slots in each center's neighborhood.
        env_mat_stat = EnvMatStatSe(self)
        if path is not None:
            path = path / env_mat_stat.get_hash()
        env_mat_stat.load_or_compute_stats(merged, path)
        self.stats = env_mat_stat.stats
        mean, stddev = env_mat_stat()
        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        if not self.set_davg_zero:
            self["davg"] = xp.asarray(
                mean, dtype=self.mean.dtype, copy=True, device=device
            )
        self["dstd"] = xp.asarray(
            stddev, dtype=self.stddev.dtype, copy=True, device=device
        )

    def get_stats(self) -> dict[str, StatItem]:
        """Get the statistics of the descriptor."""
        if self.stats is None:
            raise RuntimeError(
                "The statistics of the descriptor has not been computed."
            )
        return self.stats

    def reinit_exclude(
        self,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.exclude_types = exclude_types
        self.emask.reinit(self.ntypes, self.exclude_types)

    def validate_compression(self) -> None:
        """Check that the radial network can be tabulated apart from its type gate."""
        if self.tebd_input_mode != "strip":
            raise RuntimeError("Type embedding compression only works in strip mode")
        if self.resnet_dt:
            raise RuntimeError("Model compression requires resnet_dt=False.")

    def validate_compression_exclusions(self) -> None:
        """Validate the type pairs of a compression request with exclusion limits."""
        for pair in self.exclude_types:
            if any(t not in range(self.ntypes) for t in pair):
                raise RuntimeError(
                    f"Excluded pair {pair} must use type indices in [0, {self.ntypes})."
                )
        if len(self.exclude_types) == self.ntypes**2:
            raise RuntimeError(
                "Model compression requires a nonempty set of type pairs."
            )

    def strip_type_table(self, type_embedding: Array) -> Array:
        """Evaluate the type gate with the neighbor type varying fastest."""
        assert self.embeddings_strip is not None
        if self.type_one_side:
            return self.embeddings_strip[0](type_embedding)
        xp = array_api_compat.array_namespace(type_embedding)
        ntypes, dim = type_embedding.shape
        shape = (ntypes, ntypes, dim)
        neighbor = xp.broadcast_to(type_embedding[None, :, :], shape)
        center = xp.broadcast_to(type_embedding[:, None, :], shape)
        pairs = xp.reshape(xp.concat((neighbor, center), axis=-1), (-1, 2 * dim))
        return self.embeddings_strip[0](pairs)

    def strip_type_index(
        self, center_type: Array, nei_type: Array, ntypes: int
    ) -> Array:
        """Index the padded type table with the neighbor type varying fastest.

        The center type broadcasts over the neighbor axis. The table width
        ``ntypes`` includes the padding row for virtual atoms.
        """
        xp = array_api_compat.array_namespace(nei_type)
        index = remap_atype_to_padding(nei_type, ntypes)
        if not self.type_one_side:
            center_type = remap_atype_to_padding(center_type, ntypes)
            index = center_type * ntypes + index
        return xp.astype(index, xp.int64, copy=False)

    def _strip_embedding(
        self,
        ss: Array,
        center_type: Array,
        nei_type: Array,
        type_embedding: Array,
        sw: Array,
        compression: AttentionTables | None,
    ) -> Array:
        """Apply type gates to radial embeddings on edges or explicit slots."""
        xp = array_api_compat.array_namespace(ss)
        table = (
            self.strip_type_table(type_embedding)
            if compression is None
            else compression.type_table
        )
        index = self.strip_type_index(center_type, nei_type, type_embedding.shape[0])
        gate = xp_take_rows(table, xp.reshape(index, (-1,)))
        gate = xp.reshape(gate, (*nei_type.shape, table.shape[-1]))
        if self.smooth:
            gate = gate * sw
        if compression is None or compression.radial is None:
            radial = self.embeddings[0](ss)
        else:
            values = compression.radial(xp.reshape(ss, (-1, 1)))
            radial = xp.reshape(values, (*ss.shape[:-1], self.filter_neuron[-1]))
        return radial * gate + radial

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        *,
        compression: AttentionTables | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        # nf x nloc x nnei x 4
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        nf, nloc, nnei, _ = dmatrix.shape
        atype = xp_take_first_n(atype_ext, 1, nloc)
        exclude_mask = self.emask(nlist, atype_ext)
        # nfnl x nnei
        exclude_mask = xp.reshape(exclude_mask, (nf * nloc, nnei))
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        # nfnl x nnei
        nlist = xp.reshape(nlist, (nf * nloc, nnei))
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nfnl x nnei x 4
        dmatrix = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        # nfnl x nnei x 1
        sw = xp.reshape(sw, (nf * nloc, nnei, 1))
        # nfnl x nnei
        nlist_mask = nlist != -1
        # nfnl x nnei x 1
        sw = xp.where(nlist_mask[:, :, None], sw, xp.full_like(sw, 0.0))
        nlist_masked = xp.where(nlist_mask, nlist, xp.zeros_like(nlist))
        # Gather neighbor info using xp_take_along_axis along axis=1.
        # This avoids flat (nf*nall,) indexing that creates Ne(nall, nloc)
        # constraints in torch.export, breaking NoPbc (nall == nloc).
        nlist_2d = xp.reshape(nlist_masked, (nf, nloc * nnei))  # (nf, nloc*nnei)

        # nfnl x nnei x 4
        rr = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        rr = rr * xp.astype(exclude_mask[:, :, None], rr.dtype)
        # nfnl x nnei x 1
        ss = rr[..., 0:1]
        moment_basis = rr
        if self.lmax > 1:
            diff_flat = xp.reshape(diff, (nf * nloc, nnei, 3))
            # Virtual centers have no statistics row. Their empty neighbor
            # lists zero the higher moments independently of the scale.
            center = xp.where(atype >= 0, atype, xp.zeros_like(atype))
            radial_stddev = xp_take_rows(
                self.stddev[..., :1], xp.reshape(center, (-1,))
            )
            moment_basis = build_dpa1_moment_basis(
                rr,
                diff_flat,
                sw,
                radial_stddev,
                nlist_mask,
                self.lmax,
                self.env_protection,
            )
        if self.tebd_input_mode == "concat":
            # Gather the neighbor features before flattening the frame axis.
            index = xp.broadcast_to(
                nlist_2d[:, :, None], (nf, nloc * nnei, self.tebd_dim)
            )
            neighbor = xp_take_along_axis(atype_embd_ext, index, axis=1)
            shape = (nf * nloc, nnei, self.tebd_dim)
            features = [ss, xp.reshape(neighbor, shape)]
            if not self.type_one_side:
                local = xp_take_first_n(atype_embd_ext, 1, nloc)
                center = xp.reshape(local, (nf * nloc, 1, self.tebd_dim))
                features.append(xp.broadcast_to(center, shape))
            gg = self.embeddings[0](xp.concat(features, axis=-1))
        elif self.tebd_input_mode == "strip":
            assert type_embedding is not None
            nei_type = xp_take_along_axis(atype_ext, nlist_2d, axis=1)
            gg = self._strip_embedding(
                ss,
                xp.reshape(atype, (nf * nloc, 1)),
                xp.reshape(nei_type, (nf * nloc, nnei)),
                type_embedding,
                sw,
                compression,
            )
        else:
            raise NotImplementedError

        gg = self.dpa1_attention(
            gg, nlist_mask, input_r=_attention_direction(rr), sw=sw
        )
        # Each moment sums over the neighbor slots of one center.
        gr = xp.sum(gg[:, :, :, None] * moment_basis[:, :, None, :], axis=1)
        g2 = xp.reshape(gg, (nf, nloc, self.nnei, self.filter_neuron[-1]))
        invariant, rotation = self._contract_moments(gr, coord_ext.dtype)
        return (
            xp.reshape(invariant, (nf, nloc, invariant.shape[-1])),
            g2,
            xp.reshape(dmatrix, (nf, nloc, self.nnei, 4))[..., 1:],
            xp.reshape(rotation, (nf, nloc, self.filter_neuron[-1], 3)),
            xp.reshape(sw, (nf, nloc, nnei, 1)),
        )

    def _contract_moments(self, moments: Array, dtype: Any) -> tuple[Array, Array]:
        """Normalize and contract the moments, retaining the degree-one rotation."""
        xp = array_api_compat.array_namespace(moments)
        gr = moments / self.nnei
        gr1 = gr[:, : self.axis_neuron, :]
        if self.lmax > 1:
            degree_weights = build_dpa1_degree_weights(
                self.adam_degree_gain_raw,
                self.lmax,
                gr,
            )
            gr1 = gr1 * degree_weights[None, None, :]
        invariant = xp.sum(gr[:, :, None, :] * gr1[:, None, :, :], axis=3)
        shape = (gr.shape[0], self.neuron[-1] * self.axis_neuron)
        return xp.astype(xp.reshape(invariant, shape), dtype), gr[:, :, 1:4]

    def _full_rows(
        self, graph: NeighborGraph, atype: Array, safe_atype: Array
    ) -> _AttentionRows:
        """Normalize full neighborhoods with the center's first statistics row."""
        graph = apply_pair_exclusion(graph, safe_atype, self.emask)
        nei_type = xp_take_rows(atype, graph.edge_index[0, :])
        dst = graph.edge_index[1, :]
        center = xp_take_rows(safe_atype, dst)
        env, sw = edge_env_mat(
            graph.edge_vec,
            center,
            self.mean[:, 0, :],
            self.stddev[:, 0, :],
            self.rcut,
            self.rcut_smth,
            protection=self.env_protection,
            edge_mask=graph.edge_mask,
            return_sw=True,
        )
        basis = env
        if self.lmax > 1:
            basis = build_dpa1_moment_basis(
                env,
                graph.edge_vec,
                sw,
                xp_take_rows(self.stddev[:, 0, 0:1], center),
                graph.edge_mask,
                self.lmax,
                self.env_protection,
            )
        return _AttentionRows(
            nei_type, dst, env, sw, basis, graph.edge_mask, graph.edge_mask
        )

    def _selected_rows(
        self,
        graph: NeighborGraph,
        atype: Array,
        safe_atype: Array,
        slots: TypeSlots,
    ) -> _AttentionRows:
        """Gather occupied rows and group equal vacancies within each center.

        Missing neighbors have zero geometry before normalization. A descriptor
        exclusion instead erases the normalized row, so its slot stays occupied
        when finding vacancies but contributes neither a key nor a moment.
        """
        xp = array_api_compat.array_namespace(atype)
        edges, slot, count = slots
        if self.exclude_types:
            keep = self.emask.build_edge_exclude_mask(graph.edge_index, safe_atype)
            (retained,) = xp.nonzero(xp_take_rows(keep, edges))
            edges = xp_take_rows(edges, retained)
            slot = xp_take_rows(slot, retained)
        geometry = slot_env_mat(
            graph,
            safe_atype,
            edges,
            slot,
            self.mean,
            self.stddev,
            self.rcut,
            self.rcut_smth,
            self.env_protection,
            precision=self.precision,
        )
        src = xp_take_rows(graph.edge_index[0, :], edges)
        nei_type = xp_take_rows(atype, src)
        dst, env, sw = geometry.dst, geometry.env, geometry.sw
        active = xp.ones_like(dst, dtype=xp.bool)
        basis = env
        if self.lmax > 1:
            index = xp_take_rows(safe_atype, dst) * self.nnei + slot
            radial_std = xp_take_rows(xp.reshape(self.stddev, (-1, 4)), index)[:, :1]
            basis = build_dpa1_moment_basis(
                env,
                geometry.vec,
                sw,
                radial_std,
                active,
                self.lmax,
                self.env_protection,
            )

        extra = vacant_rows(
            count,
            slots.slot,
            safe_atype,
            geometry.vacant(),
        )
        if extra is None:
            return _AttentionRows(nei_type, dst, env, sw, basis, active, None)

        # Vacant slots have zero switch and higher moments, but their four
        # normalized channels can contribute through the type embedding.
        owner, empty, multiplicity, _ = extra
        nei_type = xp.concat((vacant_neighbor_types(graph, atype, owner), nei_type))
        weight = xp.concat((multiplicity, xp.ones_like(dst)))
        dst = xp.concat((owner, dst))
        env = xp.concat((empty, env), axis=0)
        sw = xp.concat((xp.zeros_like(empty[:, :1]), sw), axis=0)
        active = xp.concat((xp.zeros_like(owner, dtype=xp.bool), active))
        if self.lmax > 1:
            higher = xp.zeros(
                (owner.shape[0], basis.shape[1] - 4),
                dtype=basis.dtype,
                device=array_api_compat.device(basis),
            )
            basis = xp.concat((xp.concat((empty, higher), axis=1), basis), axis=0)
        else:
            basis = env
        return _AttentionRows(nei_type, dst, env, sw, basis, active, weight)

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        static_nnei: int | None = None,
        *,
        slots: TypeSlots | None = None,
        compression: AttentionTables | None = None,
    ) -> tuple[Array, Array]:
        """Evaluate the neighbor attention block on a flat node axis.

        Parameters
        ----------
        graph
            Edge geometry with shape (E, 3) and local neighbor and center IDs.
        atype
            Node types with shape (N,).
        type_embedding
            Type table including the padding row.
        static_nnei
            Width of an explicitly padded, center-major graph when present.
        slots
            Ranked neighbors before descriptor exclusions, required for a
            selected graph. RepInit supplies its own cutoff and prefix selection.
        compression
            Precomputed type table and optional radial point evaluator.

        Returns
        -------
        grrg : Array
            Invariants with shape (N, ng * axis_neuron).
        rot_mat : Array
            Equivariant moments with shape (N, ng, 3).
        """
        if self.tebd_input_mode not in ("concat", "strip"):
            raise NotImplementedError(
                f"graph path does not support tebd_input_mode={self.tebd_input_mode!r}"
            )
        if type_embedding is None:
            raise ValueError("type_embedding is required for the graph path")
        xp = array_api_compat.array_namespace(graph.edge_vec)
        n_total = atype.shape[0]
        atype = xp.asarray(atype, device=array_api_compat.device(graph.edge_vec))
        # Statistics and exclusions only contain real types. The embedding
        # table reserves a distinct final row for virtual atoms.
        safe_atype = xp.where(atype >= 0, atype, xp.zeros_like(atype))
        if graph.selection is None:
            rows = self._full_rows(graph, atype, safe_atype)
        else:
            assert slots is not None
            rows = self._selected_rows(graph, atype, safe_atype, slots)

        center_type = xp_take_rows(atype, rows.dst)
        nei_type = rows.nei_type
        ss = rows.env[:, :1]
        if self.tebd_input_mode == "concat":
            # A periodic image and its local owner have the same embedding.
            features = [ss, take_type_embedding(type_embedding, nei_type)]
            if not self.type_one_side:
                features.append(take_type_embedding(type_embedding, center_type))
            gg = self.embeddings[0](xp.concat(features, axis=-1))
        else:
            gg = self._strip_embedding(
                ss, center_type, nei_type, type_embedding, rows.sw, compression
            )
        if self.attn_layer > 0:
            gg = self._graph_attention(
                gg,
                rows,
                n_total,
                static_nnei,
                bounded=graph.selection is not None,
            )
        moments = rows.moments(gg, n_total, bounded=graph.selection is not None)
        return self._contract_moments(moments, graph.edge_vec.dtype)

    def _graph_attention(
        self,
        gg: Array,
        rows: _AttentionRows,
        n_total: int,
        static_nnei: int | None,
        *,
        bounded: bool,
    ) -> Array:
        """Apply all layers to a shared set of ordered query-key pairs.

        A masked query has no pairs, hence zero input to the output projection.
        Its bias, residual and layer normalization still act on the row.
        """
        if bounded:
            pairs = attention_tiles(rows.dst, rows.active, n_total, presorted=True)
        else:
            query, key, valid = center_edge_pairs(
                rows.dst,
                rows.active,
                n_total,
                include_self=True,
                ordered=True,
                static_nnei=static_nnei,
            )
            pairs = _AttentionPairs(query, key, valid, gg.shape[0])

        # Angular factors and switches are shared across attention layers.
        attention_layers = self.dpa1_attention.attention_layers
        angular = None
        if any(layer.attention_layer.dotr for layer in attention_layers):
            direction = _attention_direction(rows.env)
            angular = pairs.dot(direction, direction)

        sw_q = sw_k = vacant_count = None
        if any(layer.attention_layer.smooth for layer in attention_layers):
            sw_q = pairs.query(rows.sw[:, 0])
            sw_k = pairs.key(rows.sw[:, 0])
            if bounded:
                vacant_count = self.nnei - xp_take_rows(pairs.degree, rows.dst)

        mask = _GraphAttentionMask(pairs, sw_q, sw_k, angular, vacant_count)
        return self.dpa1_attention(gg, mask)

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return False

    def serialize(self) -> dict:
        """Serialize the attention block and its learned statistics."""
        data = {
            "@class": "DescriptorBlock",
            "type": "dpa1",
            "@version": 2 if self.lmax != 1 else 1,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "ntypes": self.ntypes,
            "neuron": self.neuron,
            "axis_neuron": self.axis_neuron,
            "tebd_dim": self.tebd_dim,
            "tebd_input_mode": self.tebd_input_mode,
            "set_davg_zero": self.set_davg_zero,
            "attn": self.attn,
            "attn_layer": self.attn_layer,
            "attn_dotr": self.attn_dotr,
            "attn_mask": self.attn_mask,
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "smooth": self.smooth,
            "trainable": self.trainable,
            "type_one_side": self.type_one_side,
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "embeddings": self.embeddings.serialize(),
            "attention_layers": self.dpa1_attention.serialize(),
            "env_mat": self.env_mat.serialize(),
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "@variables": {
                "davg": to_numpy_array(self["davg"]),
                "dstd": to_numpy_array(self["dstd"]),
            },
        }
        if self.lmax != 1:
            data["lmax"] = self.lmax
            data["@variables"]["degree_gain_raw"] = to_numpy_array(
                self.adam_degree_gain_raw
            )
        if self.tebd_input_mode == "strip":
            data.update({"embeddings_strip": self.embeddings_strip.serialize()})
        return data

    def _restore_embeddings(
        self, variables: dict, embeddings: dict, embeddings_strip: dict | None
    ) -> None:
        """Restore input statistics and embeddings for DPA1 or DPA2 RepInit."""
        self["davg"] = variables["davg"]
        self["dstd"] = variables["dstd"]
        if self.lmax > 1:
            degree_gain = np.asarray(
                variables["degree_gain_raw"], dtype=PRECISION_DICT[self.precision]
            )
            set_parameter(
                self, "adam_degree_gain_raw", degree_gain, trainable=self.trainable
            )
        collection = layers(self).NetworkCollection
        self.embeddings = collection.deserialize(embeddings)
        if self.tebd_input_mode == "strip":
            if embeddings_strip is None:
                raise ValueError("Missing type embedding network for strip mode.")
            self.embeddings_strip = collection.deserialize(embeddings_strip)

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptBlockSeAtten":
        """Deserialize a standalone attention block."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        embeddings_strip = data.pop("embeddings_strip", None)
        attention_layers = data.pop("attention_layers")
        data.pop("env_mat")
        data.setdefault("lmax", 1)
        obj = cls(**data)
        obj._restore_embeddings(variables, embeddings, embeddings_strip)
        obj.dpa1_attention = cls._attention_cls.deserialize(attention_layers)
        return obj
