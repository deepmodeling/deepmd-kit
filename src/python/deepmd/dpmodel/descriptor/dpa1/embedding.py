# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gated neighbor attention and stripped embeddings for DPA1 and DPA2 RepInit."""

from collections.abc import (
    Callable,
    Iterator,
)
from functools import (
    partial,
)
from typing import (
    Any,
    NamedTuple,
)

import array_api_compat
import numpy as np
import torch
from torch.nn import (
    ModuleList,
)

from deepmd.dpmodel.compression.records import (
    load_splines,
    spline_variables,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    neighbor_capacity,
    validate_axis_neuron,
)
from deepmd.dpmodel.descriptor.dpa1.attention import (
    AttentionTiles,
    attention_tiles,
)
from deepmd.dpmodel.descriptor.se.embedding import (
    TypeEmbeddingBlock,
    vacant_neighbor_types,
)
from deepmd.dpmodel.descriptor.se.moments import (
    moment_input,
    project_edges,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    harmonic_blocks,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    edge_env_mat,
    edge_geometry,
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.local.edge_pairs import (
    center_edge_pairs,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    apply_pair_exclusion,
)
from deepmd.dpmodel.neighbor.local.selection import (
    TypeSlots,
    vacant_rows,
)
from deepmd.dpmodel.nn.layers.network import (
    LayerNorm,
    NativeLayer,
)
from deepmd.dpmodel.nn.layers.type_embed import (
    remap_atype_to_padding,
    take_type_embedding,
)
from deepmd.dpmodel.nn.state.module import (
    Module,
    set_buffer,
    set_parameter,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.tensors.array_api import (
    Array,
    to_numpy_array,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.tensors.segments import (
    segment_softmax,
    segment_sum,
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
        variables.update(spline_variables(descriptor))
    return {"@variables": variables, "geo_compress": descriptor.geo_compress}


def load_attention_tables(descriptor: Any, compress: dict) -> None:
    """Restore frozen type gates and optional radial tables on the descriptor."""
    variables = compress["@variables"]
    set_buffer(descriptor, "type_embd_data", variables["type_embd_data"])
    descriptor.geo_compress = compress.get("geo_compress", False)
    if descriptor.geo_compress:
        load_splines(descriptor, variables)
    descriptor.compress = True


def attention_tables(
    descriptor: Any, lookup: Callable = tabulate_points
) -> AttentionTables | None:
    """Bind the embedding tables shared by DPA1 and the DPA2 RepInit block."""
    if not descriptor.compress:
        return None
    radial = None
    if descriptor.geo_compress:
        radial = partial(
            lookup,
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
        dst, basis = self.dst, moment_input(self.basis)
        embedding = moment_input(embedding)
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
        return segment_softmax(
            logits,
            self.q,
            self.n_edges,
            mask=self.valid,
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


def masked_softmax(x: Array, axis: int = -1) -> Array:
    """Normalize attention logits, assigning zero weight to fully masked rows."""
    xp = array_api_compat.array_namespace(x)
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
    # Keep the division in the norm's working precision. Its two gradient
    # terms may exceed the half-precision range before they cancel.
    value = moment_input(x)
    norm = safe_for_vector_norm(value, axis=axis, keepdims=True)
    unit = value / xp.where(norm == 0, xp.ones_like(norm), norm)
    return xp.astype(unit, x.dtype, copy=False)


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
    diff, safe_distance = edge_geometry(diff)
    basis_mask = valid_mask[..., None] & (safe_distance > 0)
    denominator = xp.where(
        basis_mask,
        safe_distance + protection,
        xp.ones_like(safe_distance),
    )
    direction = diff / denominator * xp.astype(basis_mask, diff.dtype)
    radial = switch / denominator / radial_stddev * xp.astype(basis_mask, switch.dtype)

    harmonics = harmonic_blocks(direction, lmin=2, lmax=lmax)
    blocks = [
        rr,
        *(xp.astype(radial * block, rr.dtype, copy=False) for block in harmonics),
    ]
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


def _validate_mask(do_mask: bool) -> None:
    if do_mask:
        raise NotImplementedError("DPA1 requires attn_mask=False.")


class GatedAttentionLayer(Module):
    r"""Single-head gated self-attention with an optional angular weight.

    The layer returns the projected output and the attention weights.
    Explicit slots retain a singleton head axis in the weights.
    :class:`NeighborGatedAttentionLayer` applies the residual connection.

    .. math::
        Q,K,V=\operatorname{split}(H W_{\mathrm{in}}),\qquad
        L=\alpha\,\widetilde Q\widetilde K^T,\qquad
        S_{ij}=s_i s_j,

    .. math::

        \overline L_{ij}=(L_{ij}+c)S_{ij}-c,\qquad
        \overline A_{ij}=\operatorname{softmax}_{j}(\overline L_{ij}),
        \qquad A_{ij}=S_{ij}\overline A_{ij},

        O=\operatorname{reshape}((A\odot R)\widetilde V)W_{\mathrm{out}}.

    Biases are omitted. Tildes denote optional per-vector normalization of :math:`Q`,
    :math:`K`, and :math:`V`.  The implementation uses
    :math:`\alpha=(d\,s)^{-1/2}` for ``scaling_factor`` :math:`s`, or the
    configured ``temperature`` value when it is provided.  Cutoff
    smoothing modifies both the logits before softmax and, through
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
        *,
        _projections: tuple[dict, dict] | None = None,
    ) -> None:
        super().__init__()
        if num_heads != 1:
            raise ValueError(f"DPA1 requires num_heads=1, got {num_heads}.")
        _validate_mask(do_mask)
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dotr = dotr
        self.bias = bias
        self.smooth = smooth
        self.scaling_factor = scaling_factor
        self.temperature = temperature
        self.precision = precision
        if hidden_dim <= 0:
            raise ValueError(f"Expected positive attention width, got {hidden_dim}.")
        if temperature is None:
            if not np.isfinite(scaling_factor) or scaling_factor <= 0:
                raise ValueError(
                    f"Expected positive finite scaling_factor, got {scaling_factor}."
                )
        elif not np.isfinite(temperature):
            raise ValueError(f"Expected finite temperature, got {temperature}.")
        self.scaling = (
            (self.hidden_dim * scaling_factor) ** -0.5
            if temperature is None
            else temperature
        )
        self.normalize = normalize
        if _projections is not None:
            self.in_proj = NativeLayer.deserialize(_projections[0])
            self.out_proj = NativeLayer.deserialize(_projections[1])
            return
        self.in_proj = NativeLayer(
            embed_dim,
            hidden_dim * 3,
            bias=bias,
            use_timestep=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.out_proj = NativeLayer(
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
        width = self.hidden_dim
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
        # Explicit attention weights have shape (nf * nloc, 1, nnei, nnei).
        shape = (-1, 1, self.nnei, self.hidden_dim)
        q = xp.reshape(q, shape)
        k = xp.reshape(k, shape)
        v = xp.reshape(v, shape)
        attn_weights = q @ xp.matrix_transpose(k)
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
        attn_weights = masked_softmax(attn_weights, axis=-1)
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
        output = xp.reshape(attn_weights @ v, (-1, self.nnei, self.hidden_dim))
        return self.out_proj(output), attn_weights

    def _options(self) -> dict:
        """Return the attention settings repeated in enclosing records."""
        return {
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dotr": self.dotr,
            "do_mask": False,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "precision": self.precision,
        }

    def serialize(self) -> dict:
        return {
            **self._options(),
            "num_heads": 1,
            "bias": self.bias,
            "smooth": self.smooth,
            "in_proj": self.in_proj.serialize(),
            "out_proj": self.out_proj.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "GatedAttentionLayer":
        data = data.copy()
        in_proj = data.pop("in_proj")
        out_proj = data.pop("out_proj")
        return cls(**data, _projections=(in_proj, out_proj))


class NeighborGatedAttentionLayer(Module):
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
        *,
        _layers: tuple[dict, dict] | None = None,
    ) -> None:
        super().__init__()
        _validate_mask(do_mask)
        if _layers is not None:
            self.attention_layer = GatedAttentionLayer.deserialize(_layers[0])
            self.attn_layer_norm = LayerNorm.deserialize(_layers[1])
            return
        self.attention_layer = GatedAttentionLayer(
            nnei,
            embed_dim,
            hidden_dim,
            dotr=dotr,
            scaling_factor=scaling_factor,
            normalize=normalize,
            temperature=temperature,
            smooth=smooth,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.attn_layer_norm = LayerNorm(
            embed_dim,
            eps=ln_eps,
            trainable=trainable_ln,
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
        delta, _ = self.attention_layer(x, nei_mask, input_r=input_r, sw=sw)
        return self.attn_layer_norm(x + delta)

    def _options(self) -> dict:
        return {
            **self.attention_layer._options(),
            "trainable_ln": self.attn_layer_norm.trainable,
            "ln_eps": self.attn_layer_norm.eps,
        }

    def serialize(self) -> dict:
        return {
            **self._options(),
            "attention_layer": self.attention_layer.serialize(),
            "attn_layer_norm": self.attn_layer_norm.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttentionLayer":
        data = data.copy()
        children = (data.pop("attention_layer"), data.pop("attn_layer_norm"))
        return cls(**data, _layers=children)


class NeighborGatedAttention(Module):
    """Apply the residual attention layers in order."""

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
        *,
        _layers: list[dict] | None = None,
    ) -> None:
        super().__init__()
        _validate_mask(do_mask)
        if layer_num < 0:
            raise ValueError(f"Expected nonnegative attention depth, got {layer_num}.")
        if _layers is not None and len(_layers) != layer_num:
            raise ValueError(
                f"Expected {layer_num} attention layers, got {len(_layers)}."
            )
        options = {
            "nnei": nnei,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "dotr": dotr,
            "scaling_factor": scaling_factor,
            "normalize": normalize,
            "temperature": temperature,
            "trainable_ln": trainable_ln,
            "ln_eps": ln_eps,
            "precision": precision,
        }
        if _layers is None:
            children = [
                NeighborGatedAttentionLayer(
                    **options,
                    smooth=smooth,
                    seed=child_seed(seed, i),
                    trainable=trainable,
                )
                for i in range(layer_num)
            ]
        else:
            children = [
                NeighborGatedAttentionLayer.deserialize(layer) for layer in _layers
            ]
        self.attention_layers = ModuleList(children)
        if not children:
            self._empty_options = {**options, "do_mask": False}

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

    def serialize(self) -> dict:
        """Write the common settings and each layer's individual weights."""
        children = self.attention_layers
        options = children[0]._options() if children else self._empty_options
        return {
            "@class": "NeighborGatedAttention",
            "@version": 1,
            "layer_num": len(children),
            **options,
            "attention_layers": [layer.serialize() for layer in children],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttention":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        return cls(_layers=data.pop("attention_layers"), **data)


class DescrptBlockSeAtten(TypeEmbeddingBlock):
    r"""Construct type-conditioned radial embeddings, attention and local moments.

    The same contraction serves DPA1 and DPA2 RepInit. See
    :class:`~deepmd.dpmodel.descriptor.dpa1.descriptor.DescrptDPA1` for the invariant
    features and :func:`build_dpa1_moment_basis` for their angular basis.

    Parameters
    ----------
    rcut : float
        The cut-off radius.
    rcut_smth : float
        Where to start smoothing.
    sel : list[int] or int
        One limit shared by all atom types, equal to the sum for a list.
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
        Only False is supported. Valid neighbors include their own key.
    exclude_types : list[tuple[int, int]], optional
        Type pairs excluded from the attention neighborhood.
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
        super().__init__()
        _validate_mask(attn_mask)
        validate_axis_neuron(axis_neuron, neuron[-1], "neuron[-1]")
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        if isinstance(sel, int):
            sel = [sel]
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self.ntypes = ntypes
        self.neuron = neuron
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
        type_width = self.tebd_dim if self.type_one_side else self.tebd_dim * 2
        self._init_environment(exclude_types, type_width, seed, self.trainable)
        self.dpa1_attention = NeighborGatedAttention(
            self.attn_layer,
            self.nnei,
            self.neuron[-1],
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

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.neuron[-1] * self.axis_neuron

    def tabulates_radial_embedding(self) -> bool:
        """Only a stack without attention permits the radial spline table."""
        return self.attn_layer == 0

    def validate_compression(self, *, check_exclusions: bool) -> None:
        """Check the stripped embedding and any limits on excluded type pairs.

        Portable DPA1 and RepInit validate the configured exclusion list.
        The tensor DPA1 evaluator applies exclusions directly to the rows
        and can tabulate even when all real pairs are masked.
        """
        if self.tebd_input_mode != "strip":
            raise NotImplementedError(
                "Type embedding compression only works in strip mode"
            )
        if self.resnet_dt:
            raise NotImplementedError("Model compression requires resnet_dt=False.")

        if not check_exclusions:
            return
        exclusions = self.exclude_types
        for pair in exclusions:
            if any(t not in range(self.ntypes) for t in pair):
                raise RuntimeError(
                    f"Excluded pair {pair} must use type indices in [0, {self.ntypes})."
                )
        if self.emask.excluded_pair_count == self.ntypes**2:
            raise NotImplementedError(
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
            radial = xp.reshape(values, (*ss.shape[:-1], self.neuron[-1]))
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
        keep = xp.astype(self.emask(nlist, atype_ext), xp.bool)
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
            keep=keep if self.emask.excluded_pair_count else None,
        )
        nf, nloc, nnei, _ = dmatrix.shape
        atype = xp_take_first_n(atype_ext, 1, nloc)
        valid = keep & (nlist != -1)
        neighbor = self._slot_type_inputs(nlist, valid, atype_ext, atype_embd_ext)
        nlist_mask = xp.reshape(valid, (nf * nloc, nnei))
        sw = xp.where(valid[..., None], sw, xp.zeros_like(sw))
        sw = xp.reshape(sw, (nf * nloc, nnei, 1))

        # Preserve the unmasked matrix for the returned directional channels.
        dmatrix = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        keep_mask = xp.reshape(keep, (nf * nloc, nnei, 1))
        rr = dmatrix * xp.astype(keep_mask, dmatrix.dtype)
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
            features = [ss, neighbor]
            if not self.type_one_side:
                local = xp_take_first_n(atype_embd_ext, 1, nloc)
                center = xp.reshape(local, (nf * nloc, 1, self.tebd_dim))
                features.append(xp.broadcast_to(center, neighbor.shape))
            gg = self.embeddings[0](xp.concat(features, axis=-1))
        else:
            assert type_embedding is not None
            gg = self._strip_embedding(
                ss,
                xp.reshape(atype, (nf * nloc, 1)),
                neighbor,
                type_embedding,
                sw,
                compression,
            )

        direction = (
            _attention_direction(rr) if self.attn_layer and self.attn_dotr else None
        )
        gg = self.dpa1_attention(gg, nlist_mask, input_r=direction, sw=sw)
        # Each moment sums over the neighbor slots of one center.
        gr = xp.matmul(
            xp.matrix_transpose(moment_input(gg)), moment_input(moment_basis)
        )
        g2 = xp.reshape(gg, (nf, nloc, self.nnei, self.neuron[-1]))
        invariant, rotation = self._contract_moments(gr, coord_ext.dtype)
        return (
            xp.reshape(invariant, (nf, nloc, invariant.shape[-1])),
            g2,
            xp.reshape(dmatrix, (nf, nloc, self.nnei, 4))[..., 1:],
            xp.reshape(rotation, (nf, nloc, self.neuron[-1], 3)),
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
        invariant = xp.matmul(gr, xp.matrix_transpose(gr1))
        shape = (gr.shape[0], self.neuron[-1] * self.axis_neuron)
        return (
            xp.astype(xp.reshape(invariant, shape), dtype, copy=False),
            xp.astype(gr[:, :, 1:4], dtype, copy=False),
        )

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
        if self.emask.excluded_pair_count:
            keep = self.emask.edge_keep_mask(graph.edge_index, safe_atype)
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
        vacant = vacant_neighbor_types(graph, atype, owner)
        nei_type = xp.concat((vacant, nei_type))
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
                bounded=graph.selection is not None,
            )
        moments = rows.moments(gg, n_total, bounded=graph.selection is not None)
        return self._contract_moments(moments, graph.edge_vec.dtype)

    def _graph_attention(
        self,
        gg: Array,
        rows: _AttentionRows,
        n_total: int,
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

    def structure_signature(self) -> dict:
        """Add the angular projection and attention operations to the embedding."""
        return {
            **super().structure_signature(),
            "axis_neuron": self.axis_neuron,
            "attn": self.attn,
            "attn_layer": self.attn_layer,
            "attn_dotr": self.attn_dotr,
            "attn_mask": False,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "trainable": self.trainable,
            "type_one_side": self.type_one_side,
            **({"lmax": self.lmax} if self.lmax != 1 else {}),
        }

    def serialize(self) -> dict:
        """Serialize the attention block and its learned statistics."""
        data = {
            "@class": "DescriptorBlock",
            "type": "dpa1",
            "@version": 2 if self.lmax != 1 else 1,
            **self.structure_signature(),
            "attention_layers": self.dpa1_attention.serialize(),
            "env_mat": self.env_mat.serialize(),
            **self.embedding_variables(),
        }
        if self.lmax != 1:
            data["@variables"]["degree_gain_raw"] = to_numpy_array(
                self.adam_degree_gain_raw
            )
        return data

    @classmethod
    def pop_state(cls, data: dict) -> tuple[tuple[dict, dict, dict | None], dict]:
        """Extract the inline state shared by block and descriptor records."""
        return cls.pop_embedding_variables(data), data.pop("attention_layers")

    def restore_state(
        self, embeddings: tuple[dict, dict, dict | None], attention: dict
    ) -> None:
        """Restore block weights and the ordered stack of attention layers."""
        self._restore_embeddings(*embeddings)
        if self.attn_layer != attention["layer_num"]:
            raise ValueError(
                f"Expected {self.attn_layer} attention layers, got {attention['layer_num']}."
            )
        self.dpa1_attention = NeighborGatedAttention.deserialize(attention)

    def _restore_embeddings(
        self, variables: dict, embeddings: dict, embeddings_strip: dict | None
    ) -> None:
        """Restore input statistics and embeddings for DPA1 or DPA2 RepInit."""
        super()._restore_embeddings(variables, embeddings, embeddings_strip)
        if self.lmax > 1:
            degree_gain = np.asarray(
                variables["degree_gain_raw"], dtype=PRECISION_DICT[self.precision]
            )
            set_parameter(
                self, "adam_degree_gain_raw", degree_gain, trainable=self.trainable
            )

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptBlockSeAtten":
        """Deserialize a standalone attention block."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        data.pop("type")
        state = cls.pop_state(data)
        obj = cls(**data)
        obj.restore_state(*state)
        return obj

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Optimize the scale of each higher angular degree with Adam."""
        if self.adam_degree_gain_raw is not None:
            yield self.adam_degree_gain_raw, "adam"
