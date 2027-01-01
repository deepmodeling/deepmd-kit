# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 transformer encoder for the Python Array API.

The maths follows Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit
90f52c4 and the Uni-Core modules it builds on
(https://github.com/dptech-corp/Uni-Core) at commit ace6fae, both MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

Parts of Uni-Core derive in turn from fairseq (Copyright (c) Facebook, Inc. and
its affiliates, MIT licensed).

The components follow these source modules.

- ``unicore/modules/multihead_attention.py`` for :class:`SelfMultiheadAttention`
- ``unicore/modules/transformer_encoder_layer.py`` for :class:`TransformerEncoderLayer`
- ``unimol/models/transformer_encoder_with_pair.py`` for
  :class:`TransformerEncoderWithPair`
- ``unimol/models/unimol.py`` for :class:`GaussianLayer` and :class:`NonLinearHead`

The Gaussian basis uses a truncated value of pi and the norm regularizers
use float32 arithmetic to reproduce the released checkpoints.
"""

import math
from typing import (
    ClassVar,
    Self,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    NativeOP,
    xp_matmul,
    xp_softmax,
)
from deepmd.dpmodel.binding import (
    module_list,
)
from deepmd.dpmodel.nn import (
    layers,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)

UNIMOL_PI = 3.14159


def _inference_dropout(x: Array, p: float, training: bool) -> Array:
    """Keep inference deterministic and reject a missing training operation."""
    if training and p > 0.0:
        raise NotImplementedError("Training with dropout requires the PyTorch model.")
    return x


def norm_loss(x: Array, eps: float = 1e-10, tolerance: float = 1.0) -> Array:
    """Apply a float32 hinge penalty to the norm's deviation from sqrt(dim)."""
    xp = array_api_compat.array_namespace(x)
    x = xp.astype(x, xp.float32)
    max_norm = x.shape[-1] ** 0.5
    norm = xp.sqrt(xp.sum(x**2, axis=-1) + eps)
    error = xp.abs(norm - max_norm) - tolerance
    return xp.where(error > 0, error, xp.zeros_like(error))


def masked_mean(
    mask: Array, value: Array, axis: int | tuple[int, ...] = -1, eps: float = 1e-10
) -> Array:
    """Average over the selected token or pair axes within each frame.

    An all-padding frame contributes zero through the denominator offset.
    """
    xp = array_api_compat.array_namespace(value)
    mask = xp.astype(mask, value.dtype)
    num = xp.sum(mask * value, axis=axis)
    den = eps + xp.sum(mask, axis=axis)
    return num / den


class _LayerGroup(NativeOP):
    """Read and write named projections in checkpoint order.

    The constructor supplies the scalar configuration in both paths. A
    record supplies each child directly, including its own precision,
    activation and training policy, independently of the parent defaults.
    """

    _layer_names: ClassVar[tuple[str, ...]]

    def _serialize_layers(self) -> dict[str, dict]:
        return {name: getattr(self, name).serialize() for name in self._layer_names}

    def _restore_layers(self, records: dict[str, dict], **layer_types: type) -> None:
        """Load affine projections and any explicitly named non-affine layers."""
        projection = layers(self).NativeLayer
        for name in self._layer_names:
            layer = layer_types.get(name, projection)
            setattr(self, name, layer.deserialize(records[name]))

    @classmethod
    def deserialize(cls, data: dict) -> Self:
        config = data.copy()
        records = {name: config.pop(name) for name in cls._layer_names}
        return cls(**config, _layer_records=records)


class NonLinearHead(_LayerGroup):
    """Two affine projections with an activation between them."""

    _layer_names = ("linear1", "linear2")

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        activation_function: str = "gelu_erf",
        hidden: int | None = None,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        hidden = hidden or input_dim
        self.input_dim = input_dim
        self.out_dim = out_dim
        self.activation_function = activation_function
        self.hidden = hidden
        self.precision = precision
        if _layer_records is not None:
            self._restore_layers(_layer_records)
            return
        self.linear1 = layers(self).NativeLayer(
            input_dim,
            hidden,
            activation_function=activation_function,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.linear2 = layers(self).NativeLayer(
            hidden,
            out_dim,
            activation_function=None,
            precision=precision,
            seed=child_seed(seed, 1),
        )

    def call(self, x: Array) -> Array:
        return self.linear2(self.linear1(x))

    def serialize(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "out_dim": self.out_dim,
            "hidden": self.hidden,
            "activation_function": self.activation_function,
            "precision": self.precision,
            **self._serialize_layers(),
        }


class GaussianLayer(_LayerGroup):
    """Gaussian radial basis with an affine distance transform per pair type.

    All pair types share the means and standard deviations. Each ordered
    element pair has its own scalar multiplier and bias.
    """

    _layer_names = ("means", "stds", "mul", "bias")

    def __init__(
        self,
        k: int = 128,
        edge_types: int = 1024,
        single_precision_basis: bool = True,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.k = k
        self.edge_types = edge_types
        self.single_precision_basis = single_precision_basis
        self.precision = precision
        if _layer_records is not None:
            self._restore_layers(_layer_records)
            return
        # Independent seeds keep tables with the same shape distinct.
        self.means = layers(self).NativeLayer(
            1, k, bias=False, precision=precision, seed=child_seed(seed, 0)
        )
        self.stds = layers(self).NativeLayer(
            1, k, bias=False, precision=precision, seed=child_seed(seed, 1)
        )
        self.mul = layers(self).NativeLayer(
            edge_types, 1, bias=False, precision=precision, seed=child_seed(seed, 2)
        )
        self.bias = layers(self).NativeLayer(
            edge_types, 1, bias=False, precision=precision, seed=child_seed(seed, 3)
        )

    def call(self, dist: Array, edge_type: Array) -> Array:
        """Expand ``dist`` (nf x nt x nt) into ``k`` Gaussians per atom pair."""
        xp = array_api_compat.array_namespace(dist)
        flat = xp.reshape(edge_type, (-1,))
        # Index both parameter tables directly to preserve their gradients.
        mul = xp.reshape(xp.take(self.mul.w, flat, axis=0), (*edge_type.shape, 1))
        bias = xp.reshape(xp.take(self.bias.w, flat, axis=0), (*edge_type.shape, 1))
        mul = xp.astype(mul, dist.dtype)
        bias = xp.astype(bias, dist.dtype)
        x = mul * dist[..., None] + bias
        # Expand before casting so distance gradients accumulate in the input dtype.
        x = xp.broadcast_to(x, (*dist.shape, self.k))
        work = xp.float32 if self.single_precision_basis else x.dtype
        x = xp.astype(x, work, copy=False)
        mean = xp.astype(xp.reshape(self.means.w, (-1,)), work)
        std = xp.abs(xp.astype(xp.reshape(self.stds.w, (-1,)), work)) + 1e-5
        a = (2 * UNIMOL_PI) ** 0.5
        out = xp.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)
        return xp.astype(out, dist.dtype, copy=False)

    def serialize(self) -> dict:
        """Serialize the basis."""
        return {
            "k": self.k,
            "edge_types": self.edge_types,
            "single_precision_basis": self.single_precision_basis,
            "precision": self.precision,
            **self._serialize_layers(),
        }


class SelfMultiheadAttention(_LayerGroup):
    """Self-attention with a fused QKV projection and an additive pair bias.

    The Uni-Mol encoder uses biased projections and divides queries by the
    square root of the head dimension. Standalone layers can change the
    projection biases and query scaling. Each projection stores its bias.
    A missing query scale denotes the standard head-dimension scaling.
    """

    _layer_names = ("in_proj", "out_proj")
    _apply_dropout = staticmethod(_inference_dropout)

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
        scaling_factor: float = 1.0,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        if num_heads <= 0 or embed_dim <= 0 or embed_dim % num_heads:
            raise ValueError(
                f"Expected a positive embed_dim divisible by num_heads, got {embed_dim} and {num_heads}."
            )
        if not math.isfinite(scaling_factor) or scaling_factor <= 0:
            raise ValueError(
                f"Expected positive finite scaling_factor, got {scaling_factor}."
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.scaling_factor = scaling_factor
        self.scaling = (self.head_dim * self.scaling_factor) ** -0.5
        self.precision = precision
        if _layer_records is not None:
            self._restore_layers(_layer_records)
            return
        self.in_proj = layers(self).NativeLayer(
            embed_dim,
            embed_dim * 3,
            bias=bias,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.out_proj = layers(self).NativeLayer(
            embed_dim,
            embed_dim,
            bias=bias,
            precision=precision,
            seed=child_seed(seed, 1),
        )

    def call(
        self, query: Array, attn_bias: Array, training: bool = False
    ) -> tuple[Array, Array]:
        """Return the attended values and the biased pre-softmax logits.

        Parameters
        ----------
        query
            nf x nt x embed_dim.
        attn_bias
            (nf * num_heads) x nt x nt, already carrying ``-inf`` on padded keys.

        Returns
        -------
        tuple
            ``(output, attn_weights)``, shaped nf x nt x embed_dim and
            (nf * num_heads) x nt x nt.
        """
        xp = array_api_compat.array_namespace(query)
        nf, nt, _ = query.shape
        qkv = self.in_proj(query)
        q, k, v = (
            qkv[..., i * self.embed_dim : (i + 1) * self.embed_dim] for i in range(3)
        )

        def split_heads(t: Array) -> Array:
            t = xp.reshape(t, (nf, nt, self.num_heads, self.head_dim))
            t = xp.permute_dims(t, (0, 2, 1, 3))
            return xp.reshape(t, (nf * self.num_heads, nt, self.head_dim))

        q = xp.astype(split_heads(q) * self.scaling, q.dtype, copy=False)
        k = split_heads(k)
        v = split_heads(v)

        attn_weights = xp_matmul(q, xp.permute_dims(k, (0, 2, 1)))
        # The biased logits become the next layer's pair bias. BOS remains
        # visible to every query, so no softmax row is fully masked.
        attn_weights = attn_weights + attn_bias
        attn = self._apply_dropout(xp_softmax(attn_weights), self.dropout, training)
        o = xp_matmul(attn, v)
        o = xp.reshape(o, (nf, self.num_heads, nt, self.head_dim))
        o = xp.permute_dims(o, (0, 2, 1, 3))
        o = xp.reshape(o, (nf, nt, self.embed_dim))
        return self.out_proj(o), attn_weights

    def serialize(self) -> dict:
        return {
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            **(
                {"scaling_factor": self.scaling_factor}
                if self.scaling_factor != 1
                else {}
            ),
            "precision": self.precision,
            **self._serialize_layers(),
        }


class TransformerEncoderLayer(_LayerGroup):
    """Pre-layer-norm transformer block that also returns attention logits."""

    _layer_names = (
        "self_attn",
        "self_attn_layer_norm",
        "fc1",
        "fc2",
        "final_layer_norm",
    )
    _apply_dropout = staticmethod(_inference_dropout)
    _attention_cls = SelfMultiheadAttention

    def __init__(
        self,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        activation_function: str = "gelu_erf",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.ffn_embed_dim = ffn_embed_dim
        self.attention_heads = attention_heads
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.activation_function = activation_function
        self.precision = precision
        if _layer_records is not None:
            self._restore_layers(
                _layer_records,
                self_attn=self._attention_cls,
                self_attn_layer_norm=layers(self).LayerNorm,
                final_layer_norm=layers(self).LayerNorm,
            )
            if (
                self.self_attn.embed_dim != embed_dim
                or self.self_attn.num_heads != attention_heads
                or self.self_attn_layer_norm.dim_in() != embed_dim
                or self.final_layer_norm.dim_in() != embed_dim
            ):
                raise ValueError(
                    f"Expected attention and layer norms with width {embed_dim} "
                    f"and {attention_heads} attention heads."
                )
            return
        self.self_attn = self._attention_cls(
            embed_dim,
            attention_heads,
            dropout=attention_dropout,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.self_attn_layer_norm = layers(self).LayerNorm(
            embed_dim, precision=precision, seed=child_seed(seed, 1)
        )
        self.fc1 = layers(self).NativeLayer(
            embed_dim,
            ffn_embed_dim,
            activation_function=activation_function,
            precision=precision,
            seed=child_seed(seed, 2),
        )
        self.fc2 = layers(self).NativeLayer(
            ffn_embed_dim,
            embed_dim,
            activation_function=None,
            precision=precision,
            seed=child_seed(seed, 3),
        )
        self.final_layer_norm = layers(self).LayerNorm(
            embed_dim, precision=precision, seed=child_seed(seed, 4)
        )

    def call(
        self, x: Array, attn_bias: Array, training: bool = False
    ) -> tuple[Array, Array]:
        residual = x
        x = self.self_attn_layer_norm(x)
        x, attn_weights = self.self_attn(x, attn_bias=attn_bias, training=training)
        x = self._apply_dropout(x, self.dropout, training)
        x = residual + x

        residual = x
        x = self.final_layer_norm(x)
        # The first projection includes the activation.
        x = self._apply_dropout(self.fc1(x), self.activation_dropout, training)
        x = self._apply_dropout(self.fc2(x), self.dropout, training)
        x = residual + x
        return x, attn_weights

    def serialize(self) -> dict:
        return {
            "embed_dim": self.embed_dim,
            "ffn_embed_dim": self.ffn_embed_dim,
            "attention_heads": self.attention_heads,
            "dropout": self.dropout,
            "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout,
            "activation_function": self.activation_function,
            "precision": self.precision,
            **self._serialize_layers(),
        }


class TransformerEncoderWithPair(NativeOP):
    """Stack of pre-layer-norm blocks with a running pair representation.

    Each block's pre-softmax logits bias the next block. The pair update is
    the difference between the accumulated logits and the initial pair bias.
    Sequence length comes from the embeddings. The standalone record retains
    ``max_seq_len`` as metadata for the descriptor's nominal cutoff.
    """

    _apply_dropout = staticmethod(_inference_dropout)
    _block_cls = TransformerEncoderLayer

    def __init__(
        self,
        encoder_layers: int = 6,
        embed_dim: int = 768,
        ffn_embed_dim: int = 3072,
        attention_heads: int = 8,
        emb_dropout: float = 0.1,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        max_seq_len: int = 256,
        activation_function: str = "gelu_erf",
        no_final_head_layer_norm: bool = False,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.encoder_layers = encoder_layers
        self.embed_dim = embed_dim
        self.ffn_embed_dim = ffn_embed_dim
        self.attention_heads = attention_heads
        self.emb_dropout = emb_dropout
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.max_seq_len = max_seq_len
        self.activation_function = activation_function
        self.no_final_head_layer_norm = no_final_head_layer_norm
        self.precision = precision
        if _layer_records is not None:
            norm = layers(self).LayerNorm
            self.emb_layer_norm = norm.deserialize(_layer_records["emb_layer_norm"])
            self.final_layer_norm = norm.deserialize(_layer_records["final_layer_norm"])
            head_norm = _layer_records["final_head_layer_norm"]
            self.final_head_layer_norm = (
                None if head_norm is None else norm.deserialize(head_norm)
            )
            if (
                self.emb_layer_norm.dim_in() != embed_dim
                or self.final_layer_norm.dim_in() != embed_dim
            ):
                raise ValueError(
                    f"Expected encoder layer norms with width {embed_dim}."
                )
            if (head_norm is None) != no_final_head_layer_norm:
                raise ValueError(
                    "The stored head normalization conflicts with no_final_head_layer_norm."
                )
            if (
                self.final_head_layer_norm is not None
                and self.final_head_layer_norm.dim_in() != attention_heads
            ):
                raise ValueError(
                    f"Expected head normalization with width {attention_heads}."
                )
            blocks = _layer_records["layers"]
            if len(blocks) != encoder_layers:
                raise ValueError(
                    f"Expected {encoder_layers} encoder layers, got {len(blocks)}."
                )
            self.layers = module_list(
                self, [self._block_cls.deserialize(block) for block in blocks]
            )
            for block in self.layers:
                if (
                    block.embed_dim != embed_dim
                    or block.attention_heads != attention_heads
                ):
                    raise ValueError(
                        f"Expected blocks with width {embed_dim} and "
                        f"{attention_heads} attention heads."
                    )
            return
        self.emb_layer_norm = layers(self).LayerNorm(
            embed_dim, precision=precision, seed=child_seed(seed, 0)
        )
        self.final_layer_norm = layers(self).LayerNorm(
            embed_dim, precision=precision, seed=child_seed(seed, 1)
        )
        self.final_head_layer_norm = (
            None
            if no_final_head_layer_norm
            else layers(self).LayerNorm(
                attention_heads, precision=precision, seed=child_seed(seed, 2)
            )
        )
        blocks = [
            self._block_cls(
                embed_dim=embed_dim,
                ffn_embed_dim=ffn_embed_dim,
                attention_heads=attention_heads,
                dropout=dropout,
                attention_dropout=attention_dropout,
                activation_dropout=activation_dropout,
                activation_function=activation_function,
                precision=precision,
                # Independent seeds distinguish equally shaped blocks.
                seed=child_seed(seed, 3 + index),
            )
            for index in range(encoder_layers)
        ]
        self.layers = module_list(self, blocks)

    @property
    def active_dropout_options(self) -> set[str]:
        """Return the input options that enable dropout in the training forward."""
        options = set()
        if self.emb_dropout > 0:
            options.add("emb_dropout")
        for layer in self.layers:
            if layer.dropout > 0:
                options.add("dropout")
            if layer.self_attn.dropout > 0:
                options.add("attention_dropout")
            if layer.activation_dropout > 0:
                options.add("activation_dropout")
        return options

    def call(
        self,
        emb: Array,
        attn_mask: Array,
        padding_mask: Array,
        training: bool = False,
        *,
        return_pairs: bool = True,
    ) -> Array | tuple[Array, Array, Array, Array, Array]:
        """Run the stack.

        Parameters
        ----------
        emb
            nf x nt x embed_dim token embedding.
        attn_mask
            (nf * heads) x nt x nt bias from the Gaussian basis.
        padding_mask
            nf x nt, 1 on padded positions.
        return_pairs
            Compute the pair updates and norm penalties used in pretraining.

        Returns
        -------
        Array or tuple
            Normalized tokens ``x`` or, with pretraining outputs,
            ``(x, pair_rep, delta_pair_rep, x_norm, delta_pair_rep_norm)``.
            Each norm penalty has shape (nf,) until the loss selects frames.
        """
        xp = array_api_compat.array_namespace(emb)
        nf, nt = emb.shape[0], emb.shape[1]
        x = self._apply_dropout(self.emb_layer_norm(emb), self.emb_dropout, training)
        pad = xp.astype(padding_mask, x.dtype)
        x = x * (1 - pad[..., None])

        # Padded keys receive zero attention probability in every block.
        neg_inf = xp.asarray(float("-inf"), dtype=attn_mask.dtype)
        key_pad = xp.astype(padding_mask, xp.bool)[:, None, None, :]
        attn_mask = xp.reshape(attn_mask, (nf, -1, nt, nt))
        attn_mask = xp.where(key_pad, neg_inf, attn_mask)
        if return_pairs:
            input_attn_mask = attn_mask
        attn_mask = xp.reshape(attn_mask, (-1, nt, nt))

        for layer in self.layers:
            x, attn_mask = layer(x, attn_bias=attn_mask, training=training)

        normalized = self.final_layer_norm(x)
        if not return_pairs:
            return normalized

        token_mask = 1.0 - pad
        x_norm = masked_mean(token_mask, norm_loss(x))

        # The pair update uses the masked input bias. Zero padded keys in
        # both operands before subtraction to avoid -inf - (-inf).
        out_pair = xp.reshape(attn_mask, (nf, -1, nt, nt))
        zero = xp.zeros_like(out_pair)
        delta_pair_repr = xp.where(key_pad, zero, out_pair) - xp.where(
            key_pad, zero, input_attn_mask
        )
        pair_rep = xp.permute_dims(out_pair, (0, 2, 3, 1))
        delta_pair_repr = xp.permute_dims(delta_pair_repr, (0, 2, 3, 1))

        pair_mask = token_mask[..., None] * token_mask[..., None, :]
        delta_pair_repr_norm = masked_mean(
            pair_mask, norm_loss(delta_pair_repr), axis=(-1, -2)
        )

        if self.final_head_layer_norm is not None:
            delta_pair_repr = self.final_head_layer_norm(delta_pair_repr)

        return normalized, pair_rep, delta_pair_repr, x_norm, delta_pair_repr_norm

    def serialize(self) -> dict:
        return {
            "encoder_layers": self.encoder_layers,
            "embed_dim": self.embed_dim,
            "ffn_embed_dim": self.ffn_embed_dim,
            "attention_heads": self.attention_heads,
            "emb_dropout": self.emb_dropout,
            "dropout": self.dropout,
            "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout,
            "max_seq_len": self.max_seq_len,
            "activation_function": self.activation_function,
            "no_final_head_layer_norm": self.no_final_head_layer_norm,
            "precision": self.precision,
            "emb_layer_norm": self.emb_layer_norm.serialize(),
            "final_layer_norm": self.final_layer_norm.serialize(),
            "final_head_layer_norm": None
            if self.final_head_layer_norm is None
            else self.final_head_layer_norm.serialize(),
            "layers": [layer.serialize() for layer in self.layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "TransformerEncoderWithPair":
        config = data.copy()
        names = (
            "emb_layer_norm",
            "final_layer_norm",
            "final_head_layer_norm",
            "layers",
        )
        records = {name: config.pop(name) for name in names}
        return cls(**config, _layer_records=records)
