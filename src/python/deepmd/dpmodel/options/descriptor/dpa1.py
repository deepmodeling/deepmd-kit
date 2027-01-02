# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 attention descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_FIELD_ALIASES,
)
from deepmd.dpmodel.options.layers import (
    embedding,
    environment,
)
from deepmd.dpmodel.options.layers.embedding import (
    _axis_neuron,
    _embedding,
    _network,
)

_ATTENTION_MEAN = (
    environment.SET_DAVG_ZERO
    + " For a continuous full-neighborhood cutoff, set this to true and "
    "``attn_layer`` to zero."
)


def _attention(kind: str) -> list[Argument]:
    return [
        *_embedding(mixed_types=True),
        _axis_neuron(kind),
        Argument(
            "lmax",
            int,
            optional=True,
            doc="Maximum angular degree of the aggregated moments, from 1 through 4.",
        ),
        *_network(),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=embedding.TYPE_ONE_SIDE,
        ),
        embedding.precision(),
        *embedding.initialization(),
        *environment.environment(),
        Argument(
            "attn",
            int,
            optional=True,
            default=128,
            doc="Hidden width of each attention layer.",
        ),
        Argument(
            "attn_layer",
            int,
            optional=True,
            default=2,
            doc=(
                "Number of attention layers. In strip mode, compression tabulates "
                "the type embedding for any layer count and the radial embedding "
                "only when ``attn_layer`` is zero."
            ),
        ),
        Argument(
            "attn_dotr",
            bool,
            optional=True,
            default=True,
            doc="Weight attention by the cosine of the bond angle.",
        ),
        Argument(
            "attn_mask",
            bool,
            optional=True,
            default=False,
            doc="Must be false. Masking the attention diagonal is unsupported.",
        ),
    ]


def _attention_embedding() -> list[Argument]:
    return [
        Argument(
            "trainable_ln",
            bool,
            optional=True,
            default=True,
            doc="Train the layer normalization shift and scale.",
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc="Regularization constant for layer normalization.",
        ),
        Argument("tebd_dim", int, optional=True, default=8, doc=embedding.TEBD_DIM),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=embedding.USE_ECONF,
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=False, doc=embedding.TEBD_BIAS
        ),
    ]


def _attention_output() -> list[Argument]:
    return [
        Argument(
            "scaling_factor",
            float,
            optional=True,
            default=1.0,
            doc=(
                "Scale the query-key dot product by ``1 / sqrt(d * scaling_factor)``, "
                "where d is the width of one attention head."
            ),
        ),
        Argument(
            "normalize",
            bool,
            optional=True,
            default=True,
            doc="Normalize each query, key and value vector before computing attention.",
        ),
        Argument(
            "temperature",
            float,
            optional=True,
            doc="Override the query-key multiplier derived from ``scaling_factor``.",
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=embedding.CONCAT_TEBD,
        ),
    ]


def descrpt_se_atten_args() -> list[Argument]:
    return [
        *_attention("se_atten"),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=embedding.TEBD_INPUT_MODE,
        ),
        Argument(
            "smooth_type_embedding",
            bool,
            optional=True,
            default=False,
            alias=[DESCRIPTOR_FIELD_ALIASES["se_atten"]["smooth_type_embedding"]],
            doc="Apply the smooth cutoff to attention weights and stripped type embeddings.",
        ),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=_ATTENTION_MEAN
        ),
        *_attention_embedding(),
        *_attention_output(),
    ]


def descrpt_se_atten_v2_args() -> list[Argument]:
    return [
        *_attention("se_atten_v2"),
        Argument(
            "set_davg_zero", bool, optional=True, default=False, doc=_ATTENTION_MEAN
        ),
        *_attention_embedding(),
        *_attention_output(),
    ]
