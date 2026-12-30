# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.unimol import (
    DescrptUniMol,
)

from ..common import (
    ACTIVATION_CHOICES,
    component_field,
)
from . import (
    fields,
)


def descrpt_unimol_args() -> list[Argument]:
    field = component_field(DescrptUniMol)
    return [
        field("encoder_layers", int, doc="Number of transformer blocks."),
        field("encoder_embed_dim", int, doc="Width of the node representation."),
        field("encoder_ffn_embed_dim", int, doc="Feed-forward hidden width."),
        field(
            "encoder_attention_heads",
            int,
            doc="Number of attention heads, which also sets the pair feature width.",
        ),
        field(
            "max_atoms",
            int,
            doc=(
                "The reported neighbor capacity is ``max_atoms - 1``. Attention "
                "covers the whole molecule. Set ``fitting_net.max_atoms`` to size "
                "the distance output for pretraining."
            ),
        ),
        field(
            "max_seq_len",
            int,
            doc=(
                "Nominal sequence length, including two virtual tokens. "
                "It sets the reported cutoff to ``1000 * max_seq_len`` Å."
            ),
        ),
        field(
            "activation_function",
            str,
            doc=(
                "Uni-Mol uses the exact GELU, ``gelu_erf``. "
                f"Supported activations are {ACTIVATION_CHOICES}"
            ),
        ),
        field("dropout", float, doc="Training dropout rate on residual branches."),
        field("emb_dropout", float, doc="Training dropout rate on token embeddings."),
        field(
            "attention_dropout",
            float,
            doc="Training dropout rate on attention probabilities.",
        ),
        field(
            "activation_dropout",
            float,
            doc="Training dropout rate after the feed-forward activation.",
        ),
        field(
            "no_final_head_layer_norm",
            bool,
            doc="Skip layer normalization of the final change in pair features.",
        ),
        field(
            "single_precision_basis",
            bool,
            doc="Evaluate the Gaussian basis in float32 to match the pretrained model.",
        ),
        field(
            "single_precision_distance",
            bool,
            doc="Round pairwise distances to float32 before evaluating the Gaussian basis.",
        ),
        field(
            "virtual_token_position",
            str,
            doc=(
                "Place both virtual tokens at the ``centroid`` of the real atoms "
                "to preserve translation invariance. Uni-Mol pretraining requires "
                "``origin`` to match the distance labels of centered molecules."
            ),
        ),
        field(
            "gaussian_kernels", int, doc="Number of Gaussian radial basis functions."
        ),
        fields.precision(),
        Argument("seed", [int, list, None], optional=True, doc=fields.SEED),
    ]
