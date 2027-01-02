# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.layers import (
    embedding,
)
from deepmd.dpmodel.options.layers.variants import (
    ACTIVATION_CHOICES,
)


def descrpt_unimol_args() -> list[Argument]:
    return [
        Argument(
            "encoder_layers",
            int,
            optional=True,
            default=15,
            doc="Number of transformer blocks.",
        ),
        Argument(
            "encoder_embed_dim",
            int,
            optional=True,
            default=512,
            doc="Width of the node representation.",
        ),
        Argument(
            "encoder_ffn_embed_dim",
            int,
            optional=True,
            default=2048,
            doc="Feed-forward hidden width.",
        ),
        Argument(
            "encoder_attention_heads",
            int,
            optional=True,
            default=64,
            doc="Number of attention heads, which also sets the pair feature width.",
        ),
        Argument(
            "max_atoms",
            int,
            optional=True,
            default=256,
            doc=(
                "The reported neighbor capacity is ``max_atoms - 1``. Attention "
                "covers the whole molecule. Set ``fitting_net.max_atoms`` to size "
                "the distance output for pretraining."
            ),
        ),
        Argument(
            "max_seq_len",
            int,
            optional=True,
            default=512,
            doc=(
                "Nominal sequence length, including two virtual tokens. "
                "It sets the reported cutoff to ``1000 * max_seq_len`` Å."
            ),
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="gelu_erf",
            doc=(
                "Uni-Mol uses the exact GELU, ``gelu_erf``. "
                f"Supported activations are {ACTIVATION_CHOICES}"
            ),
        ),
        Argument(
            "dropout",
            float,
            optional=True,
            default=0.1,
            doc="Training dropout rate on residual branches.",
        ),
        Argument(
            "emb_dropout",
            float,
            optional=True,
            default=0.1,
            doc="Training dropout rate on token embeddings.",
        ),
        Argument(
            "attention_dropout",
            float,
            optional=True,
            default=0.1,
            doc="Training dropout rate on attention probabilities.",
        ),
        Argument(
            "activation_dropout",
            float,
            optional=True,
            default=0.0,
            doc="Training dropout rate after the feed-forward activation.",
        ),
        Argument(
            "no_final_head_layer_norm",
            bool,
            optional=True,
            default=False,
            doc="Skip layer normalization of the final change in pair features.",
        ),
        Argument(
            "single_precision_basis",
            bool,
            optional=True,
            default=True,
            doc="Evaluate the Gaussian basis in float32 to match the pretrained model.",
        ),
        Argument(
            "single_precision_distance",
            bool,
            optional=True,
            default=False,
            doc="Round pairwise distances to float32 before evaluating the Gaussian basis.",
        ),
        Argument(
            "virtual_token_position",
            str,
            optional=True,
            default="centroid",
            doc=(
                "Place both virtual tokens at the ``centroid`` of the real atoms "
                "to preserve translation invariance. Uni-Mol pretraining requires "
                "``origin`` to match the distance labels of centered molecules."
            ),
        ),
        Argument(
            "gaussian_kernels",
            int,
            optional=True,
            default=128,
            doc="Number of Gaussian radial basis functions.",
        ),
        embedding.precision(),
        Argument("seed", [int, list, None], optional=True, doc=embedding.SEED),
    ]
