# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol descriptor settings."""

from dargs import (
    Argument,
)

from ..common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    list_to_doc,
)


def descrpt_unimol_args() -> list[Argument]:
    doc_seed = "Random seed for parameter initialization"
    doc_precision = f"The precision of the parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_encoder_layers = "Number of transformer blocks."
    doc_encoder_embed_dim = "Width of the node representation."
    doc_encoder_ffn_embed_dim = "Width of the feed-forward hidden layer."
    doc_encoder_attention_heads = (
        "Number of attention heads, which is also the width of the pair channel."
    )
    doc_max_atoms = "Largest molecule accepted, which fixes the neighbor count."
    doc_max_seq_len = (
        "Upstream's sequence-length guard, including the two virtual tokens."
    )
    doc_activation_function = (
        f"The activation function. Uni-Mol uses the exact GELU, `gelu_erf`. "
        f"Supported: {list_to_doc(ACTIVATION_FN_DICT.keys())}"
    )
    doc_dropout = "Dropout on the residual branches, applied during training."
    doc_emb_dropout = "Dropout on the token embedding, applied during training."
    doc_attention_dropout = (
        "Dropout on the attention probabilities, applied during training."
    )
    doc_activation_dropout = "Dropout after the feed-forward activation."
    doc_no_final_head_layer_norm = "Skip the layer norm on the pair delta. Upstream builds it unless its loss weight is negative."
    doc_single_precision_basis = "Evaluate the Gaussian basis in fp32, as upstream does. Required to reproduce the released weights."
    doc_single_precision_distance = (
        "Round pairwise distances to fp32 before the basis, matching upstream's precomputed distance "
        "matrix. The default computes them in the working precision, which is more accurate."
    )
    doc_virtual_token_position = (
        "Where the two virtual tokens sit: `centroid` of the real atoms, which keeps the sequence "
        "translation invariant, or `origin`, which reproduces upstream for pre-centred data."
    )
    doc_gaussian_kernels = "Number of Gaussian radial basis functions."
    return [
        Argument(
            "encoder_layers", int, optional=True, default=15, doc=doc_encoder_layers
        ),
        Argument(
            "encoder_embed_dim",
            int,
            optional=True,
            default=512,
            doc=doc_encoder_embed_dim,
        ),
        Argument(
            "encoder_ffn_embed_dim",
            int,
            optional=True,
            default=2048,
            doc=doc_encoder_ffn_embed_dim,
        ),
        Argument(
            "encoder_attention_heads",
            int,
            optional=True,
            default=64,
            doc=doc_encoder_attention_heads,
        ),
        Argument("max_atoms", int, optional=True, default=256, doc=doc_max_atoms),
        Argument("max_seq_len", int, optional=True, default=512, doc=doc_max_seq_len),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="gelu_erf",
            doc=doc_activation_function,
        ),
        Argument("dropout", float, optional=True, default=0.1, doc=doc_dropout),
        Argument("emb_dropout", float, optional=True, default=0.1, doc=doc_emb_dropout),
        Argument(
            "attention_dropout",
            float,
            optional=True,
            default=0.1,
            doc=doc_attention_dropout,
        ),
        Argument(
            "activation_dropout",
            float,
            optional=True,
            default=0.0,
            doc=doc_activation_dropout,
        ),
        Argument(
            "no_final_head_layer_norm",
            bool,
            optional=True,
            default=False,
            doc=doc_no_final_head_layer_norm,
        ),
        Argument(
            "single_precision_basis",
            bool,
            optional=True,
            default=True,
            doc=doc_single_precision_basis,
        ),
        Argument(
            "single_precision_distance",
            bool,
            optional=True,
            default=False,
            doc=doc_single_precision_distance,
        ),
        Argument(
            "virtual_token_position",
            str,
            optional=True,
            default="centroid",
            doc=doc_virtual_token_position,
        ),
        Argument(
            "gaussian_kernels",
            int,
            optional=True,
            default=128,
            doc=doc_gaussian_kernels,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, list, None], optional=True, doc=doc_seed),
    ]
