# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.descriptor.unimol import (
    DescrptUniMol,
)

from ..common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    component_field,
    list_to_doc,
)


def descrpt_unimol_args() -> list[Argument]:
    field = component_field(DescrptUniMol)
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
        field("encoder_layers", int, doc=doc_encoder_layers),
        field("encoder_embed_dim", int, doc=doc_encoder_embed_dim),
        field("encoder_ffn_embed_dim", int, doc=doc_encoder_ffn_embed_dim),
        field("encoder_attention_heads", int, doc=doc_encoder_attention_heads),
        field("max_atoms", int, doc=doc_max_atoms),
        field("max_seq_len", int, doc=doc_max_seq_len),
        field("activation_function", str, doc=doc_activation_function),
        field("dropout", float, doc=doc_dropout),
        field("emb_dropout", float, doc=doc_emb_dropout),
        field("attention_dropout", float, doc=doc_attention_dropout),
        field("activation_dropout", float, doc=doc_activation_dropout),
        field("no_final_head_layer_norm", bool, doc=doc_no_final_head_layer_norm),
        field("single_precision_basis", bool, doc=doc_single_precision_basis),
        field("single_precision_distance", bool, doc=doc_single_precision_distance),
        field("virtual_token_position", str, doc=doc_virtual_token_position),
        field("gaussian_kernels", int, doc=doc_gaussian_kernels),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, list, None], optional=True, doc=doc_seed),
    ]
