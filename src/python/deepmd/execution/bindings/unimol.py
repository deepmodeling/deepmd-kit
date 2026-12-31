# SPDX-License-Identifier: LGPL-3.0-or-later
"""Import released Uni-Mol v1 checkpoints into deepmd.

The released files (``mol_pre_all_h_220816.pt`` and ``mol_pre_no_h_220816.pt``,
MIT licensed, from the Uni-Mol repository and its Hugging Face mirror) hold a
single ``model`` entry with 211 float32 tensors and no training state, so they
load with ``weights_only=True``.

Linear weights are transposed from ``(out, in)`` to ``(in, out)`` for
multiplication by ``x @ w``. Lookup tables and layer normalization parameters
retain their original layouts.
"""

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.unimol import (
        DescrptUniMol,
    )

__all__ = [
    "UNIMOL_V1_BASE_ARCHITECTURE",
    "descriptor_from_unimol_checkpoint",
    "load_unimol_state_dict",
    "split_unimol_state_dict",
]

# Uni-Mol's ``unimol_base`` architecture (unimol/models/unimol.py:423-442).
UNIMOL_V1_BASE_ARCHITECTURE = {
    "encoder_layers": 15,
    "encoder_embed_dim": 512,
    "encoder_ffn_embed_dim": 2048,
    "encoder_attention_heads": 64,
    "activation_function": "gelu_erf",
    "dropout": 0.1,
    "emb_dropout": 0.1,
    "attention_dropout": 0.1,
    "activation_dropout": 0.0,
    "max_seq_len": 512,
}

_BACKBONE_PREFIXES = ("embed_tokens.", "gbf.", "gbf_proj.", "encoder.")
_HEAD_PREFIXES = ("lm_head.", "pair2coord_proj.", "dist_head.")


def load_unimol_state_dict(path: str) -> dict[str, np.ndarray]:
    """Read a released checkpoint into NumPy arrays.

    Parameters
    ----------
    path : str
        Path to a local Uni-Mol v1 checkpoint (``.pt``).

    Returns
    -------
    dict[str, np.ndarray]
        The model weights as NumPy arrays.
    """
    try:
        from deepmd.execution.runtime import (
            torch,
        )
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ImportError("Reading a Uni-Mol checkpoint requires PyTorch.") from error
    obj = torch.load(path, map_location="cpu", weights_only=True)
    state = obj["model"] if "model" in obj else obj
    return {k: v.numpy() for k, v in state.items()}


def split_unimol_state_dict(
    state_dict: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Split a checkpoint into backbone and pretraining-head parameters.

    Returns
    -------
    tuple
        ``(backbone, heads)``. The heads are the element, coordinate and
        distance heads, which belong to the fitting rather than the descriptor.
    """
    backbone = {k: v for k, v in state_dict.items() if k.startswith(_BACKBONE_PREFIXES)}
    heads = {k: v for k, v in state_dict.items() if k.startswith(_HEAD_PREFIXES)}
    unknown = set(state_dict) - set(backbone) - set(heads)
    if unknown:
        raise ValueError(f"unexpected parameters in the checkpoint: {sorted(unknown)}")
    return backbone, heads


def apply_unimol_backbone(
    descriptor: "DescrptUniMol", state_dict: dict[str, np.ndarray]
) -> None:
    """Validate the released vocabulary and every tensor before loading weights."""
    from deepmd.dpmodel.descriptor.unimol import (
        unimol_vocabulary,
    )

    if descriptor.vocabulary != unimol_vocabulary():
        raise ValueError(
            "Uni-Mol v1 weights require the original token order. "
            "Use type_map to select or reorder elements."
        )
    layers = len(
        {k.split(".")[2] for k in state_dict if k.startswith("encoder.layers.")}
    )
    if layers != len(descriptor.encoder.layers):
        raise ValueError(
            f"the checkpoint holds {layers} encoder layers but the descriptor "
            f"was built with {len(descriptor.encoder.layers)}"
        )
    # Views into the destination expose the checkpoint layout. Linear
    # projections store transposed weights, unlike embeddings and layer norms.
    targets = {"embed_tokens.weight": descriptor.embed_tokens.w}
    for name in ("means", "stds", "mul", "bias"):
        targets[f"gbf.{name}.weight"] = getattr(descriptor.gbf, name).w

    def add_layer(prefix: str, layer: Any, *, linear: bool = False) -> None:
        targets[prefix + ".weight"] = layer.w.T if linear else layer.w
        if layer.b is not None:
            targets[prefix + ".bias"] = layer.b

    add_layer("gbf_proj.linear1", descriptor.gbf_proj.linear1, linear=True)
    add_layer("gbf_proj.linear2", descriptor.gbf_proj.linear2, linear=True)
    encoder = descriptor.encoder
    add_layer("encoder.emb_layer_norm", encoder.emb_layer_norm)
    add_layer("encoder.final_layer_norm", encoder.final_layer_norm)
    if encoder.final_head_layer_norm is not None:
        add_layer("encoder.final_head_layer_norm", encoder.final_head_layer_norm)
    for i, layer in enumerate(encoder.layers):
        prefix = f"encoder.layers.{i}."
        add_layer(prefix + "self_attn.in_proj", layer.self_attn.in_proj, linear=True)
        add_layer(prefix + "self_attn.out_proj", layer.self_attn.out_proj, linear=True)
        add_layer(prefix + "self_attn_layer_norm", layer.self_attn_layer_norm)
        add_layer(prefix + "fc1", layer.fc1, linear=True)
        add_layer(prefix + "fc2", layer.fc2, linear=True)
        add_layer(prefix + "final_layer_norm", layer.final_layer_norm)

    backbone, _ = split_unimol_state_dict(state_dict)
    unexpected = backbone.keys() - targets.keys()
    if unexpected:
        raise ValueError(
            f"Unexpected Uni-Mol backbone parameters: {sorted(unexpected)}"
        )
    for key, target in targets.items():
        value = backbone.get(key)
        if value is None:
            raise ValueError(f"Missing Uni-Mol checkpoint parameter {key}.")
        if value.shape != target.shape:
            raise ValueError(
                f"Checkpoint parameter {key} has shape {value.shape}, "
                f"but the descriptor expects {target.shape}."
            )
        if not np.issubdtype(value.dtype, np.floating) or not np.can_cast(
            value.dtype, target.dtype, casting="same_kind"
        ):
            raise ValueError(
                f"Checkpoint parameter {key} requires a floating-point array, got {value.dtype}."
            )
    for key, target in targets.items():
        np.copyto(target, backbone[key])


def descriptor_from_unimol_checkpoint(
    path: str,
    type_map: list[str] | None = None,
    precision: str = "float64",
    **overrides: Any,
) -> "DescrptUniMol":
    """Build a descriptor carrying the released Uni-Mol v1 weights.

    Parameters
    ----------
    path : str
        Local path to the checkpoint.
    type_map : list[str], optional
        Element names for the model. Defaults to Uni-Mol's own 26 elements.
    precision : str
        Precision to hold the parameters in.
    **overrides
        Architecture overrides on top of ``UNIMOL_V1_BASE_ARCHITECTURE``.

    Returns
    -------
    DescrptUniMol
        A descriptor whose backbone reproduces upstream.
    """
    from deepmd.dpmodel.descriptor.unimol import (
        UNIMOL_ELEMENTS,
        DescrptUniMol,
    )

    state_dict = load_unimol_state_dict(path)
    arch = {**UNIMOL_V1_BASE_ARCHITECTURE, **overrides}
    descriptor = DescrptUniMol(
        type_map=type_map if type_map is not None else list(UNIMOL_ELEMENTS),
        precision=precision,
        **arch,
    )
    apply_unimol_backbone(descriptor, state_dict)
    return descriptor
