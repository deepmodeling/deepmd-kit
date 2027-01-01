# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 CPU reference batch and weights from upstream commit 90f52c4."""

import numpy as np
import torch

from deepmd.dpmodel.descriptor.unimol import (
    UNIMOL_ELEMENTS,
    unimol_vocabulary,
)
from deepmd.dpmodel.nn.network import (
    LayerNorm,
    NativeLayer,
)
from deepmd.dpmodel.nn.unimol import (
    DistanceHead,
    MaskLMHead,
    NonLinearHead,
)

from ..paths import (
    REFERENCE,
)

SMALL = {"layers": 2, "dim": 32, "ffn": 64, "heads": 4, "k": 128, "vocab": 31}
TYPE_MAP = (*UNIMOL_ELEMENTS, "[MASK]")
LOSS_TERMS = {
    "token_loss": "loss_token",
    "coord_loss": "loss_coord",
    "dist_loss": "loss_dist",
    "x_norm_loss": "loss_x_norm",
    "delta_pair_norm_loss": "loss_delta_pair_norm",
}


def load_reference(*prefixes: str) -> dict[str, np.ndarray]:
    """Read the requested groups and the token layout of the archived batch."""
    with np.load(REFERENCE / "unimol_v1_golden.npz") as archive:
        return {
            key: archive[key]
            for key in archive.files
            if key == "input/src_tokens" or key.startswith(prefixes)
        }


def reference_weights(golden: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix("small_weights/"): torch.from_numpy(value)
        for key, value in golden.items()
        if key.startswith("small_weights/")
    }


def corruption_sample() -> tuple[int, int, list[int], dict[str, np.ndarray]]:
    """Read conformers, draw conditions and atom targets without loading model weights."""
    golden = load_reference(
        "meta/",
        "raw/",
        "input/src_coord",
        "target/tokens_target",
        "target/coord_target",
    )
    return (
        int(golden["meta/seed"]),
        int(golden["meta/epoch"]),
        golden["meta/indices"].tolist(),
        golden,
    )


def atom_counts(golden: dict[str, np.ndarray]) -> np.ndarray:
    """Count atoms between the initial and final non-padding tokens."""
    return (golden["input/src_tokens"] != 0).sum(axis=1) - 2


def molecular_inputs(golden: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Restore writable local rows without virtual tokens or periodic images."""
    counts = atom_counts(golden)
    nloc = int(counts.max())
    coord = np.zeros((len(counts), nloc, 3))
    atype = np.full((len(counts), nloc), -1, dtype=np.int64)
    vocab = unimol_vocabulary()
    type_of = {sym: i for i, sym in enumerate(TYPE_MAP)}
    for frame, count in enumerate(counts):
        rows = slice(1, count + 1)
        coord[frame, :count] = golden["input/src_coord"][frame, rows]
        tokens = golden["input/src_tokens"][frame, rows]
        atype[frame, :count] = [type_of[vocab[token]] for token in tokens]
    return coord, atype


@torch.no_grad()
def load_heads(
    lm: MaskLMHead,
    distance: DistanceHead,
    coord: NonLinearHead,
    state: dict[str, torch.Tensor],
) -> None:
    """Load the three heads, including the top-level language projection."""

    def linear(layer: NativeLayer, name: str) -> None:
        layer.w.copy_(state[f"{name}.weight"].T)
        layer.b.copy_(state[f"{name}.bias"])

    def norm(layer: LayerNorm, name: str) -> None:
        layer.w.copy_(state[f"{name}.weight"])
        layer.b.copy_(state[f"{name}.bias"])

    linear(lm.dense, "lm_head.dense")
    norm(lm.layer_norm, "lm_head.layer_norm")
    linear(lm.out_proj, "lm_head")
    linear(distance.dense, "dist_head.dense")
    norm(distance.layer_norm, "dist_head.layer_norm")
    linear(distance.out_proj, "dist_head.out_proj")
    linear(coord.linear1, "pair2coord_proj.linear1")
    linear(coord.linear2, "pair2coord_proj.linear2")
