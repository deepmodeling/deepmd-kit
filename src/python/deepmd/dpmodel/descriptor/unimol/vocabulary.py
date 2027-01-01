# SPDX-License-Identifier: LGPL-3.0-or-later
"""Token order and element mapping for Uni-Mol v1."""

from collections.abc import (
    Sequence,
)

import numpy as np

# Vocabulary order fixes embedding rows, ordered pair indices (t_i * V + t_j)
# and the column order of the element head in released checkpoints.
UNIMOL_SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
UNIMOL_ELEMENTS = [
    "C", "N", "O", "S", "H", "Cl", "F", "Br", "I", "Si", "P", "B", "Na", "K",
    "Al", "Ca", "Sn", "As", "Hg", "Fe", "Zn", "Cr", "Se", "Gd", "Au", "Li",
]  # fmt: skip
UNIMOL_MASK_TOKEN = "[MASK]"


def unimol_vocabulary() -> list[str]:
    """Return the 31 Uni-Mol tokens in checkpoint order."""
    return [*UNIMOL_SPECIAL_TOKENS, *UNIMOL_ELEMENTS, UNIMOL_MASK_TOKEN]


class UniMolVocabulary:
    """Resolve model types and special tokens in checkpoint order.

    The descriptor and the pretraining transform use the same forward map.
    Multiple unknown elements can share one token, so the inverse mapping
    depends on which elements the transform allows as replacements.
    """

    def __init__(
        self, type_map: Sequence[str], type_map_tokens: Sequence[str] | None = None
    ) -> None:
        self.tokens = (
            unimol_vocabulary() if type_map_tokens is None else list(type_map_tokens)
        )
        self.token_of = {symbol: i for i, symbol in enumerate(self.tokens)}
        if len(self.token_of) != len(self.tokens):
            raise ValueError("Uni-Mol vocabulary must contain unique tokens.")
        missing = [
            token for token in UNIMOL_SPECIAL_TOKENS if token not in self.token_of
        ]
        if missing:
            raise ValueError(f"Missing required Uni-Mol tokens {missing}.")
        self.special_indices = tuple(self.token_of[s] for s in UNIMOL_SPECIAL_TOKENS)
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = self.special_indices
        self.type_to_token = np.asarray(
            [self.token_of.get(symbol, self.unk_idx) for symbol in type_map],
            dtype=np.int64,
        )
