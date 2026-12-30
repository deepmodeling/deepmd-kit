# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch modules for the Uni-Mol v1 encoder and pretraining heads."""

from torch.nn.functional import (
    dropout,
)

from deepmd.dpmodel.descriptor import (
    unimol_nn,
)
from deepmd.model.module import (
    Module,
)


class NonLinearHead(Module, unimol_nn.NonLinearHead):
    """Project the Gaussian basis or pair features with two affine layers."""


class GaussianLayer(Module, unimol_nn.GaussianLayer):
    """Train the Gaussian basis and ordered element-pair affine tables."""


class SelfMultiheadAttention(Module, unimol_nn.SelfMultiheadAttention):
    """Project queries, keys and values for pair-biased attention."""

    _apply_dropout = staticmethod(dropout)


class TransformerEncoderLayer(Module, unimol_nn.TransformerEncoderLayer):
    """Update token features and accumulate pair logits."""

    _apply_dropout = staticmethod(dropout)
    _attention_cls = SelfMultiheadAttention


class TransformerEncoderWithPair(Module, unimol_nn.TransformerEncoderWithPair):
    """Stack the pair-aware attention blocks in sequence order."""

    _apply_dropout = staticmethod(dropout)
    _block_cls = TransformerEncoderLayer


class MaskLMHead(Module, unimol_nn.MaskLMHead):
    """Predict the elements of masked atoms."""


class DistanceHead(Module, unimol_nn.DistanceHead):
    """Predict symmetric pair distances."""
