# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch modules for the Uni-Mol v1 encoder and pretraining heads."""

from torch.nn.functional import (
    dropout,
)

from deepmd.dpmodel.nn import (
    unimol,
)
from deepmd.execution.bindings.module import (
    Module,
)


class NonLinearHead(Module, unimol.NonLinearHead):
    """Project the Gaussian basis or pair features with two affine layers."""


class GaussianLayer(Module, unimol.GaussianLayer):
    """Train the Gaussian basis and ordered element-pair affine tables."""


class SelfMultiheadAttention(Module, unimol.SelfMultiheadAttention):
    """Project queries, keys and values for pair-biased attention."""

    _apply_dropout = staticmethod(dropout)


class TransformerEncoderLayer(Module, unimol.TransformerEncoderLayer):
    """Update token features and accumulate pair logits."""

    _apply_dropout = staticmethod(dropout)
    _attention_cls = SelfMultiheadAttention


class TransformerEncoderWithPair(Module, unimol.TransformerEncoderWithPair):
    """Stack the pair-aware attention blocks in sequence order."""

    _apply_dropout = staticmethod(dropout)
    _block_cls = TransformerEncoderLayer


class MaskLMHead(Module, unimol.MaskLMHead):
    """Predict the elements of masked atoms."""


class DistanceHead(Module, unimol.DistanceHead):
    """Predict symmetric pair distances."""
