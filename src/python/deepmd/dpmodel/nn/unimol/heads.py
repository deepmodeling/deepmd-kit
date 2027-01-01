# SPDX-License-Identifier: LGPL-3.0-or-later
"""The three Uni-Mol v1 pretraining heads.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

``MaskLMHead`` predicts the element of every corrupted atom, ``coord_update``
denoises the coordinates through the pair channel, and ``DistanceHead``
predicts the clean pairwise distances. Together with the two norm regularizers
of the encoder these make up the five pretraining objectives.
"""

from collections.abc import (
    Callable,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.nn.network import (
    LayerNorm,
    NativeLayer,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)

from .encoder import (
    _LayerGroup,
)

__all__ = ["DistanceHead", "MaskLMHead", "coord_update"]


class _ProjectionHead(_LayerGroup):
    """Project node or pair features through a normalized hidden layer."""

    _layer_names = ("dense", "layer_norm", "out_proj")

    def __init__(
        self,
        width: int,
        output_dim: int,
        activation_function: str,
        precision: str,
        seed: int | list[int] | None,
        layer_records: dict | None,
    ) -> None:
        super().__init__()
        self.activation_function = activation_function
        self.precision = precision
        if layer_records is not None:
            self._restore_layers(layer_records, layer_norm=LayerNorm)
            return
        self.dense = NativeLayer(
            width,
            width,
            activation_function=activation_function,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.layer_norm = LayerNorm(
            width, precision=precision, seed=child_seed(seed, 1)
        )
        self.out_proj = NativeLayer(
            width, output_dim, bias=True, precision=precision, seed=child_seed(seed, 2)
        )

    def _project(self, features: Array) -> Array:
        return self.out_proj(self.layer_norm(self.dense(features)))

    def _serialize_projection(self) -> dict:
        return {
            "activation_function": self.activation_function,
            "precision": self.precision,
            **self._serialize_layers(),
        }


class MaskLMHead(_ProjectionHead):
    """Predict elements with an output projection untied from token embeddings."""

    def __init__(
        self,
        embed_dim: int,
        output_dim: int,
        activation_function: str = "gelu_erf",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.output_dim = output_dim
        super().__init__(
            embed_dim, output_dim, activation_function, precision, seed, _layer_records
        )

    def forward(self, features: Array, masked_tokens: Array | None = None) -> Array:
        """Project the selected positions onto the vocabulary.

        Parameters
        ----------
        features
            Node representation with shape (nf, nt, embed_dim).
        masked_tokens
            Optional boolean mask with shape (nf, nt).

        Returns
        -------
        Array
            Logits with shape (n_masked, output_dim) for a mask or
            (nf, nt, output_dim) for the full sequence.
        """
        if masked_tokens is not None:
            xp = array_api_compat.array_namespace(features)
            features = features[xp.astype(masked_tokens, xp.bool)]
        return self._project(features)

    def serialize(self) -> dict:
        return {
            "embed_dim": self.embed_dim,
            "output_dim": self.output_dim,
            **self._serialize_projection(),
        }


class DistanceHead(_ProjectionHead):
    """Predict symmetric distances from the final pair logits."""

    def __init__(
        self,
        heads: int,
        activation_function: str = "gelu_erf",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        *,
        _layer_records: dict | None = None,
    ) -> None:
        self.heads = heads
        super().__init__(heads, 1, activation_function, precision, seed, _layer_records)

    def forward(self, pair_rep: Array) -> Array:
        """Map nf x nt x nt x heads onto a symmetric nf x nt x nt matrix."""
        xp = array_api_compat.array_namespace(pair_rep)
        x = self._project(pair_rep)
        x = xp.reshape(x, x.shape[:3])
        return (x + xp.matrix_transpose(x)) * 0.5

    def serialize(self) -> dict:
        return {"heads": self.heads, **self._serialize_projection()}


def coord_update(
    coord: Array,
    delta_pair_rep: Array,
    padding_mask: Array,
    pair2coord_proj: Callable[[Array], Array],
) -> Array:
    r"""Denoise coordinates through the pair channel.

    The normalization count includes all non-padding tokens, including BOS
    and EOS. Pairs touching padding contribute zero to the sum.

    .. math::

        \hat{x}_i = x_i + \sum_j \frac{x_j - x_i}{N} c_{ij}

    Parameters
    ----------
    coord
        nf x nt x 3 input (noisy) coordinates.
    delta_pair_rep
        nf x nt x nt x heads pair delta from the encoder.
    padding_mask
        nf x nt, 1 on padded positions.
    pair2coord_proj
        Head mapping heads -> 1.

    Returns
    -------
    Array
        nf x nt x 3 updated coordinates.
    """
    xp = array_api_compat.array_namespace(coord)
    pad = xp.astype(padding_mask, coord.dtype)
    atom_num = xp.reshape(xp.sum(1 - pad, axis=1), (-1, 1, 1, 1))
    delta_pos = coord[:, None, :, :] - coord[:, :, None, :]
    attn_probs = pair2coord_proj(delta_pair_rep)
    update = delta_pos / atom_num * attn_probs
    pair_coords_mask = (1 - pad)[..., None] * (1 - pad)[:, None, :]
    update = update * pair_coords_mask[..., None]
    return coord + xp.sum(update, axis=2)
