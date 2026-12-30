# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data-side transforms of Uni-Mol v1 molecular pretraining.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

Corruption is applied to one frame before collation. A private NumPy
generator preserves the upstream MT19937 draw order for each sample
without disturbing concurrent decoders.
"""

from collections.abc import (
    Sequence,
)
from copy import (
    copy,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.fields import (
    SampledFrameTransform,
)
from deepmd.dpmodel.descriptor.unimol import (
    unimol_vocabulary,
)
from deepmd.dpmodel.nn.seed import (
    stream_entropy,
)

__all__ = ["UniMolFrameTransform", "center_coordinates", "mask_points"]


def _sample_rng(seed: int, epoch: int, index: int) -> np.random.RandomState:
    """Match the per-sample seed and draw order of Uni-Mol v1."""
    # Uni-Mol takes a floating-point remainder. Rounding a 64-bit hash to
    # float64 before the modulus affects which atoms receive noise.
    return np.random.RandomState(int(hash((seed, epoch, index)) % 1e6))


def center_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Move the centroid to the origin. Mirrors ``NormalizeDataset``."""
    return (coordinates - coordinates.mean(axis=0)).astype(np.float32)


def mask_points(
    tokens: np.ndarray,
    coordinates: np.ndarray,
    *,
    num_types: int,
    special_indices: Sequence[int],
    pad_idx: int,
    mask_idx: int,
    seed: int,
    epoch: int,
    index: int,
    mask_prob: float = 0.15,
    leave_unmasked_prob: float = 0.05,
    random_token_prob: float = 0.05,
    noise_type: str = "uniform",
    noise: float = 1.0,
) -> dict[str, np.ndarray]:
    """Corrupt a frame the way Uni-Mol pretraining does.

    Mirrors ``MaskPointsDataset.__getitem_cached__``. Of the selected atoms, 90%
    become ``[MASK]``, 5% become a random element and 5% are left alone; all
    three go into the loss targets. Coordinate noise lands on the masked and the
    randomly replaced atoms, not on the ones left alone.

    The order of the random draws matters and is kept: the rounding draw, the
    selection, the two split draws, the noise, then the random elements.

    Returns
    -------
    dict
        ``tokens`` and ``coordinates`` are the corrupted inputs; ``targets``
        holds the true element at every selected position and ``pad_idx``
        elsewhere.
    """
    assert 0.0 < mask_prob < 1.0
    assert 0.0 <= random_token_prob <= 1.0
    assert 0.0 <= leave_unmasked_prob <= 1.0
    assert random_token_prob + leave_unmasked_prob <= 1.0

    weights = None
    if random_token_prob > 0.0:
        weights = np.ones(num_types, dtype=np.float64)
        weights[list(special_indices)] = 0
        weights = weights / weights.sum()

    rng = _sample_rng(seed, epoch, index)

    def noise_f(n: int) -> np.ndarray | float:
        if noise_type == "trunc_normal":
            return np.clip(rng.randn(n, 3) * noise, -noise * 2.0, noise * 2.0)
        if noise_type == "normal":
            return rng.randn(n, 3) * noise
        if noise_type == "uniform":
            return rng.uniform(low=-noise, high=noise, size=(n, 3))
        if noise_type == "none":
            return 0.0
        raise ValueError(
            f"unknown noise_type {noise_type!r}; it must be one of "
            "'uniform', 'normal', 'trunc_normal' or 'none'"
        )

    sz = len(tokens)
    assert sz > 0
    # A random addend rounds the count probabilistically, so a small
    # molecule can end up with no masked atom at all.
    num_mask = int(mask_prob * sz + rng.rand())
    mask_idc = rng.choice(sz, num_mask, replace=False)
    mask = np.full(sz, False, dtype=bool)
    mask[mask_idc] = True

    targets = np.full(len(mask), pad_idx, dtype=np.int64)
    targets[mask] = np.asarray(tokens)[mask]

    rand_or_unmask_prob = random_token_prob + leave_unmasked_prob
    if rand_or_unmask_prob > 0.0:
        rand_or_unmask = mask & (rng.rand(sz) < rand_or_unmask_prob)
        if random_token_prob == 0.0:
            unmask, rand_mask = rand_or_unmask, None
        elif leave_unmasked_prob == 0.0:
            unmask, rand_mask = None, rand_or_unmask
        else:
            unmask_prob = leave_unmasked_prob / rand_or_unmask_prob
            decision = rng.rand(sz) < unmask_prob
            unmask = rand_or_unmask & decision
            rand_mask = rand_or_unmask & (~decision)
    else:
        unmask = rand_mask = None

    if unmask is not None:
        mask = mask ^ unmask

    new_tokens = np.copy(np.asarray(tokens))
    new_tokens[mask] = mask_idx

    num_mask = int(mask.sum())
    new_coord = np.copy(coordinates)
    new_coord[mask, :] += noise_f(num_mask)

    if rand_mask is not None:
        num_rand = rand_mask.sum()
        if num_rand > 0:
            new_tokens[rand_mask] = rng.choice(num_types, num_rand, p=weights)

    return {
        "tokens": new_tokens.astype(np.int64),
        "targets": targets.astype(np.int64),
        "coordinates": new_coord.astype(np.float32),
    }


class UniMolFrameTransform(SampledFrameTransform):
    """Corrupt a converted frame and attach token and coordinate targets.

    The converter selects conformers and applies hydrogen and size policies
    before the reader samples the fixed atom layout. Corruption preserves
    this layout. The objective derives pair targets from clean coordinates
    to avoid storing a quadratic distance matrix for every frame.

    Parameters
    ----------
    type_map : Sequence[str]
        Element names of the model. It must contain ``mask_token``, since a
        masked atom has to be expressible as a type.
    seed : int
        Seed combined with the frame index and its sampled visit.
    mask_token : str
        Name of the pseudo-element standing for ``[MASK]``.
    stream : str
        Label identifying the task and dataset split.
    **mask_kwargs
        Passed to :func:`mask_points`.
    """

    def __init__(
        self,
        type_map: Sequence[str],
        *,
        seed: int = 1,
        mask_token: str = "[MASK]",
        stream: str = "default",
        **mask_kwargs: float | str,
    ) -> None:
        vocabulary = unimol_vocabulary()
        token_of = {sym: i for i, sym in enumerate(vocabulary)}
        type_map = list(type_map)
        if mask_token not in type_map:
            raise ValueError(
                f"the model type_map must contain {mask_token!r} for Uni-Mol "
                "pretraining, because masked atoms are carried as a pseudo-element"
            )
        if "epoch" in mask_kwargs:
            raise TypeError(
                "The corruption epoch is determined by the sampled frame visit."
            )
        type_index = {sym: i for i, sym in enumerate(type_map)}
        self.vocabulary = vocabulary
        self.seed = seed
        self.mask_kwargs = mask_kwargs
        self.pad = token_of["[PAD]"]
        self.mask_idx = token_of[mask_token]
        self.type_to_token = np.array(
            [token_of.get(sym, token_of["[UNK]"]) for sym in type_map], dtype=np.int64
        )
        self.token_to_type = np.array(
            [type_index.get(sym, 0) for sym in vocabulary], dtype=np.int64
        )
        # The unknown token has no unique inverse element mapping.
        self.type_map = type_map
        self.untokenizable = np.array(
            [i for i, sym in enumerate(type_map) if sym not in token_of],
            dtype=np.int64,
        )
        # Only elements in the model type map can be sampled as replacements.
        # Other tokens would alias a different element on the inverse mapping.
        specials = [
            token_of[s] for s in ("[PAD]", "[CLS]", "[SEP]", "[UNK]", mask_token)
        ]
        self.excluded = [
            *specials,
            *(
                i
                for i, sym in enumerate(vocabulary)
                if i not in specials and sym not in type_index
            ),
        ]
        self.stream = stream_entropy(stream)
        self._source_index = 0
        self._visits = 0

    def for_source(self, index: int) -> "UniMolFrameTransform":
        """Distinguish grouped readers independently of storage paths."""
        transform = copy(self)
        transform._source_index = index
        transform._visits = 0
        return transform

    def __call__(
        self,
        frame: dict[str, Any],
        frame_index: int,
        *,
        dataset: str = "",
        draw: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Corrupt one frame and attach the labels the objective reads."""
        coord = np.asarray(frame["coord"], dtype=np.float64).reshape(-1, 3)
        atype = np.asarray(frame["atype"], dtype=np.int64).reshape(-1)
        if self.untokenizable.size and bool(np.any(np.isin(atype, self.untokenizable))):
            unknown = sorted(
                {self.type_map[t] for t in atype[np.isin(atype, self.untokenizable)]}
            )
            raise ValueError(
                f"Uni-Mol cannot express element(s) {unknown} in frame "
                f"{frame_index} of {dataset}. Use a supported type_map."
            )
        # The sampler includes the rank, pass, batch and row in the draw.
        # Direct indexed reads have no sampler and redraw on each visit.
        if not draw:
            draw = (self._visits,)
            self._visits += 1
        # Negative type indices mark absent slots. They must not shift the
        # centroid or participate in the random draw for a physical atom.
        present = atype >= 0
        result = dict(frame)
        result["coord"] = np.zeros_like(coord)
        result["atype"] = atype.copy()
        result["unimol_coord_target"] = np.zeros_like(coord)
        result["unimol_token_target"] = np.full_like(atype, self.pad)
        if present.any():
            sites = slice(None) if present.all() else present
            centered = center_coordinates(coord[sites])
            corrupted = mask_points(
                self.type_to_token[atype[sites]],
                centered,
                num_types=len(self.vocabulary),
                special_indices=self.excluded,
                pad_idx=self.pad,
                mask_idx=self.mask_idx,
                seed=self.seed,
                epoch=hash((self.stream, self._source_index, *draw)),
                index=frame_index,
                **self.mask_kwargs,
            )
            result["coord"][sites] = corrupted["coordinates"]
            result["atype"][sites] = self.token_to_type[corrupted["tokens"]]
            # Targets retain the vocabulary indices predicted by the token head.
            result["unimol_coord_target"][sites] = centered
            result["unimol_token_target"][sites] = corrupted["targets"]
        result["find_unimol_token_target"] = np.float32(1.0)
        result["find_unimol_coord_target"] = np.float32(1.0)
        return result
