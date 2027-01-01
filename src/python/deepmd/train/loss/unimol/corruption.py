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
from dataclasses import (
    InitVar,
    dataclass,
    field,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.reading.fields import (
    SampledFrameTransform,
)
from deepmd.dpmodel.descriptor.unimol.vocabulary import (
    UNIMOL_MASK_TOKEN,
    UNIMOL_SPECIAL_TOKENS,
    UniMolVocabulary,
)
from deepmd.dpmodel.nn.state.seed import (
    stream_entropy,
)
from deepmd.tensors.dtypes import (
    is_finite_number,
)

__all__ = ["UniMolFrameTransform", "center_coordinates", "mask_points"]


def _sample_rng(seed: int, epoch: int, index: int) -> np.random.RandomState:
    """Match the per-sample seed and draw order of Uni-Mol v1."""
    # Uni-Mol takes a floating-point remainder. Rounding a 64-bit hash to
    # float64 before the modulus affects which atoms receive noise.
    return np.random.RandomState(int(hash((seed, epoch, index)) % 1e6))


def center_coordinates(coordinates: np.ndarray) -> np.ndarray:
    """Center the clean molecule at the origin before adding noise."""
    return (coordinates - coordinates.mean(axis=0)).astype(np.float32)


@dataclass(eq=False)
class _Corruption:
    """Fixed token replacement and coordinate noise rules for one vocabulary."""

    num_types: InitVar[int]
    special_indices: InitVar[Sequence[int]]
    pad_idx: int
    mask_idx: int
    mask_prob: float
    leave_unmasked_prob: float
    random_token_prob: float
    noise_type: str
    noise: float
    weights: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self, num_types: int, special_indices: Sequence[int]) -> None:
        if not 0.0 < self.mask_prob < 1.0:
            raise ValueError(f"mask_prob must be in (0, 1), got {self.mask_prob}.")
        for name, value in (
            ("leave_unmasked_prob", self.leave_unmasked_prob),
            ("random_token_prob", self.random_token_prob),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        total = self.random_token_prob + self.leave_unmasked_prob
        if total > 1.0:
            raise ValueError(
                "random_token_prob and leave_unmasked_prob must sum to at most 1, "
                f"got {total}."
            )
        if self.noise_type not in ("uniform", "normal", "trunc_normal", "none"):
            raise ValueError(
                "noise_type must be 'uniform', 'normal', 'trunc_normal' or 'none', "
                f"got {self.noise_type!r}."
            )
        if self.noise_type != "none" and (
            not is_finite_number(self.noise) or self.noise < 0
        ):
            raise ValueError(f"noise must be finite and nonnegative, got {self.noise}.")
        if not self.random_token_prob:
            return
        weights = np.ones(num_types, dtype=np.float64)
        weights[list(special_indices)] = 0
        count = weights.sum()
        if not count:
            raise ValueError(
                "Random replacement requires at least one eligible element."
            )
        self.weights = weights / count

    def _noise(self, rng: np.random.RandomState, n: int) -> np.ndarray | float:
        if self.noise_type == "uniform":
            return rng.uniform(low=-self.noise, high=self.noise, size=(n, 3))
        if self.noise_type == "none":
            return 0.0
        delta = rng.randn(n, 3) * self.noise
        if self.noise_type == "trunc_normal":
            np.clip(delta, -2 * self.noise, 2 * self.noise, out=delta)
        return delta

    def apply(
        self, tokens: np.ndarray, coordinates: np.ndarray, rng: np.random.RandomState
    ) -> dict[str, np.ndarray]:
        """Sample token and coordinate perturbations in the Uni-Mol draw order."""
        tokens = np.asarray(tokens)
        sz = len(tokens)
        if not sz:
            raise ValueError("Uni-Mol corruption requires at least one atom.")
        # A random addend rounds the count probabilistically, so a small
        # molecule can end up with no masked atom at all.
        num_mask = int(self.mask_prob * sz + rng.rand())
        mask_idc = rng.choice(sz, num_mask, replace=False)
        mask = np.full(sz, False, dtype=bool)
        mask[mask_idc] = True

        targets = np.full(len(mask), self.pad_idx, dtype=np.int64)
        targets[mask] = tokens[mask]

        # The second draw separates retained tokens from random replacements.
        # A deterministic choice consumes no draw.
        total = self.random_token_prob + self.leave_unmasked_prob
        replace = None
        if total:
            selected = mask & (rng.rand(sz) < total)
            if not self.random_token_prob:
                mask ^= selected
            elif not self.leave_unmasked_prob:
                replace = selected
            else:
                keep = rng.rand(sz) < self.leave_unmasked_prob / total
                mask ^= selected & keep
                replace = selected & ~keep

        new_tokens = np.array(tokens, dtype=np.int64, copy=True)
        new_tokens[mask] = self.mask_idx

        num_mask = int(mask.sum())
        new_coord = np.copy(coordinates)
        new_coord[mask, :] += self._noise(rng, num_mask)

        if replace is not None and self.weights is not None:
            num_rand = int(replace.sum())
            if num_rand:
                new_tokens[replace] = rng.choice(
                    len(self.weights), num_rand, p=self.weights
                )

        return {
            "tokens": new_tokens,
            "targets": targets,
            "coordinates": new_coord.astype(np.float32, copy=False),
        }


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
    """Select atoms for Uni-Mol token prediction and coordinate denoising.

    ``mask_prob`` is the expected fraction of selected atoms and must be
    strictly between zero and one. By default each selected atom has a
    90% chance of receiving ``[MASK]``, a 5% chance of receiving a random
    element and a 5% chance of keeping its original token. The latter two
    probabilities must each lie in [0, 1] and sum to at most one. All
    selected atoms contribute targets.

    Noise applies to masked and randomly reassigned atoms. ``uniform``
    samples each component in ``[-noise, noise]``. ``normal`` uses standard
    deviation ``noise`` and ``trunc_normal`` clips these draws at two
    standard deviations. ``none`` leaves all coordinates unchanged.

    Replaying a sample requires the same draw order for rounding, site
    selection, replacement decisions, noise and random elements.

    Returns
    -------
    dict
        ``tokens`` and ``coordinates`` are the corrupted inputs. ``targets``
        holds the true element at every selected position and ``pad_idx``
        elsewhere.
    """
    policy = _Corruption(
        num_types,
        special_indices,
        pad_idx,
        mask_idx,
        mask_prob,
        leave_unmasked_prob,
        random_token_prob,
        noise_type,
        noise,
    )
    return policy.apply(tokens, coordinates, _sample_rng(seed, epoch, index))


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
    type_map_tokens : Sequence[str], optional
        Vocabulary in descriptor order. Defaults to the Uni-Mol v1 vocabulary.
    max_atoms : int, optional
        Largest number of real atoms supported by the selected readouts
        and the encoder sequence, excluding both virtual tokens.
    seed : int
        Seed combined with the frame index and its sampled visit.
    mask_token : str
        Name of the pseudo-element standing for ``[MASK]``.
    stream : str
        Label identifying the task and dataset split.
    mask_prob, leave_unmasked_prob, random_token_prob : float
        Selection and replacement probabilities for :func:`mask_points`.
    noise_type : str
        Coordinate noise distribution for :func:`mask_points`.
    noise : float
        Coordinate noise scale in Å.
    """

    source_fields = frozenset()

    def __init__(
        self,
        type_map: Sequence[str],
        *,
        type_map_tokens: Sequence[str] | None = None,
        max_atoms: int | None = None,
        seed: int = 1,
        mask_token: str = UNIMOL_MASK_TOKEN,
        stream: str = "default",
        mask_prob: float = 0.15,
        leave_unmasked_prob: float = 0.05,
        random_token_prob: float = 0.05,
        noise_type: str = "uniform",
        noise: float = 1.0,
    ) -> None:
        vocabulary = UniMolVocabulary(type_map, type_map_tokens)
        if mask_token not in type_map or mask_token not in vocabulary.token_of:
            raise ValueError(
                f"Uni-Mol pretraining requires {mask_token!r} in the model "
                "type_map and descriptor vocabulary."
            )
        self.seed = seed
        self.max_atoms = max_atoms
        mask_idx = vocabulary.token_of[mask_token]
        self.type_to_token = vocabulary.type_to_token
        type_index = {sym: i for i, sym in enumerate(type_map)}
        self.token_to_type = np.array(
            [type_index.get(sym, 0) for sym in vocabulary.tokens], dtype=np.int64
        )
        # The unknown token has no unique inverse element mapping.
        self.type_map = list(type_map)
        elements = set(vocabulary.tokens).difference(
            UNIMOL_SPECIAL_TOKENS, [mask_token]
        )
        # The final entry accepts the vacant slot index -1.
        self.allowed = np.array([sym in elements for sym in type_map] + [True])
        # Every random replacement must map back to an element of the model.
        specials = (*vocabulary.special_indices, mask_idx)
        excluded = [
            i
            for i, sym in enumerate(vocabulary.tokens)
            if i in specials or sym not in type_index
        ]
        self.corruption = _Corruption(
            len(vocabulary.tokens),
            excluded,
            vocabulary.pad_idx,
            mask_idx,
            mask_prob,
            leave_unmasked_prob,
            random_token_prob,
            noise_type,
            noise,
        )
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
        """Corrupt one frame and attach its labels.

        A nonempty ``draw`` reproduces the corruption for a given frame,
        source and stream. Omitting it advances this transform's own visit
        counter.
        """
        coord = np.asarray(frame["coord"], dtype=np.float64).reshape(-1, 3)
        atype = np.asarray(frame["atype"], dtype=np.int64).reshape(-1)
        allowed = self.allowed[atype]
        if not allowed.all():
            unknown = sorted({self.type_map[t] for t in atype[~allowed]})
            raise ValueError(
                f"Uni-Mol cannot express element(s) {unknown} in frame "
                f"{frame_index} of {dataset}. Use a supported type_map."
            )
        # Padding affects neither the molecular capacity nor the masking draw.
        present = atype >= 0
        count = np.count_nonzero(present)
        if count < 2:
            raise ValueError(
                f"Uni-Mol requires at least two real atoms. Frame {frame_index} "
                f"of {dataset} has {count}."
            )
        if self.max_atoms is not None and count > self.max_atoms:
            raise ValueError(
                f"Frame {frame_index} of {dataset} has {count} atoms. The model "
                f"accepts at most {self.max_atoms} after reserving two virtual tokens. "
                "Check descriptor.max_atoms, max_seq_len and fitting_net.max_atoms."
            )
        if not draw:
            draw = (self._visits,)
            self._visits += 1
        result = dict(frame)
        result["coord"] = np.zeros_like(coord)
        result["atype"] = atype.copy()
        result["unimol_coord_target"] = np.zeros_like(coord)
        result["unimol_token_target"] = np.full_like(atype, self.corruption.pad_idx)
        sites = slice(None) if count == len(atype) else present
        centered = center_coordinates(coord[sites])
        epoch = hash((self.stream, self._source_index, *draw))
        corrupted = self.corruption.apply(
            self.type_to_token[atype[sites]],
            centered,
            _sample_rng(self.seed, epoch, frame_index),
        )
        result["coord"][sites] = corrupted["coordinates"]
        result["atype"][sites] = self.token_to_type[corrupted["tokens"]]
        # Targets retain the vocabulary indices predicted by the token head.
        result["unimol_coord_target"][sites] = centered
        result["unimol_token_target"][sites] = corrupted["targets"]
        result["find_unimol_token_target"] = np.float32(1.0)
        result["find_unimol_coord_target"] = np.float32(1.0)
        return result
