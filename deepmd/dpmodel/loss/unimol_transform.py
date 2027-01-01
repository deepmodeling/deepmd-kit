# SPDX-License-Identifier: LGPL-3.0-or-later
"""Data-side transforms of Uni-Mol v1 molecular pretraining.

Ported from Uni-Mol (https://github.com/deepmodeling/Uni-Mol) at commit 90f52c4,
MIT licensed:

    Copyright (c) DP Technology
    This source code is licensed under the MIT license found in the LICENSE
    file in the root directory of that source tree.

Upstream expresses each step as a lazy dataset wrapper
(``unimol/data/*_dataset.py``); here they are plain functions over one frame, so
that a deepmd data loader can call them. The random draws keep upstream's order
and its per-sample seeding, ``hash((seed, epoch, index)) % 1e6``, so a frame
comes out corrupted exactly as upstream would corrupt it.

Corruption has to happen here rather than inside a loss, because the
PyTorch-Exportable backend runs the model before the loss ever sees a frame.

A private legacy NumPy generator reproduces upstream's MT19937 draws for
each sample without disturbing concurrent decoders.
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

from deepmd.data.lmdb.fields import (
    SampledFrameTransform,
)
from deepmd.dpmodel.nn.seed import (
    stream_entropy,
)

__all__ = [
    "UniMolFrameTransform",
    "add_bos_eos",
    "center_coordinates",
    "crop_atoms",
    "edge_type",
    "mask_points",
    "pair_distance",
    "remove_hydrogen",
    "sample_conformer",
    "unimol_frame_transform",
]


def _sample_rng(seed: int, epoch: int, index: int) -> np.random.RandomState:
    """Match the per-sample seed and draw order of Uni-Mol v1."""
    # Uni-Mol takes a floating-point remainder. Rounding a 64-bit hash to
    # float64 before the modulus affects which atoms receive noise.
    return np.random.RandomState(int(hash((seed, epoch, index)) % 1e6))


def sample_conformer(
    conformers: Sequence[np.ndarray], seed: int, epoch: int, index: int
) -> np.ndarray:
    """Draw one conformer from the pool.

    Mirrors ``ConformerSampleDataset``. Upstream appends an RDKit 2D conformer to
    the pool while loading; in deepmd that belongs to the offline converter, so
    the pool arrives here already complete and this step needs no RDKit.
    """
    sample_idx = _sample_rng(seed, epoch, index).randint(len(conformers))
    return np.asarray(conformers[sample_idx], dtype=np.float32)


def remove_hydrogen(
    atoms: np.ndarray,
    coordinates: np.ndarray,
    remove_hydrogen: bool = False,
    remove_polar_hydrogen: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the hydrogen policy.

    Mirrors ``RemoveHydrogenDataset``. ``remove_hydrogen`` drops every H;
    ``remove_polar_hydrogen`` drops only the trailing run of H, which is what
    Uni-Mol calls polar hydrogens. Upstream maps ``only_polar`` to this pair:
    -1 keeps all, 0 removes all, 1 removes the trailing run.
    """
    atoms = np.asarray(atoms)
    if remove_hydrogen:
        keep = atoms != "H"
        atoms, coordinates = atoms[keep], coordinates[keep]
    if not remove_hydrogen and remove_polar_hydrogen:
        end_idx = 0
        for i, atom in enumerate(atoms[::-1]):
            if atom != "H":
                break
            end_idx = i + 1
        if end_idx != 0:
            atoms, coordinates = atoms[:-end_idx], coordinates[:-end_idx]
    return atoms, coordinates.astype(np.float32)


def crop_atoms(
    atoms: np.ndarray,
    coordinates: np.ndarray,
    seed: int,
    epoch: int,
    index: int,
    max_atoms: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly keep at most ``max_atoms`` atoms.

    Mirrors ``CroppingDataset``. The subset is drawn without replacement and
    without regard to where the atoms are in space.
    """
    if max_atoms and len(atoms) > max_atoms:
        rng = _sample_rng(seed, epoch, index)
        keep = rng.choice(len(atoms), max_atoms, replace=False)
        atoms, coordinates = np.asarray(atoms)[keep], coordinates[keep]
    return atoms, coordinates.astype(np.float32)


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


def add_bos_eos(
    tokens: np.ndarray,
    coordinates: np.ndarray,
    targets: np.ndarray,
    bos_idx: int,
    eos_idx: int,
    pad_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap a frame in the two virtual tokens.

    Mirrors ``PrependTokenDataset``/``AppendTokenDataset`` as Uni-Mol calls them
    (``tasks/unimol.py:192-206``). Both sit at the origin, which after centering
    is the centroid; both take ``pad_idx`` as target, so neither enters the loss.
    """
    tokens = np.concatenate([[bos_idx], tokens, [eos_idx]]).astype(np.int64)
    targets = np.concatenate([[pad_idx], targets, [pad_idx]]).astype(np.int64)
    zero = np.zeros((1, 3), dtype=coordinates.dtype)
    coordinates = np.concatenate([zero, coordinates, zero], axis=0)
    return tokens, coordinates, targets


def pair_distance(coordinates: np.ndarray) -> np.ndarray:
    """All-pairs Euclidean distance. Mirrors ``DistanceDataset``."""
    diff = coordinates[:, None, :] - coordinates[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1)).astype(np.float32)


def edge_type(tokens: np.ndarray, num_types: int) -> np.ndarray:
    """Ordered element-pair id, ``t_i * num_types + t_j``.

    Mirrors ``EdgeTypeDataset``. Special tokens take part, so the table has
    ``num_types ** 2`` entries.
    """
    tokens = np.asarray(tokens)
    return (tokens[:, None] * num_types + tokens[None, :]).astype(np.int64)


class UniMolFrameTransform(SampledFrameTransform):
    """The per-frame corruption a deepmd data reader installs.

    The reader hands over one already-converted frame, so the conformer draw,
    the hydrogen policy and the size cap are behind us; what remains is centring
    and the corruption itself. The frame comes back with corrupted coordinates
    and element types, plus the two labels the objective needs. The distance
    target is not stored, because it would cost O(natoms^2) per frame; the loss
    derives it from the clean coordinates.

    The atom count is left alone. Cropping here would not work: a frame's atom
    count and the batch layout are settled before the transform runs, so a
    shorter frame would not match the batch it belongs to. The converter applies
    the size cap instead.

    This is a class rather than a closure because the reader may decode in
    worker processes, which pickle whatever the decoder configuration carries.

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
        from deepmd.dpmodel.descriptor.unimol import (
            unimol_vocabulary,
        )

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
        # An element Uni-Mol has no token for tokenizes to [UNK], and [UNK] has
        # no element to come back to: the atom would return as [MASK] if it were
        # corrupted, and as whatever [UNK] mapped to if it were not. Refuse the
        # frame instead of quietly changing an ordinary atom.
        self.type_map = type_map
        self.untokenizable = np.array(
            [i for i, sym in enumerate(type_map) if sym not in token_of],
            dtype=np.int64,
        )
        # Upstream draws a replacement over all 26 of its elements. A model
        # whose type_map covers fewer of them could not express the others, and
        # mapping them onto [MASK] would quietly turn a random-element atom into
        # a masked one, so they are excluded from the draw instead. With the
        # full element set, which is what the example configures, nothing is
        # excluded and the distribution is upstream's.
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
        coord = center_coordinates(coord)
        tokens = self.type_to_token[atype]

        # The sampler includes the rank, pass, batch and row in the draw.
        # Direct indexed reads have no sampler and redraw on each visit.
        if not draw:
            draw = (self._visits,)
            self._visits += 1
        corrupted = mask_points(
            tokens,
            coord,
            num_types=len(self.vocabulary),
            special_indices=self.excluded,
            pad_idx=self.pad,
            mask_idx=self.mask_idx,
            seed=self.seed,
            epoch=hash((self.stream, self._source_index, *draw)),
            index=frame_index,
            **self.mask_kwargs,
        )
        frame = dict(frame)
        frame["coord"] = corrupted["coordinates"].astype(np.float64)
        # Every token that can come out of the corruption is one the type_map
        # expresses: the input was checked above, and the random replacement
        # draws from the expressible elements only.
        frame["atype"] = self.token_to_type[corrupted["tokens"]]
        # Targets stay in Uni-Mol token space, which is what the element head
        # predicts over; unselected atoms carry the padding id.
        frame["unimol_token_target"] = corrupted["targets"].astype(np.int64)
        frame["unimol_coord_target"] = coord.astype(np.float64)
        frame["find_unimol_token_target"] = np.float32(1.0)
        frame["find_unimol_coord_target"] = np.float32(1.0)
        return frame


def unimol_frame_transform(
    atoms: Sequence[str],
    conformers: Sequence[np.ndarray],
    *,
    vocab: dict[str, int],
    num_types: int,
    special_indices: Sequence[int],
    pad_idx: int,
    bos_idx: int,
    eos_idx: int,
    mask_idx: int,
    unk_idx: int,
    seed: int,
    epoch: int,
    index: int,
    remove_hydrogen_: bool = False,
    remove_polar_hydrogen: bool = False,
    max_atoms: int = 256,
    max_seq_len: int = 512,
    **mask_kwargs: float | str,
) -> dict[str, np.ndarray]:
    """Run the whole Uni-Mol pretraining chain for one molecule.

    Mirrors ``UniMolTask.load_dataset`` (``tasks/unimol.py:140-245``): sample a
    conformer, apply the hydrogen policy, crop, centre, tokenize, corrupt, then
    wrap in BOS/EOS and build the distance matrix and edge types. The inputs are
    built from the corrupted coordinates and the targets from the clean ones.
    """
    coordinates = sample_conformer(conformers, seed, epoch, index)
    atoms_arr = np.asarray(atoms)
    atoms_arr, coordinates = remove_hydrogen(
        atoms_arr, coordinates, remove_hydrogen_, remove_polar_hydrogen
    )
    atoms_arr, coordinates = crop_atoms(
        atoms_arr, coordinates, seed, epoch, index, max_atoms
    )
    coordinates = center_coordinates(coordinates)

    tokens = np.asarray([vocab.get(str(a), unk_idx) for a in atoms_arr], dtype=np.int64)
    assert 0 < len(tokens) < max_seq_len

    corrupted = mask_points(
        tokens,
        coordinates,
        num_types=num_types,
        special_indices=special_indices,
        pad_idx=pad_idx,
        mask_idx=mask_idx,
        seed=seed,
        epoch=epoch,
        index=index,
        **mask_kwargs,
    )

    src_tokens, src_coord, tokens_target = add_bos_eos(
        corrupted["tokens"],
        corrupted["coordinates"],
        corrupted["targets"],
        bos_idx,
        eos_idx,
        pad_idx,
    )
    clean_coord = np.concatenate(
        [
            np.zeros((1, 3), dtype=coordinates.dtype),
            coordinates,
            np.zeros((1, 3), dtype=coordinates.dtype),
        ],
        axis=0,
    )
    return {
        "src_tokens": src_tokens,
        "src_coord": src_coord,
        "src_distance": pair_distance(src_coord),
        "src_edge_type": edge_type(src_tokens, num_types),
        "tokens_target": tokens_target,
        "coord_target": clean_coord,
        "distance_target": pair_distance(clean_coord),
    }
