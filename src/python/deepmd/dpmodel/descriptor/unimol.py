# SPDX-License-Identifier: LGPL-3.0-or-later
"""Uni-Mol v1 features for molecular properties and pretraining.

Every atom attends to every other atom in a complete, nonperiodic molecule.
Global attention does not enforce energy additivity for disconnected fragments.

Released checkpoints index four special tokens, 26 elements and ``[MASK]``
in that order. Elements outside the vocabulary map to ``[UNK]``.
"""

from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np
import torch

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_check_all,
    xp_scatter_sum,
    xp_take_along_axis,
    xp_take_rows,
)
from deepmd.dpmodel.computation import (
    RowExchange,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.features import (
    GraphFeatures,
    TypeEmbedding,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    expand_node_values,
    frame_id_from_n_node,
)
from deepmd.dpmodel.nn.module import (
    matching_weights,
    set_buffer,
    share_parameters,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.unimol import (
    GaussianLayer,
    NonLinearHead,
    TransformerEncoderWithPair,
)
from deepmd.dpmodel.precision import (
    cast_precision,
    get_xp_precision,
)
from deepmd.dpmodel.sharing import (
    DESCRIPTOR_SHARING,
)
from deepmd.files.paths import (
    DPPath,
)

from .base_descriptor import (
    check_saved_indices,
)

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


def gather_atom_rows(values: Array, rows: Array) -> Array:
    """Gather frame-relative or flat atom rows, retaining all token columns."""
    xp = array_api_compat.array_namespace(values)
    if rows.ndim == 1:
        return xp_take_rows(xp.reshape(values, (-1, values.shape[-1])), rows)
    return xp_take_along_axis(values, xp.broadcast_to(rows[..., None], values.shape), 1)


@BaseDescriptor.register("unimol")
class DescrptUniMol(BaseDescriptor):
    r"""Uni-Mol v1 transformer backbone.

    A Gaussian basis expands each pair distance after an affine transform
    specific to the ordered element pair. The resulting features determine
    the attention bias for each head. Two virtual tokens delimit each molecule.
    The pretraining heads read the accumulated logits as pair features.

    Parameters
    ----------
    type_map : list[str]
        Element names, mapped onto the Uni-Mol vocabulary.
    encoder_layers : int
        Number of transformer blocks.
    encoder_embed_dim : int
        Width of the node representation.
    encoder_ffn_embed_dim : int
        Width of the feed-forward hidden layer.
    encoder_attention_heads : int
        Number of attention heads, which is also the width of the pair channel.
    max_atoms : int
        Sets the reported neighbor capacity to ``max_atoms - 1``. The pretraining
        distance head sets its own output width.
    max_seq_len : int
        Sets the nominal cutoff reported by :meth:`get_rcut`. Attention uses
        every atom regardless of sequence length.
    activation_function : str
        Activation of the blocks and heads. Uni-Mol uses the exact GELU.
    dropout, emb_dropout, attention_dropout, activation_dropout : float
        Dropout rates for PyTorch training. Inference is deterministic.
    no_final_head_layer_norm : bool
        Skip layer normalization of the pair update.
    single_precision_basis : bool
        Evaluate the Gaussian basis in float32 to match released checkpoints.
    single_precision_distance : bool
        Round distances to float32 before evaluating the Gaussian basis to
        match precomputed inputs.
    virtual_token_position : str
        Place both virtual tokens at the real atoms' ``"centroid"`` for
        translation invariance or at the ``"origin"`` for inputs centered
        before corruption. Pretraining requires ``"origin"``.
    gaussian_kernels : int
        Number of Gaussian basis functions.
    precision : str
        Floating-point precision of the parameters.
    seed : int or list[int], optional
        Random seed for initialization.
    type_map_tokens : list[str], optional
        Vocabulary in checkpoint order, including special tokens.
    ntypes : int, optional
        Type count supplied by the model builder. The token mapping uses
        the element names in ``type_map`` independently of this count.
    layer_records : dict, optional
        Serialized backbone layers supplied by :meth:`deserialize`.
    """

    finetune_constants = ("type_to_token",)

    shared_levels = DESCRIPTOR_SHARING["unimol"]

    def __init__(
        self,
        type_map: list[str],
        encoder_layers: int = 15,
        encoder_embed_dim: int = 512,
        encoder_ffn_embed_dim: int = 2048,
        encoder_attention_heads: int = 64,
        max_atoms: int = 256,
        max_seq_len: int = 512,
        activation_function: str = "gelu_erf",
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        no_final_head_layer_norm: bool = False,
        single_precision_basis: bool = True,
        single_precision_distance: bool = False,
        virtual_token_position: str = "centroid",
        gaussian_kernels: int = 128,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        type_map_tokens: list[str] | None = None,
        *,
        ntypes: int | None = None,
        layer_records: dict | None = None,
    ) -> None:
        super().__init__()
        del ntypes
        self.encoder_layers = encoder_layers
        self.encoder_embed_dim = encoder_embed_dim
        self.encoder_ffn_embed_dim = encoder_ffn_embed_dim
        self.encoder_attention_heads = encoder_attention_heads
        self.max_atoms = max_atoms
        self.max_seq_len = max_seq_len
        self.activation_function = activation_function
        self.dropout = dropout
        self.emb_dropout = emb_dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.no_final_head_layer_norm = no_final_head_layer_norm
        self.single_precision_basis = single_precision_basis
        self.single_precision_distance = single_precision_distance
        if virtual_token_position not in ("centroid", "origin"):
            raise ValueError(
                "virtual_token_position must be centroid or origin, "
                f"got {virtual_token_position!r}"
            )
        self.virtual_token_position = virtual_token_position
        self.gaussian_kernels = gaussian_kernels
        self.precision = precision
        self._set_vocabulary(type_map, type_map_tokens)

        if layer_records is not None:
            self.embed_tokens = NativeLayer.deserialize(layer_records["embed_tokens"])
            self.gbf = GaussianLayer.deserialize(layer_records["gbf"])
            self.gbf_proj = NonLinearHead.deserialize(layer_records["gbf_proj"])
            self.encoder = TransformerEncoderWithPair.deserialize(
                {**layer_records["encoder"], "max_seq_len": max_seq_len}
            )
            if (
                self.encoder.embed_dim != encoder_embed_dim
                or self.encoder.attention_heads != encoder_attention_heads
                or self.encoder.encoder_layers != encoder_layers
                or self.encoder.no_final_head_layer_norm != no_final_head_layer_norm
            ):
                raise ValueError(
                    "Encoder layout conflicts with the Uni-Mol descriptor."
                )
            return

        self.embed_tokens = NativeLayer(
            self.ntokens,
            encoder_embed_dim,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 0),
        )
        self.gbf = GaussianLayer(
            gaussian_kernels,
            self.ntokens**2,
            single_precision_basis=single_precision_basis,
            precision=precision,
            seed=child_seed(seed, 1),
        )
        self.gbf_proj = NonLinearHead(
            gaussian_kernels,
            encoder_attention_heads,
            activation_function,
            precision=precision,
            seed=child_seed(seed, 2),
        )
        self.encoder = TransformerEncoderWithPair(
            encoder_layers=encoder_layers,
            embed_dim=encoder_embed_dim,
            ffn_embed_dim=encoder_ffn_embed_dim,
            attention_heads=encoder_attention_heads,
            emb_dropout=emb_dropout,
            dropout=dropout,
            attention_dropout=attention_dropout,
            activation_dropout=activation_dropout,
            max_seq_len=max_seq_len,
            activation_function=activation_function,
            no_final_head_layer_norm=no_final_head_layer_norm,
            precision=precision,
            seed=child_seed(seed, 3),
        )

    def get_rcut(self) -> float:
        """Report a nominal radius for clients that require a cutoff."""
        return float(self.max_seq_len) * 1e3

    def get_rcut_smth(self) -> float:
        """Global attention has no smoothing interval."""
        return self.get_rcut()

    def get_sel(self) -> list[int]:
        """One entry, because the neighbor list is type-blind."""
        return [self.max_atoms - 1]

    def get_ntypes(self) -> int:
        """Number of element types."""
        return len(self.type_map)

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Map physical species to learned vocabulary rows without sequence tokens."""
        values = xp_take_rows(self.embed_tokens.w, self.type_to_token)
        return {path: TypeEmbedding(values, type_map)}

    def get_type_map(self) -> list[str]:
        """Element names."""
        return self.type_map

    def get_dim_out(self) -> int:
        """Width of the node representation."""
        return self.encoder_embed_dim

    def get_dim_emb(self) -> int:
        """Width of the pair channel, which is the head count."""
        return self.encoder_attention_heads

    def get_rotation_dim(self) -> int:
        """The distance-based attention channels are invariant scalars."""
        return 0

    def mixed_types(self) -> bool:
        """The neighbor list is not split by type."""
        return True

    def has_message_passing(self) -> bool:
        """No ghost-atom exchange."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """All pairs take part, so their order does not matter."""
        return False

    def get_env_protection(self) -> float:
        """No environment-matrix protection is used."""
        return 0.0

    def supports_edge_parallel(self) -> bool:
        """Global attention cannot be split across ranks."""
        return False

    def requires_complete_frames(self) -> bool:
        """Attention uses the coordinates of every atom in each molecule."""
        return True

    def graph_output_dtype(self, xp: Any, edge_dtype: Any) -> Any:
        """The encoder returns atom embeddings in the global precision."""
        return get_xp_precision(xp, "global")

    def min_frame_size(self) -> int:
        """Each molecule needs at least one distinct atom pair."""
        return 2

    def compression_needs_min_nbor_dist(self) -> bool:
        """Compression is not supported, so no neighbor statistics are needed."""
        return False

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Uni-Mol uses a learned basis and has no environment statistics."""

    def set_stat_mean_and_stddev(self, mean: Any, stddev: Any) -> None:
        """The learned basis has no statistics to assign."""

    def get_stat_mean_and_stddev(self) -> tuple[list, list]:
        """Return empty lists for both statistics."""
        return [], []

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: object = None
    ) -> None:
        """Remap element names while preserving the checkpoint vocabulary."""
        self._set_vocabulary(type_map, self.vocabulary)

    def validate_encoder_target(self, target: "DescrptUniMol") -> None:
        """Check the interpretation of token rows and every encoder block.

        A downstream task can change the atom type map, sequence capacity,
        placement of virtual tokens, training dropout and numerical precision.
        The learned token and ordered-pair tables retain their original order.
        """
        for name in (
            "vocabulary",
            "encoder_layers",
            "encoder_embed_dim",
            "encoder_ffn_embed_dim",
            "encoder_attention_heads",
            "gaussian_kernels",
            "activation_function",
            "no_final_head_layer_norm",
        ):
            source_value = getattr(self, name)
            target_value = getattr(target, name)
            if source_value != target_value:
                raise ValueError(
                    f"Uni-Mol encoder transfer requires matching {name}, got "
                    f"{source_value!r} in the source and {target_value!r} in the target."
                )

    def _set_vocabulary(
        self, type_map: list[str], type_map_tokens: list[str] | None
    ) -> None:
        vocab = UniMolVocabulary(type_map, type_map_tokens)
        self.type_map = list(type_map)
        self.vocabulary = vocab.tokens
        self.ntokens = len(vocab.tokens)
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = vocab.special_indices
        set_buffer(self, "type_to_token", vocab.type_to_token)

    def build_tokens(
        self, coord_ext: Array, atype_ext: Array, nlist: Array | None = None
    ) -> dict[str, Array]:
        """Turn a padded deepmd frame into Uni-Mol's token sequence.

        Negative types mark padding. All real atoms enter the molecular
        sequence, including those without local neighbors.

        Returns
        -------
        dict
            ``tokens``, ``coord``, ``padding_mask``, ``real_mask`` and
            ``n_real`` describe the sequence ``[CLS] atoms [SEP] pad...``.
            ``atom_rows`` maps input atoms to rows after dropping BOS.
        """
        return self._pack_tokens(*self._frame_inputs(coord_ext, atype_ext, nlist))

    def _frame_inputs(
        self, coord_ext: Array, atype_ext: Array, nlist: Array | None
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Recover the physical rows of an array-API frame before tokenization."""
        xp = array_api_compat.array_namespace(coord_ext)
        dev = array_api_compat.device(coord_ext)
        nf, nloc = atype_ext.shape if nlist is None else nlist.shape[:2]
        coord = xp.reshape(coord_ext, (nf, -1, 3))
        nall = coord.shape[1]
        if nall != nloc:
            raise ValueError(
                "Uni-Mol requires every atom to be local for all-pairs attention "
                f"(got {nall} extended atoms for {nloc} local atoms)"
            )

        real_mask = atype_ext >= 0
        n_real = xp.sum(xp.astype(real_mask, xp.int64), axis=-1)
        xp_check_all(
            n_real >= self.min_frame_size(),
            "the unimol descriptor needs at least two real atoms per frame",
        )

        positions = xp.arange(nloc + 2, dtype=xp.int64, device=dev)
        # Real atoms precede padding, each in input order. At a padded
        # position i, i - count is the number of preceding padding slots.
        count = xp.cumulative_sum(xp.astype(real_mask, xp.int64), axis=1)
        rows = xp.where(real_mask, count - 1, n_real[:, None] + positions[:-2] - count)
        coord = xp_scatter_sum(
            xp.zeros_like(coord),
            1,
            xp.broadcast_to(rows[..., None], coord.shape),
            xp.where(real_mask[..., None], coord, 0.0),
        )
        atype = xp_scatter_sum(
            xp.zeros_like(atype_ext), 1, rows, xp.where(real_mask, atype_ext, 0)
        )
        return coord, atype, n_real, positions, rows

    def _pack_tokens(
        self,
        coord: Array,
        atype: Array,
        n_real: Array,
        positions: Array,
        rows: Array,
    ) -> dict[str, Array]:
        """Place BOS and EOS around the real atoms in each frame.

        Let ``width`` be the padded atom count. The returned ``real_mask`` has
        shape (nf, width). For rectangular inputs it follows the original
        columns, and ``atom_rows`` has the same shape and gives each column's
        zero-based position in the packed frame. For graphs the mask follows
        packed order, and ``atom_rows`` has shape (n_atoms,) in graph node order.
        Each graph index is ``frame * width + position``. Both layouts index
        the atom rows after dropping the leading BOS token.
        """
        xp = array_api_compat.array_namespace(coord)
        dev = array_api_compat.device(coord)
        nf, nloc = atype.shape
        if self.virtual_token_position == "centroid":
            dtype = xp.result_type(coord.dtype, xp.float32)
            center = (
                xp.sum(coord, axis=1, dtype=dtype) / xp.astype(n_real, dtype)[:, None]
            )
            position = xp.astype(center, coord.dtype, copy=False)
        else:
            position = xp.zeros((nf, 3), dtype=coord.dtype, device=dev)

        token_table = xp.asarray(self.type_to_token, device=dev)
        atom_tokens = xp.take(token_table, xp.reshape(atype, (-1,)), axis=0)
        atom_tokens = xp.reshape(atom_tokens, (nf, nloc))
        packed = positions[:-2] < n_real[:, None]
        atom_tokens = xp.where(packed, atom_tokens, self.pad_idx)

        eos_at = (n_real + 1)[:, None]
        bos_row = xp.full((nf, 1), self.bos_idx, dtype=atom_tokens.dtype, device=dev)
        pad_row = xp.full((nf, 1), self.pad_idx, dtype=atom_tokens.dtype, device=dev)
        tokens = xp.concat([bos_row, atom_tokens, pad_row], axis=1)
        tokens = xp.where(
            positions == eos_at, xp.full_like(tokens, self.eos_idx), tokens
        )

        virtual = position[:, None, :]
        coord_full = xp.concat([virtual, coord, virtual], axis=1)
        at_virtual = (positions == 0) | (positions == eos_at)
        coord_full = xp.where(
            at_virtual[..., None],
            xp.broadcast_to(virtual, coord_full.shape),
            coord_full,
        )

        padding_mask = xp.astype(tokens == self.pad_idx, coord.dtype)
        return {
            "tokens": tokens,
            "coord": coord_full,
            "padding_mask": padding_mask,
            "real_mask": rows < n_real[:, None] if rows.ndim == 2 else packed,
            "atom_rows": rows,
            "n_real": n_real,
        }

    def forward_tokens(
        self, coord_ext: Array, atype_ext: Array, nlist: Array | None = None
    ) -> dict[str, Array]:
        """Return features for all tokens and pairs, plus both norm penalties."""
        return self._encode_tokens(
            *self._frame_inputs(coord_ext, atype_ext, nlist), return_tokens=True
        )

    @cast_precision
    def _encode_tokens(
        self,
        coord: Array,
        atype: Array,
        n_real: Array,
        positions: Array,
        rows: Array,
        *,
        return_tokens: bool,
    ) -> Array | dict[str, Array]:
        """Return physical atom features or the complete pretraining sequence."""
        xp = array_api_compat.array_namespace(coord)
        seq = self._pack_tokens(coord, atype, n_real, positions, rows)
        tokens, coord, padding_mask = seq["tokens"], seq["coord"], seq["padding_mask"]
        nf, nt = tokens.shape

        # Index the parameter directly to preserve its gradient.
        emb = xp.take(self.embed_tokens.w, xp.reshape(tokens, (-1,)), axis=0)
        emb = xp.reshape(emb, (nf, nt, self.encoder_embed_dim))
        emb = xp.astype(emb, coord.dtype)

        diff = coord[:, :, None, :] - coord[:, None, :, :]
        # Self pairs and the two coincident virtual tokens have identically
        # zero distance. Their derivatives vanish at every order.
        dist = safe_for_vector_norm(diff, axis=-1)
        if self.single_precision_distance:
            # Narrow Gaussians are sensitive to rounding of precomputed distances.
            dist = xp.astype(xp.astype(dist, xp.float32), dist.dtype)
        edge_type = tokens[:, :, None] * self.ntokens + tokens[:, None, :]

        bias = self.gbf_proj(self.gbf(dist, edge_type))
        bias = xp.reshape(xp.permute_dims(bias, (0, 3, 1, 2)), (-1, nt, nt))

        encoded = self.encoder(
            emb,
            bias,
            padding_mask,
            return_pairs=return_tokens,
        )
        if not return_tokens:
            return gather_atom_rows(encoded[:, 1:-1, :], rows)
        x, pair_rep, delta_pair_rep, x_norm, delta_pair_norm = encoded
        # Clear infinite logits on masked pairs before the prediction heads.
        pair_rep = xp.where(xp.isinf(pair_rep), xp.zeros_like(pair_rep), pair_rep)
        return {
            **seq,
            "node_ebd": x,
            "pair_rep": pair_rep,
            "delta_pair_rep": delta_pair_rep,
            "x_norm": x_norm,
            "delta_pair_norm": delta_pair_norm,
        }

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        return_tokens: bool = False,
    ) -> GraphFeatures | dict[str, Array]:
        """Return physical atom features or complete sequences for pretraining.

        The input width fixes the distance columns even when every frame has
        padding. With ``return_tokens=True``, the pretraining heads read the
        complete pair channels before gathering the physical atom rows, so
        BOS and EOS remain part of the distance predictions.
        """
        if graph.coord is None or graph.token_mask is None:
            raise ValueError("Uni-Mol requires molecular coordinates and a token mask")
        if comm_dict is not None:
            raise ValueError("Uni-Mol requires every atom to be local")
        xp = array_api_compat.array_namespace(atype)
        counts = graph.n_node
        nf = counts.shape[0]
        width = graph.token_mask.shape[1] - 2
        frame = frame_id_from_n_node(counts, n_total=atype.shape[0])
        starts = xp.cumulative_sum(counts) - counts
        dev = array_api_compat.device(atype)
        positions = xp.arange(width + 2, dtype=xp.int64, device=dev)
        rows = xp.arange(atype.shape[0], dtype=xp.int64, device=dev)
        rows = rows + frame * width - xp_take_rows(starts, frame)
        coord = expand_node_values(graph.coord, rows, nf * width)
        types = expand_node_values(atype, rows, nf * width)
        out = self._encode_tokens(
            xp.reshape(coord, (nf, width, 3)),
            xp.reshape(types, (nf, width)),
            counts,
            positions,
            rows,
            return_tokens=return_tokens,
        )
        return out if return_tokens else GraphFeatures.for_fitting(out)

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, None, None, None, None]:
        """Return the per-atom representation.

        Atom features follow input order. The other descriptor outputs are
        ``None``. Use :meth:`forward_tokens` for pretraining features.
        """
        del mapping, fparam, comm_dict, charge_spin
        node = self._encode_tokens(
            *self._frame_inputs(coord_ext, atype_ext, nlist), return_tokens=False
        )
        return node, None, None, None, None

    def structure_signature(self) -> dict:
        """Return the Uni-Mol configuration independently of learned tensors."""
        return {
            "type_map": self.type_map,
            "encoder_layers": self.encoder_layers,
            "encoder_embed_dim": self.encoder_embed_dim,
            "encoder_ffn_embed_dim": self.encoder_ffn_embed_dim,
            "encoder_attention_heads": self.encoder_attention_heads,
            "max_atoms": self.max_atoms,
            "max_seq_len": self.max_seq_len,
            "activation_function": self.activation_function,
            "dropout": self.dropout,
            "emb_dropout": self.emb_dropout,
            "attention_dropout": self.attention_dropout,
            "activation_dropout": self.activation_dropout,
            "no_final_head_layer_norm": self.no_final_head_layer_norm,
            "single_precision_basis": self.single_precision_basis,
            "single_precision_distance": self.single_precision_distance,
            "virtual_token_position": self.virtual_token_position,
            "gaussian_kernels": self.gaussian_kernels,
            "precision": self.precision,
            "type_map_tokens": self.vocabulary,
        }

    def serialize(self) -> dict:
        """Serialize the descriptor."""
        return {
            "@class": "Descriptor",
            "type": "unimol",
            "@version": 1,
            **self.structure_signature(),
            "embed_tokens": self.embed_tokens.serialize(),
            "gbf": self.gbf.serialize(),
            "gbf_proj": self.gbf_proj.serialize(),
            "encoder": {**self.encoder.serialize(), "max_seq_len": self.max_seq_len},
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptUniMol":
        """Deserialize the descriptor."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class", None)
        data.pop("type", None)
        names = ("embed_tokens", "gbf", "gbf_proj", "encoder")
        records = {name: data.pop(name) for name in names}
        return cls(**data, layer_records=records)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Element remapping rebuilds this table, so the source has to agree
        # with the saved vocabulary before any change of type map.
        check_saved_indices(
            state_dict,
            prefix + "type_to_token",
            self.type_to_token,
            "Uni-Mol type map and token vocabulary",
        )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _shared_modules(
        self, base_class: "DescrptUniMol", level: int
    ) -> tuple[torch.nn.Module, torch.nn.Module]:
        if type(self) is not type(base_class):
            raise TypeError("Only Uni-Mol descriptors can share these parameters.")
        if self.vocabulary != base_class.vocabulary:
            raise ValueError("Shared Uni-Mol embeddings require the same token order.")
        if level == 0:
            return self, base_class
        if level == 1:
            return self.embed_tokens, base_class.embed_tokens
        raise NotImplementedError("Uni-Mol supports sharing levels 0 and 1.")

    def validate_sharing(self, source: "DescrptUniMol", level: int) -> None:
        """Check the vocabulary and the selected weight slots."""
        matching_weights(*self._shared_modules(source, level))

    def share_params(
        self,
        base_class: "DescrptUniMol",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share token or backbone weights while preserving task dropout rates."""
        del model_prob, resume
        share_parameters(*self._shared_modules(base_class, shared_level))
