# SPDX-License-Identifier: LGPL-3.0-or-later
"""The Uni-Mol v1 backbone as a deepmd descriptor.

Wraps the ported Uni-Mol encoder (:mod:`deepmd.dpmodel.descriptor.unimol_nn`) in
the descriptor interface. Unlike every other descriptor here, Uni-Mol is global
rather than local: it attends over all atom pairs with no cut-off and no smooth
envelope, so it is neither extensive nor periodic and its forces are not
conserved. It is meant for molecular property and pretraining work.

Nothing stops a configuration from pairing it with an energy fitting, and
nothing could usefully: the descriptor does not see the fitting. Such a model
would train and evaluate, but its forces would be neither smooth at any cutoff
nor conserved, and its energy would not be extensive, so it should not be used
as a potential energy surface.

Uni-Mol's own vocabulary is kept, because the released weights are indexed by
it: four special tokens, then 26 elements, then ``[MASK]``. A deepmd
``type_map`` is mapped onto those ids, and an element outside the vocabulary
becomes ``[UNK]``.
"""

from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
    xp_scatter_sum,
    xp_take_along_axis,
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    NativeOP,
    cast_precision,
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.make_base_descriptor import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.unimol_nn import (
    GaussianLayer,
    NonLinearHead,
    TransformerEncoderWithPair,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_sqrt,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    expand_node_values,
    frame_id_from_n_node,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

# Uni-Mol's molecular dictionary, in file order. The order is load-bearing: it
# fixes the embedding rows, the edge-type ids (t_i * V + t_j) and the output
# width of the element head in the released checkpoints.
UNIMOL_SPECIAL_TOKENS = ["[PAD]", "[CLS]", "[SEP]", "[UNK]"]
UNIMOL_ELEMENTS = [
    "C", "N", "O", "S", "H", "Cl", "F", "Br", "I", "Si", "P", "B", "Na", "K",
    "Al", "Ca", "Sn", "As", "Hg", "Fe", "Zn", "Cr", "Se", "Gd", "Au", "Li",
]  # fmt: skip
UNIMOL_MASK_TOKEN = "[MASK]"


def unimol_vocabulary() -> list[str]:
    """Return the 31 Uni-Mol tokens in checkpoint order."""
    return [*UNIMOL_SPECIAL_TOKENS, *UNIMOL_ELEMENTS, UNIMOL_MASK_TOKEN]


def gather_atom_rows(values: Array, rows: Array) -> Array:
    """Gather frame-relative or flat atom rows, retaining all token columns."""
    xp = array_api_compat.array_namespace(values)
    if rows.ndim == 1:
        return xp_take_rows(xp.reshape(values, (-1, values.shape[-1])), rows)
    return xp_take_along_axis(values, xp.broadcast_to(rows[..., None], values.shape), 1)


@BaseDescriptor.register("unimol")
class DescrptUniMol(NativeOP, BaseDescriptor):
    r"""Uni-Mol v1 transformer backbone.

    Every atom attends to every other atom; geometry enters only through
    pairwise distances, expanded in a Gaussian basis whose affine parameters are
    specific to the ordered element pair, and injected as a per-head attention
    bias. Two virtual tokens wrap each molecule, and the running sum of
    per-layer attention logits is the pair representation that the pretraining
    heads read.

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
        Largest molecule accepted, which fixes ``sel``.
    max_seq_len : int
        Upstream's sequence guard. Nothing in the forward pass consults it, but
        :meth:`get_rcut` reports a radius derived from it, so it is not inert.
    activation_function : str
        Activation of the blocks and heads. Uni-Mol uses the exact GELU.
    dropout, emb_dropout, attention_dropout, activation_dropout : float
        Dropout rates. They are applied here, by the shared encoder, when the
        arrays are torch tensors and the module is in training mode. Inference
        is the identity, and training on any other array namespace raises
        ``NotImplementedError`` rather than silently dropping the
        regularisation (see ``unimol_nn.encoder.dropout``).
    no_final_head_layer_norm : bool
        Skip the layer norm on the pair delta. Upstream builds that norm unless
        its weight is negative.
    single_precision_basis : bool
        Evaluate the Gaussian basis in fp32, which is what upstream does.
    single_precision_distance : bool
        Round the pairwise distances to fp32 before the Gaussian basis. Upstream
        precomputes its distance matrix in fp32 in the data pipeline, so this
        reproduces its numbers; the default computes them in the working
        precision, which is more accurate and is what gradients flow through.
    virtual_token_position : str
        Where the two virtual tokens sit. ``"centroid"`` places them at the
        centroid of the real atoms, which keeps the sequence translation
        invariant. ``"origin"`` places them at the origin, reproducing upstream
        exactly for data that its own pipeline has already centred.
    precision : str
        Floating-point precision of the parameters.
    seed : int, optional
        Random seed for initialization.
    """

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
        **kwargs: float | str | bool,
    ) -> None:
        del kwargs
        self.type_map = list(type_map)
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
                f"virtual_token_position must be centroid or origin, got {virtual_token_position}"
            )
        self.virtual_token_position = virtual_token_position
        self.gaussian_kernels = gaussian_kernels
        self.precision = precision
        self.vocabulary = type_map_tokens or unimol_vocabulary()
        self.ntokens = len(self.vocabulary)

        import numpy as np

        token_of = {sym: i for i, sym in enumerate(self.vocabulary)}
        self.pad_idx = token_of["[PAD]"]
        self.bos_idx = token_of["[CLS]"]
        self.eos_idx = token_of["[SEP]"]
        self.unk_idx = token_of["[UNK]"]
        # type id -> Uni-Mol token id; unknown elements fall back to [UNK].
        self.type_to_token = np.array(
            [token_of.get(sym, self.unk_idx) for sym in self.type_map], dtype=np.int64
        )

        # A layer exposes the token embedding as trainable weights. PyTorch
        # registers bare arrays as buffers that receive no gradient.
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

    # ------------------------------------------------------------------
    # capability queries
    # ------------------------------------------------------------------
    def get_rcut(self) -> float:
        """All pairs are neighbours, so the radius is effectively unbounded.

        The number is derived from ``max_seq_len`` only to scale with the
        largest sequence configured; nothing compares against it as a real
        cut-off, because this descriptor has none.
        """
        return float(self.max_seq_len) * 1e3

    def get_rcut_smth(self) -> float:
        """No smoothing exists; smoothing starts where the cut-off is."""
        return self.get_rcut()

    def get_sel(self) -> list[int]:
        """One entry, because the neighbour list is type-blind."""
        return [self.max_atoms - 1]

    def get_ntypes(self) -> int:
        """Number of element types."""
        return len(self.type_map)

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
        """The neighbour list is not split by type."""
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
        """Compression is not supported, so no neighbour statistics are needed."""
        return False

    def compute_input_stats(self, merged, path=None) -> None:  # noqa: ANN001
        """No environment statistics: the basis is learned, not normalized."""

    def set_stat_mean_and_stddev(self, mean, stddev) -> None:  # noqa: ANN001
        """Stat-free descriptor; nothing to assign."""

    def get_stat_mean_and_stddev(self) -> tuple[list, list]:
        """Stat-free descriptor; no statistics to report."""
        return [], []

    def share_params(self, base_class, shared_level, resume=False) -> None:  # noqa: ANN001
        """Parameter sharing is implemented by the PyTorch-Exportable wrapper."""
        raise NotImplementedError

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: object = None
    ) -> None:
        """Remap the element names onto Uni-Mol tokens.

        The token embedding itself is indexed by Uni-Mol token, not by deepmd
        type, so only the lookup table changes.
        """
        import numpy as np

        token_of = {sym: i for i, sym in enumerate(self.vocabulary)}
        self.type_map = list(type_map)
        self.type_to_token = np.array(
            [token_of.get(sym, self.unk_idx) for sym in self.type_map], dtype=np.int64
        )

    @classmethod
    def update_sel(cls, train_data, type_map, local_jdata: dict) -> tuple[dict, None]:  # noqa: ANN001
        """``sel`` follows from ``max_atoms``, so neighbour statistics are moot."""
        return local_jdata.copy(), None

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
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
        if bool(xp.any(n_real < self.min_frame_size())):
            raise ValueError(
                "the unimol descriptor needs at least two real atoms per frame"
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
        """Place BOS and EOS around each molecule on the shared sequence axis."""
        xp = array_api_compat.array_namespace(coord)
        dev = array_api_compat.device(coord)
        nf, nloc = atype.shape
        # BOS and EOS sit at the centroid of the real atoms, which keeps the
        # sequence translation invariant. Upstream centres the coordinates in
        # its data pipeline and then places both at the origin, so the two agree
        # whenever the data went through that transform.
        if self.virtual_token_position == "centroid":
            centroid = xp.sum(coord, axis=1) / xp.astype(n_real, coord.dtype)[:, None]
        else:
            centroid = xp.zeros((nf, 3), dtype=coord.dtype, device=dev)

        # The lookup table is plain integer data rather than a parameter, so it
        # does not travel with the module and has to be placed explicitly.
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

        virtual = centroid[:, None, :]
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
        """Run the backbone and return everything at token resolution.

        The five-tuple of :meth:`call` cannot carry the two virtual tokens or
        the norm regularisers, which the pretraining heads need, so the
        pretraining path goes through here instead.
        """
        return self._encode_tokens(*self._frame_inputs(coord_ext, atype_ext, nlist))

    @cast_precision
    def _encode_tokens(
        self,
        coord: Array,
        atype: Array,
        n_real: Array,
        positions: Array,
        rows: Array,
    ) -> dict[str, Array]:
        """Compute all token and pair features of the padded molecular batch."""
        xp = array_api_compat.array_namespace(coord)
        seq = self._pack_tokens(coord, atype, n_real, positions, rows)
        tokens, coord, padding_mask = seq["tokens"], seq["coord"], seq["padding_mask"]
        nf, nt = tokens.shape

        # The embedding is a parameter, so it is indexed directly: wrapping it
        # with asarray would detach it from the gradient.
        emb = xp.take(self.embed_tokens.w, xp.reshape(tokens, (-1,)), axis=0)
        emb = xp.reshape(emb, (nf, nt, self.encoder_embed_dim))
        emb = xp.astype(emb, coord.dtype)

        diff = coord[:, :, None, :] - coord[:, None, :, :]
        # Self pairs and the two coincident virtual tokens have identically
        # zero distance. Their derivatives vanish at every order.
        dist = safe_for_sqrt(xp.sum(diff**2, axis=-1))
        if self.single_precision_distance:
            # Upstream's data pipeline stores the distance matrix in fp32, and
            # the Gaussian basis is narrow enough for that rounding to matter.
            dist = xp.astype(xp.astype(dist, xp.float32), dist.dtype)
        edge_type = tokens[:, :, None] * self.ntokens + tokens[:, None, :]

        bias = self.gbf_proj(self.gbf(dist, edge_type))
        bias = xp.reshape(xp.permute_dims(bias, (0, 3, 1, 2)), (-1, nt, nt))

        # ``training`` exists only once the PyTorch-Exportable wrapper has made
        # this a torch module; on the array-API path it is always inference.
        x, pair_rep, delta_pair_rep, x_norm, delta_pair_norm = self.encoder(
            emb, bias, padding_mask, training=bool(getattr(self, "training", False))
        )
        # Upstream clears the -inf that padding leaves on the pair channel
        # before any head reads it (unimol/models/unimol.py:221).
        pair_rep = xp.where(xp.isinf(pair_rep), xp.zeros_like(pair_rep), pair_rep)
        return {
            **seq,
            "node_ebd": x,
            "pair_rep": pair_rep,
            "delta_pair_rep": delta_pair_rep,
            "x_norm": x_norm,
            "delta_pair_norm": delta_pair_norm,
        }

    def forward_tokens_graph(
        self, graph: NeighborGraph, atype: Array, comm_dict: dict | None = None
    ) -> dict[str, Array]:
        """Recover each molecule's token sequence from its compact physical nodes.

        The input width fixes the distance columns even when every frame has
        padding. Only the atom rows are gathered after the heads read the pair
        channels, so BOS and EOS remain part of the distance predictions.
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
        return self._encode_tokens(
            xp.reshape(coord, (nf, width, 3)),
            xp.reshape(types, (nf, width)),
            counts,
            positions,
            rows,
        )

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Return one embedding for each physical node in the graph."""
        out = self.forward_tokens_graph(graph, atype, comm_dict)
        node = gather_atom_rows(out["node_ebd"][:, 1:-1, :], out["atom_rows"])
        return GraphFeatures.for_fitting(node)

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, None, None, None, None]:
        """Return the per-atom representation.

        The two virtual tokens are dropped so that the output lines up with the
        local atoms. Slots the backbone does not produce are ``None``, which the
        atomic model accepts; the pretraining path uses :meth:`forward_tokens`.
        """
        del mapping, fparam, comm_dict, charge_spin
        out = self.forward_tokens(coord_ext, atype_ext, nlist)
        node = gather_atom_rows(out["node_ebd"][:, 1:-1, :], out["atom_rows"])
        return node, None, None, None, None

    # ------------------------------------------------------------------
    # serialization
    # ------------------------------------------------------------------
    def serialize(self) -> dict:
        """Serialize the descriptor."""
        return {
            "@class": "Descriptor",
            "type": "unimol",
            "@version": 1,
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
            "embed_tokens": self.embed_tokens.serialize(),
            "gbf": self.gbf.serialize(),
            "gbf_proj": self.gbf_proj.serialize(),
            "encoder": self.encoder.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptUniMol":
        """Deserialize the descriptor."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class", None)
        data.pop("type", None)
        embed_tokens = data.pop("embed_tokens")
        gbf = data.pop("gbf")
        gbf_proj = data.pop("gbf_proj")
        encoder = data.pop("encoder")
        obj = cls(**data)
        obj.embed_tokens = NativeLayer.deserialize(embed_tokens)
        obj.gbf = GaussianLayer.deserialize(gbf)
        obj.gbf_proj = NonLinearHead.deserialize(gbf_proj)
        obj.encoder = TransformerEncoderWithPair.deserialize(encoder)
        return obj
