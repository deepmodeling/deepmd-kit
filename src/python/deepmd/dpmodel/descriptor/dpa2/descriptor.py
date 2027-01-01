# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
import itertools
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.dpmodel.assembly.sharing import (
    DESCRIPTOR_SHARING,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.definition.precision import (
    cast_precision,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.blocks.message_passing import (
    BlockArgs,
    restore_projection,
)
from deepmd.dpmodel.descriptor.blocks.normalization import (
    DescriptorBlock,
    neighbor_capacity,
)
from deepmd.dpmodel.descriptor.dpa1.embedding import (
    DescrptBlockSeAtten,
    attention_tables,
    load_attention_tables,
    serialize_attention_tables,
)
from deepmd.dpmodel.descriptor.dpa2.repformer import (
    DescrptBlockRepformers,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.descriptor.se.embedding import (
    refresh_type_table,
)
from deepmd.dpmodel.descriptor.se.se_t_tebd import (
    DescrptBlockSeTTebd,
)
from deepmd.dpmodel.descriptor.se.tabulation import (
    AttentionDescriptor,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    RowExchange,
)
from deepmd.dpmodel.neighbor.local.selection import (
    TypeSlots,
    build_multiple_neighbor_list,
    mixed_slot_ranks,
    mixed_slots,
    subslots,
)
from deepmd.dpmodel.nn.layers.network import (
    Identity,
    NativeLayer,
)
from deepmd.dpmodel.nn.layers.type_embed import (
    TypeEmbedNet,
    take_type_embedding,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.stats.env_mat import (
    ParentNeighborhood,
    compute_group_env_stats,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    Array,
    xp_take_first_n,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.train.prepare.neighbors import (
        UpdateSel,
    )


@dataclasses.dataclass
class RepinitArgs(BlockArgs):
    r"""Two-body and optional three-body embeddings for RepInit.

    Parameters
    ----------
    rcut : float
        Two-body cutoff in Å.
    rcut_smth : float
        Start of polynomial smoothing in Å. The switch vanishes at ``rcut``.
    nsel : int or list[int]
        Two-body neighbor capacity.
    neuron : list[int], optional
        Hidden widths of the two-body embedding network. Equal or doubled
        widths enable skip connections.
    axis_neuron : int, optional
        Number of embedding channels used as the contraction basis.
    tebd_dim : int, optional
        Width of each type embedding.
    tebd_input_mode : str, optional
        Combine type and distance inputs by ``concat`` or ``strip``.
    set_davg_zero : bool, optional
        Fix the normalization mean at zero.
    activation_function : str, optional
        Activation in the embedding networks.
    resnet_dt : bool, optional
        Use a trainable scale in skip connections.
    type_one_side : bool, optional
        Embed only the neighbor type in the two-body network.
    use_three_body : bool, optional
        Append three-body features before the projection into Repformer.
    three_body_neuron : list[int], optional
        Hidden widths of the three-body embedding network.
    three_body_sel : int, optional
        Three-body neighbor capacity.
    three_body_rcut : float, optional
        Three-body cutoff in Å.
    three_body_rcut_smth : float, optional
        Start of polynomial smoothing in Å. The switch vanishes at
        ``three_body_rcut``.
    """

    rcut: float
    rcut_smth: float
    nsel: int | list[int]
    neuron: list[int] = dataclasses.field(default_factory=lambda: [25, 50, 100])
    axis_neuron: int = 16
    tebd_dim: int = 8
    tebd_input_mode: str = "concat"
    set_davg_zero: bool = True
    activation_function: str = "tanh"
    resnet_dt: bool = False
    type_one_side: bool = False
    use_three_body: bool = False
    three_body_neuron: list[int] = dataclasses.field(default_factory=lambda: [2, 4, 8])
    three_body_sel: int = 40
    three_body_rcut: float = 4.0
    three_body_rcut_smth: float = 0.5

    def two_body_options(self) -> dict:
        """Resolve the two-body block fields from the RepInit settings."""
        options = {
            key: value
            for key, value in self.serialize().items()
            if not key.startswith("three_body_") and key != "use_three_body"
        }
        options["sel"] = options.pop("nsel")
        return options

    def three_body_options(self) -> dict:
        """Use the same type embedding and activation for both blocks."""
        return {
            "rcut": self.three_body_rcut,
            "rcut_smth": self.three_body_rcut_smth,
            "sel": self.three_body_sel,
            "neuron": self.three_body_neuron,
            "tebd_dim": self.tebd_dim,
            "tebd_input_mode": self.tebd_input_mode,
            "set_davg_zero": self.set_davg_zero,
            "activation_function": self.activation_function,
            "resnet_dt": self.resnet_dt,
        }


@dataclasses.dataclass
class RepformerArgs(BlockArgs):
    r"""Repformer node and pair message updates.

    Parameters
    ----------
    rcut : float
        Cutoff in Å.
    rcut_smth : float
        Start of polynomial smoothing in Å. The switch vanishes at ``rcut``.
    nsel : int or list[int]
        One mixed neighbor capacity. The Python API also accepts a single-element list.
    nlayers : int, optional
        Number of Repformer layers. The last layer updates nodes only.
    g1_dim : int, optional
        Width of the invariant node features.
    g2_dim : int, optional
        Width of the invariant pair features.
    axis_neuron : int, optional
        Number of basis vectors for invariant contractions.
    direct_dist : bool, optional
        Initialize pair features with distance and displacement divided by
        ``rcut``. Otherwise use the normalized environment matrix.
    update_g1_has_conv : bool, optional
        Convolve neighboring node features with pair features.
    update_g1_has_drrd : bool, optional
        Contract neighboring node features with pair vectors.
    update_g1_has_grrg : bool, optional
        Contract invariant pair features with pair vectors.
    update_g1_has_attn : bool, optional
        Include local attention over neighboring nodes.
    update_g2_has_g1g1 : bool, optional
        Project the elementwise product of the endpoint features.
    update_g2_has_attn : bool, optional
        Mix invariant pair features by attention.
    update_h2 : bool, optional
        Mix three-component directional features by attention.
    attn1_hidden, attn1_nhead : int, optional
        Per-head width and head count for node attention.
    attn2_hidden, attn2_nhead : int, optional
        Per-head width and head count for pair attention.
    attn2_has_gate : bool, optional
        Gate pair attention logits by the directional dot product.
    activation_function : str, optional
        Activation of the embedding and update layers.
    update_style : str, optional
        Message combination rule from :func:`.message_passing.combine_updates`.
        Defaults to ``res_avg``.
    update_residual : float, optional
        Standard deviation for ``norm`` or initial value for ``const``.
        Frozen projections start with zero residual weights.
    update_residual_init : str, optional
        Use ``norm`` (default) or ``const`` for residual weights.
    set_davg_zero : bool, optional
        Fix the normalization mean at zero.
    trainable_ln : bool, optional
        Train the scale and shift of layer normalization.
    use_sqrt_nnei : bool, optional
        Divide vector contractions by the square root of the neighbor
        count instead of the count itself.
    g1_out_conv : bool, optional
        Add the convolution separately from the concatenated node update.
    g1_out_mlp : bool, optional
        Apply the self projection separately from the concatenated node update.
    ln_eps : float, optional
        Layer normalization epsilon. A null value selects 1e-5.
    """

    rcut: float
    rcut_smth: float
    nsel: int | list[int]
    nlayers: int = 3
    g1_dim: int = 128
    g2_dim: int = 16
    axis_neuron: int = 4
    direct_dist: bool = False
    update_g1_has_conv: bool = True
    update_g1_has_drrd: bool = True
    update_g1_has_grrg: bool = True
    update_g1_has_attn: bool = True
    update_g2_has_g1g1: bool = True
    update_g2_has_attn: bool = True
    update_h2: bool = False
    attn1_hidden: int = 64
    attn1_nhead: int = 4
    attn2_hidden: int = 16
    attn2_nhead: int = 4
    attn2_has_gate: bool = False
    activation_function: str = "tanh"
    update_style: str = "res_avg"
    update_residual: float = 0.001
    update_residual_init: str = "norm"
    set_davg_zero: bool = True
    trainable_ln: bool = True
    use_sqrt_nnei: bool = True
    g1_out_conv: bool = True
    g1_out_mlp: bool = True
    ln_eps: float | None = 1e-5

    def __post_init__(self) -> None:
        if self.ln_eps is None:
            self.ln_eps = 1e-5

    def block_options(self) -> dict:
        """Translate the neighbor count to the block selection field."""
        options = self.serialize()
        options["sel"] = options.pop("nsel")
        return options


def _neighborhoods(
    repinit: RepinitArgs, repformer: RepformerArgs
) -> list[tuple[float, int]]:
    """Order block neighborhoods by cutoff and verify the nested capacities."""

    def capacity(value: int | list[int], name: str) -> int:
        return neighbor_capacity([value] if isinstance(value, int) else value, name)

    initial = capacity(repinit.nsel, "repinit.nsel")
    update = capacity(repformer.nsel, "repformer.nsel")
    if repinit.rcut <= repformer.rcut or initial <= update:
        raise ValueError(
            f"repinit.rcut ({repinit.rcut}) and repinit.nsel ({initial}) must "
            f"exceed repformer.rcut ({repformer.rcut}) and repformer.nsel ({update})."
        )
    neighborhoods = [(repformer.rcut, update), (repinit.rcut, initial)]
    if repinit.use_three_body:
        width = capacity(repinit.three_body_sel, "repinit.three_body_sel")
        neighborhoods.append((repinit.three_body_rcut, width))
        neighborhoods.sort()
        if any(a[1] > b[1] for a, b in itertools.pairwise(neighborhoods)):
            raise ValueError(
                "Neighbor capacity must increase monotonically with cutoff. "
                f"Got repformer ({repformer.rcut}, {update}), "
                f"repinit ({repinit.rcut}, {initial}) and "
                f"repinit.three_body ({repinit.three_body_rcut}, {width})."
            )
    return neighborhoods


@BaseDescriptor._register_builtin("dpa2")
class DescrptDPA2(AttentionDescriptor):
    """The DPA-2 descriptor [1]_.

    RepInit builds node features from two-body embeddings and an optional
    three-body term. Repformer updates node and pair features. The final node
    width is ``g1_dim``, plus ``tebd_dim`` when ``concat_output_tebd`` is enabled.

    Parameters
    ----------
    ntypes : int
        Number of element types.
    repinit : RepinitArgs or dict
        Initial embeddings and neighbor selection.
    repformer : RepformerArgs or dict
        Message updates on a smaller neighborhood.
    concat_output_tebd : bool, optional
        Append each atom's type embedding to its node features.
    precision : str, optional
        Numeric precision for the embedding network.
    smooth : bool, optional
        Apply the cutoff switch to messages and attention weights.
    exclude_types : list[list[int]], optional
        Type pairs omitted from message passing.
    env_protection : float, optional
        Offset added to distance denominators in the environment matrix.
    trainable : bool, optional
        Train the projection weights.
    seed : int or list[int], optional
        Random seed for parameter initialization.
    add_tebd_to_repinit_out : bool, optional
        Add the projected type embedding to the RepInit output.
    use_econf_tebd : bool, optional
        Initialize type features from electronic configurations.
    use_tebd_bias : bool, optional
        Include a bias in the type embedding layer.
    type_map : list[str], optional
        Element names in type order.

    References
    ----------
    .. [1] Zhang, D., Liu, X., Zhang, X. et al. DPA-2: a
       large atomic model as a multi-task learner. npj
       Comput Mater 10, 293 (2024). https://doi.org/10.1038/s41524-024-01493-2
    """

    _check_compression_exclusions = True
    shared_levels = DESCRIPTOR_SHARING["dpa2"]

    def __init__(
        self,
        ntypes: int,
        repinit: RepinitArgs | dict,
        repformer: RepformerArgs | dict,
        concat_output_tebd: bool = True,
        precision: str = "float64",
        smooth: bool = True,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        add_tebd_to_repinit_out: bool = False,
        use_econf_tebd: bool = False,
        use_tebd_bias: bool = False,
        type_map: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.repinit_args = RepinitArgs.deserialize(repinit, name="repinit")
        self.repformer_args = RepformerArgs.deserialize(repformer, name="repformer")
        self.neighborhoods = _neighborhoods(self.repinit_args, self.repformer_args)
        block_options = {
            "ntypes": ntypes,
            "exclude_types": exclude_types,
            "env_protection": env_protection,
            "precision": precision,
            "smooth": smooth,
            "trainable": trainable,
        }
        self.repinit = DescrptBlockSeAtten(
            **self.repinit_args.two_body_options(),
            **block_options,
            attn_layer=0,
            seed=child_seed(seed, 0),
        )
        self.use_three_body = self.repinit_args.use_three_body
        self.repinit_three_body = None
        if self.use_three_body:
            self.repinit_three_body = DescrptBlockSeTTebd(
                **self.repinit_args.three_body_options(),
                **block_options,
                seed=child_seed(seed, 5),
            )
        self.repformers = DescrptBlockRepformers(
            **self.repformer_args.block_options(),
            **block_options,
            seed=child_seed(seed, 1),
        )
        self.use_econf_tebd = use_econf_tebd
        self.use_tebd_bias = use_tebd_bias
        self.type_map = type_map
        self.type_embedding = TypeEmbedNet(
            ntypes=ntypes,
            neuron=[self.repinit_args.tebd_dim],
            padding=True,
            activation_function="Linear",
            precision=precision,
            use_econf_tebd=use_econf_tebd,
            use_tebd_bias=use_tebd_bias,
            type_map=type_map,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        self.concat_output_tebd = concat_output_tebd
        self.precision = precision
        self.smooth = smooth
        self.env_protection = env_protection
        self.trainable = trainable
        self.add_tebd_to_repinit_out = add_tebd_to_repinit_out
        self.compress = False
        self.geo_compress = False

        self.repinit_out_dim = self.repinit.dim_out
        if self.repinit_three_body is not None:
            self.repinit_out_dim += self.repinit_three_body.dim_out

        if self.repinit_out_dim == self.repformers.dim_in:
            self.g1_shape_tranform = Identity()
        else:
            self.g1_shape_tranform = NativeLayer(
                self.repinit_out_dim,
                self.repformers.dim_in,
                bias=False,
                precision=precision,
                seed=child_seed(seed, 3),
                trainable=trainable,
            )
        self.tebd_transform = None
        if self.add_tebd_to_repinit_out:
            self.tebd_transform = NativeLayer(
                self.repinit_args.tebd_dim,
                self.repformers.dim_in,
                bias=False,
                precision=precision,
                seed=child_seed(seed, 4),
                trainable=trainable,
            )
        self.tebd_dim = self.repinit_args.tebd_dim
        self.ntypes = ntypes

    def type_inputs(self) -> tuple[bool, tuple[DescriptorBlock, ...]]:
        blocks = (self.repinit,)
        if self.repinit_three_body is not None:
            blocks = (*blocks, self.repinit_three_body)
        return self.add_tebd_to_repinit_out, blocks

    def response_layers(self, graph: NeighborGraph, atype: Array) -> tuple[Array, ...]:
        """Trace the nested RepInit neighborhoods and each Repformer node read."""
        xp = array_api_compat.array_namespace(graph.edge_vec)
        graph = self._cast_graph_edges(graph, xp)
        block = self.repformers
        # Capacities increase with cutoff. The widest RepInit therefore
        # covers both initial embeddings and all direct geometry reads.
        initial, update = self._response_masks(
            graph, atype, self.repinit.emask, (self.get_rcut(), block.get_rcut())
        )
        if graph.selection is not None:
            ranks = mixed_slot_ranks(graph, atype.shape[0])
            update = update & (ranks < block.get_nsel())
        if (
            block.update_g1_has_conv
            or block.update_g1_has_drrd
            or block.update_g1_has_attn
        ):
            hops = block.nlayers
        elif block.update_g1_has_grrg and block.update_g2_has_g1g1:
            # A neighbor node enters a pair update, then the next node update.
            hops = block.nlayers // 2
        else:
            hops = 0
        return (initial,) + (update,) * hops

    def get_rcut(self) -> float:
        """Return the largest cutoff required by any active block, in Å."""
        return self.neighborhoods[-1][0]

    def get_rcut_smth(self) -> float:
        """Return the two-body RepInit smoothing radius in Å."""
        return self.repinit.get_rcut_smth()

    def get_sel(self) -> list[int]:
        """Return the widest mixed row, retaining the two-body layout on ties."""
        three_body = self.repinit_three_body
        if three_body is not None and three_body.get_nsel() > self.repinit.get_nsel():
            return three_body.get_sel()
        return self.repinit.get_sel()

    def get_ntypes(self) -> int:
        """Return the number of element types."""
        return self.ntypes

    def get_type_map(self) -> list[str] | None:
        """Return the element names in type order, when available."""
        return self.type_map

    def get_dim_out(self) -> int:
        """Return the width of the node features."""
        ret = self.repformers.dim_out
        if self.concat_output_tebd:
            ret += self.tebd_dim
        return ret

    def get_dim_emb(self) -> int:
        """Returns the embedding dimension of this descriptor."""
        return self.repformers.dim_emb

    def mixed_types(self) -> bool:
        """Use one neighbor list for all species."""
        return True

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.repformers.has_message_passing()

    def has_message_passing_across_ranks(self) -> bool:
        """Return whether Repformer must refresh halo features between layers."""
        return self.repformers.has_message_passing_across_ranks()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return True

    def get_env_protection(self) -> float:
        """Return the distance offset in the environment matrix."""
        return self.env_protection

    def supports_full_neighbors(self) -> bool:
        """Check whether both descriptor blocks can evaluate the full neighborhood.

        Three-body RepInit uses a finite selection. Nonzero means require
        vacant slots to contribute -davg / dstd.
        """
        if self.use_three_body:
            return False
        if not (self.repinit_args.set_davg_zero and self.repformer_args.set_davg_zero):
            return False
        return self.repinit.tebd_input_mode in ("concat", "strip")

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any = None
    ) -> None:
        """Remap type embeddings, exclusions and statistics to the target order."""
        self.validate_type_map(type_map, model_with_new_type_stat)
        remap_index = source_rows_for_target_types(self.type_map, type_map)
        self.type_embedding.change_type_map(type_map)
        self.type_map = type_map
        pairs = map_pair_exclude_types(self.exclude_types, remap_index)
        self.ntypes = len(type_map)
        blocks = self._environment_blocks()
        sources = (
            model_with_new_type_stat._environment_blocks()
            if model_with_new_type_stat is not None and any(i < 0 for i in remap_index)
            else (None,) * len(blocks)
        )
        for block, source in zip(blocks, sources, strict=True):
            block.remap_types(remap_index, pairs, source)
        refresh_type_table(self, self.repinit)

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Read the ordered exclusions from the active environment mask."""
        return self.repinit.exclude_types

    def _environment_blocks(self) -> tuple[DescriptorBlock, ...]:
        """List blocks in the order of the descriptor statistics."""
        if self.repinit_three_body is not None:
            return self.repinit, self.repformers, self.repinit_three_body
        return self.repinit, self.repformers

    @property
    def dim_out(self) -> int:
        return self.get_dim_out()

    @property
    def dim_emb(self) -> int:
        """Return the number of rotation basis vectors."""
        return self.get_dim_emb()

    def _env_stat_targets(
        self, selection: ParentNeighborhood
    ) -> list[tuple[DescriptorBlock, ParentNeighborhood]]:
        """Bind each block to its cutoff and prefix within the shared graph."""
        parent_rcut = self.get_rcut()
        return [
            (
                block,
                selection.child_view(
                    block.get_nsel(),
                    prefix=True,
                    rcut=block.get_rcut() if block.get_rcut() < parent_rcut else None,
                ),
            )
            for block in self._environment_blocks()
        ]

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Fit all active blocks from one shared parent bounded neighborhood."""
        root = ParentNeighborhood(
            rcut=self.get_rcut(),
            limit=self.get_nsel(),
            preserve_holes=not self.need_sorted_nlist_for_lower(),
        )
        compute_group_env_stats(self._env_stat_targets(root), merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: list[Array],
        stddev: list[Array],
    ) -> None:
        """Assign the normalization arrays in block order."""
        for block, avg, std in zip(
            self._environment_blocks(), mean, stddev, strict=True
        ):
            block.set_stat_mean_and_stddev(avg, std)

    def get_stat_mean_and_stddev(self) -> tuple[list[Array], list[Array]]:
        """Return the normalization arrays in block order."""
        means, stddevs = [], []
        for block in self._environment_blocks():
            mean, stddev = block.get_stat_mean_and_stddev()
            means.append(mean)
            stddevs.append(stddev)
        return means, stddevs

    def _project_repinit(self, g1: Array, type_embedding: Array) -> Array:
        """Project the concatenated RepInit features to the Repformer width."""
        g1 = self.g1_shape_tranform(g1)
        if self.add_tebd_to_repinit_out:
            assert self.tebd_transform is not None
            g1 = g1 + self.tebd_transform(type_embedding)
        return g1

    @cast_precision
    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Evaluate each block on its own fixed-width neighbor list.

        Parameters
        ----------
        coord_ext
            Extended coordinates with shape (nf, nall * 3) or (nf, nall, 3).
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Distance-ordered neighbor indices with shape (nf, nloc, nsel),
            where ``nsel`` is the largest active block capacity.
        mapping
            Local owner indices of the extended atoms with shape (nf, nall).
        comm_dict
            Reserved for the graph entry point. Use ``call_graph`` for halo exchange.

        Returns
        -------
        descriptor
            Node features with shape (nf, nloc, dim_out).
        rot_mat
            Rotation matrices with shape (nf, nloc, g2_dim, 3).
        g2
            Invariant pair features with shape (nf, nloc, repformer_nsel, g2_dim).
        h2
            Equivariant pair features with shape (nf, nloc, repformer_nsel, 3).
        sw
            Switch weights with shape (nf, nloc, repformer_nsel).
        """
        del fparam, charge_spin
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        nloc = nlist.shape[1]
        nlist_dict = build_multiple_neighbor_list(coord_ext, nlist, self.neighborhoods)
        type_embedding = self.type_embedding()
        g1_ext = take_type_embedding(type_embedding, atype_ext)
        g1_inp = xp_take_first_n(g1_ext, 1, nloc)
        g1, _, _, _, _ = self.repinit(
            nlist_dict[self.repinit.get_rcut(), self.repinit.get_nsel()],
            coord_ext,
            atype_ext,
            g1_ext,
            mapping,
            type_embedding=type_embedding,
            compression=attention_tables(self),
        )
        if self.repinit_three_body is not None:
            three_body = self.repinit_three_body
            g1_three_body, _, _, _, _ = three_body(
                nlist_dict[three_body.get_rcut(), three_body.get_nsel()],
                coord_ext,
                atype_ext,
                g1_ext,
                mapping,
                type_embedding=type_embedding,
            )
            g1 = xp.concat([g1, g1_three_body], axis=-1)
        g1 = self._project_repinit(g1, g1_inp)
        # Repformer extends node features to periodic images before each layer.
        g1, g2, h2, rot_mat, sw = self.repformers(
            nlist_dict[self.repformers.get_rcut(), self.repformers.get_nsel()],
            coord_ext,
            atype_ext,
            g1,
            mapping,
            comm_dict=comm_dict,
        )
        if self.concat_output_tebd:
            g1 = xp.concat([g1, g1_inp], axis=-1)
        return g1, rot_mat, g2, h2, sw

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        *,
        lookup: Callable = tabulate_points,
    ) -> GraphFeatures:
        """Evaluate RepInit and Repformer on their respective neighborhoods.

        Each block masks edges beyond its own cutoff. A full neighborhood
        retains all in-range edges and uses the configured widths for
        normalization. Ranked neighborhoods also restrict each block to its
        own prefix and preserve the normalized rows of vacant slots.

        Parameters
        ----------
        graph
            A :class:`~deepmd.dpmodel.neighbor.local.graph.NeighborGraph`.
        atype
            Flat atom types with shape (N,), including any halo rows.
        type_embedding
            (ntypes_with_padding, tebd_dim) type-embedding table. Defaults
            to ``self.type_embedding()`` when not provided.
        comm_dict
            Local owner indices or an inter-rank exchange plan for Repformer.
            Omit when edges address local owners directly.

        Returns
        -------
        GraphFeatures
            Invariants with shape (N, dim_out) and the fitting rotation
            matrix with shape (N, dim_emb, 3).
        """
        xp = array_api_compat.array_namespace(graph.edge_vec, atype)
        edge_dtype = graph.edge_vec.dtype
        graph = self._cast_graph_edges(graph, xp)
        slots = None
        if graph.selection is None:
            dist = safe_for_vector_norm(graph.edge_vec, axis=-1)
        else:
            # Sorted lists compact model exclusions before taking the block
            # prefixes. Explicitly assigned slots retain their original ranks.
            # The second cutoff uses coordinates in descriptor precision.
            slots = mixed_slots(graph, atype.shape[0])
            dist = xp_take_rows(
                xp.linalg.vector_norm(graph.edge_vec, axis=-1), slots.edges
            )

        def _block_graph(
            block: DescriptorBlock,
        ) -> tuple[NeighborGraph, TypeSlots | None]:
            """Restrict each block without renumbering the selected slots."""
            rc, ns = block.get_rcut(), block.get_nsel()
            if slots is not None:
                keep = (slots.slot < ns) & (dist <= rc)
                return graph, subslots(graph, slots, keep)
            return graph.mask_edges(dist <= rc), None

        tebd_table = (
            type_embedding if type_embedding is not None else self.type_embedding()
        )
        g1_inp = take_type_embedding(tebd_table, atype)
        repinit_graph, repinit_slots = _block_graph(self.repinit)
        g1, _ = self.repinit(
            repinit_graph,
            atype,
            type_embedding=tebd_table,
            slots=repinit_slots,
            compression=attention_tables(self, lookup),
        )
        if self.repinit_three_body is not None:
            three_body = self.repinit_three_body
            three_graph, three_slots = _block_graph(three_body)
            if three_slots is None:
                raise ValueError("Three-body RepInit requires a ranked neighborhood.")
            g1_three = three_body(three_graph, atype, tebd_table, three_slots)
            g1 = xp.concat([g1, g1_three], axis=-1)
        g1 = self._project_repinit(g1, g1_inp)
        repformer_graph, repformer_slots = _block_graph(self.repformers)
        g1, _, _, rot_mat, _ = self.repformers(
            repformer_graph,
            atype,
            g1,
            comm_dict=comm_dict,
            slots=repformer_slots,
        )
        if self.concat_output_tebd:
            g1 = xp.concat([g1, g1_inp], axis=-1)
        return self._graph_features(graph, g1, rot_mat, edge_dtype)

    def structure_signature(self) -> dict:
        """Return the DPA2 configuration independently of learned tensors."""
        return {
            "ntypes": self.ntypes,
            "repinit_args": self.repinit_args.serialize(),
            "repformer_args": self.repformer_args.serialize(),
            "concat_output_tebd": self.concat_output_tebd,
            "precision": self.precision,
            "smooth": self.smooth,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "trainable": self.trainable,
            "add_tebd_to_repinit_out": self.add_tebd_to_repinit_out,
            "use_econf_tebd": self.use_econf_tebd,
            "use_tebd_bias": self.use_tebd_bias,
            "type_map": self.type_map,
        }

    def serialize(self) -> dict:
        """Record the descriptor and each block's nested environment state."""
        data = {
            "@class": "Descriptor",
            "type": "dpa2",
            "@version": 4 if self.compress else 3,
            **self.structure_signature(),
            "type_embedding": self.type_embedding.serialize(),
            "g1_shape_tranform": self.g1_shape_tranform.serialize(),
        }
        if self.add_tebd_to_repinit_out:
            data["tebd_transform"] = self.tebd_transform.serialize()
        # The nested environment record stores the radii. Protection belongs
        # to the descriptor, while standalone blocks store it in the matrix.
        for name, block in (
            ("repinit_variable", self.repinit),
            ("repinit_three_body_variable", self.repinit_three_body),
        ):
            if block is not None:
                data[name] = {
                    **block.embedding_variables(),
                    "env_mat": EnvMat(block.rcut, block.rcut_smth).serialize(),
                }
        repinit_variable = data["repinit_variable"]
        if self._ranked_neighbors:
            repinit_variable["@variables"]["graph_lower_disabled"] = True
        if self.compress:
            repinit_variable["compress"] = serialize_attention_tables(self)
        repformers = self.repformers
        data["repformers_variable"] = {
            **repformers._serialize_variables(),
            "env_mat": EnvMat(repformers.rcut, repformers.rcut_smth).serialize(),
        }
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA2":
        data = data.copy()
        version = data.pop("@version")
        check_version_compatibility(version, 4, 1)
        data.pop("@class")
        data.pop("type")
        repinit_variable = data.pop("repinit_variable")
        repformers_variable = data.pop("repformers_variable")
        repinit_three_body_variable = data.pop("repinit_three_body_variable", None)
        type_embedding = data.pop("type_embedding")
        g1_shape_tranform = data.pop("g1_shape_tranform")
        tebd_transform = data.pop("tebd_transform", None)
        repformer = data.pop("repformer_args").copy()
        if version < 3:
            repformer.update(use_sqrt_nnei=False, g1_out_conv=False, g1_out_mlp=False)
        data["repinit"] = data.pop("repinit_args")
        data["repformer"] = repformer
        data.setdefault("use_tebd_bias", True)
        compress = repinit_variable.get("compress")
        obj = cls(**data)
        obj.type_embedding = TypeEmbedNet.deserialize(type_embedding)
        if obj.add_tebd_to_repinit_out:
            if tebd_transform is None:
                raise ValueError("Missing DPA2 tebd_transform weights.")
            obj.tebd_transform = restore_projection(
                obj.tebd_transform, tebd_transform, "tebd_transform"
            )
        if obj.repinit_out_dim != obj.repformers.dim_in:
            obj.g1_shape_tranform = restore_projection(
                obj.g1_shape_tranform, g1_shape_tranform, "g1_shape_tranform"
            )

        if repinit_variable["@variables"].get("graph_lower_disabled", False):
            obj.select_ranked_neighbors()
        for block, record in (
            (obj.repinit, repinit_variable),
            (obj.repinit_three_body, repinit_three_body_variable),
        ):
            if block is not None:
                block._restore_embeddings(
                    record["@variables"],
                    record["embeddings"],
                    record.get("embeddings_strip"),
                )
        obj.repformers._restore_variables(repformers_variable)
        if compress is not None:
            load_attention_tables(obj, compress)
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve RepInit and Repformer capacities for the active blocks."""
        repinit = config["repinit"].copy()
        repformer = config["repformer"].copy()
        initial = selector.child("repinit")
        repinit["nsel"] = initial.capacity(repinit, mixed_type=True, field="nsel")
        repformer["nsel"] = selector.child("repformer").capacity(
            repformer, mixed_type=True, field="nsel"
        )
        if repinit.get("use_three_body"):
            repinit["three_body_sel"] = initial.capacity(
                repinit,
                mixed_type=True,
                field="three_body_sel",
                cutoff="three_body_rcut",
            )
        return {**config, "repinit": repinit, "repformer": repformer}

    def _compression_block(self) -> DescrptBlockSeAtten:
        return self.repinit
