# SPDX-License-Identifier: LGPL-3.0-or-later
import dataclasses
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import torch

from deepmd.atomistic.charge_state import (
    validate_charge_state,
)
from deepmd.dpmodel.assembly.sharing import (
    DESCRIPTOR_SHARING,
)
from deepmd.dpmodel.conditions.charge_state import (
    CHARGE_TABLE_ROWS,
    MULTIPLICITY_TABLE_ROWS,
    canonicalize_charge_spin,
    frame_table_indices,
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
from deepmd.dpmodel.descriptor.dpa3.repflow import (
    DescrptBlockRepflows,
    validate_repflow,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
    ProjectedTypeDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
)
from deepmd.dpmodel.elements.type_map import (
    map_pair_exclude_types,
    source_rows_for_target_types,
)
from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    frame_id_from_n_node,
)
from deepmd.dpmodel.neighbor.local.ownership import (
    RowExchange,
)
from deepmd.dpmodel.nn.layers.activation import (
    get_activation_fn,
)
from deepmd.dpmodel.nn.layers.network import (
    NativeLayer,
)
from deepmd.dpmodel.nn.layers.type_embed import (
    TypeEmbedNet,
    take_type_embedding,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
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
    from deepmd.dpmodel.neighbor.local.capacity import (
        CapacityResolver,
    )


@dataclasses.dataclass
class RepFlowArgs(BlockArgs):
    r"""Node, edge and angle updates in the DPA3 RepFlow block.

    Each ordered pair of edges :math:`ij` and :math:`ik` contributes an
    angular message to :math:`ij`, including :math:`j=k`. The layer weights
    each message by both cutoff switches, sums over :math:`k`, normalizes
    the sum and applies a second projection. The ``smooth_edge_update``
    option determines how edges outside the angular neighborhood are treated.

    The node, edge and angle updates use features from the start of the
    layer unless ``sequential_update`` is enabled. The final node features
    form the invariant atomic descriptor.

    Parameters
    ----------
    n_dim, e_dim, a_dim : int, optional
        Widths of the node, edge and angle features.
    nlayers : int, optional
        Number of RepFlow layers.
    e_rcut, a_rcut : float, optional
        Edge and angle cutoffs in Å. The angle cutoff cannot exceed the edge cutoff.
    e_rcut_smth, a_rcut_smth : float, optional
        For polynomial switches, smoothing starts at these radii in Å and ends
        at ``e_rcut`` and ``a_rcut``, respectively. For exponential switches
        these values set the transition scales.
    e_sel, a_sel : int, optional
        Edge capacity and angular prefix width. The edge capacity must be
        positive and at least as large as the angular prefix.
    a_compress_rate : int, optional
        Set to zero to retain all features. For a positive rate :math:`c`,
        the angular projection uses :math:`k=\lfloor a_{dim}/c \rfloor`
        node channels.
    a_compress_e_rate : int, optional
        Edge multiplier :math:`c_e`. Each compressed edge contributes
        :math:`k c_e / 2` channels. Both :math:`a_{dim} c_e / (2c)` and
        :math:`k c_e / 2` must be integers.
    a_compress_use_split : bool, optional
        Take leading channels instead of projecting them during compression.
    n_multi_edge_message : int, optional
        Number of edge message heads for each node.
    axis_neuron : int, optional
        Number of basis vectors for invariant contractions.
    update_angle : bool, optional
        Include angular messages in edge and angle updates.
    update_style : str, optional
        Message combination rule from :func:`.message_passing.combine_updates`.
        Defaults to ``res_residual``.
    update_residual : float, optional
        Standard deviation for ``norm`` or initial value for ``const``.
        Frozen projections start with zero residual weights.
    update_residual_init : str, optional
        Use ``const`` (default) or ``norm`` for residual weights.
    fix_stat_std : float, optional
        Fix the normalization standard deviation at this value, or use
        zero to estimate it from data.
    skip_stat : bool, optional
        Deprecated. If true, this option overrides ``fix_stat_std`` with 0.3.
    optim_update : bool, optional
        Project individual features before gathering them into messages.
    smooth_edge_update : bool, optional
        Feed a zero angular sum to the edge projection outside the angular
        neighborhood. This keeps polynomial angular updates continuous at
        the cutoff. With the default false setting, switching to the current
        edge feature there can introduce a jump.
    edge_init_use_dist : bool, optional
        Project distances directly without activation instead of using the
        radial environment feature and activation.
    use_exp_switch : bool, optional
        Use :func:`~deepmd.dpmodel.neighbor.environment.matrix.compute_exp_sw`. It clips
        distances before evaluating the switch. Choose each transition scale
        so the weight is negligible at its cutoff. Neighbor selection
        determines which edges and angles participate.
    use_dynamic_sel : bool, optional
        Skip empty slots in the neighbor-list path. Both paths adjust
        normalization using ``sel_reduce_factor`` and retain the edge and angle
        limits. Requires ``smooth_edge_update=True``.
    sel_reduce_factor : float, optional
        With dynamic selection, divide both capacities by this factor for
        message normalization.
    sequential_update : bool, optional
        Apply edge self, angle self, angle-to-edge and node updates in that
        order, using the most recent features. Requires ``update_angle=True``
        and ``update_style='res_residual'``.
    """

    n_dim: int = 128
    e_dim: int = 64
    a_dim: int = 64
    nlayers: int = 6
    e_rcut: float = 6.0
    e_rcut_smth: float = 5.0
    e_sel: int = 120
    a_rcut: float = 4.0
    a_rcut_smth: float = 3.5
    a_sel: int = 20
    a_compress_rate: int = 0
    a_compress_e_rate: int = 1
    a_compress_use_split: bool = False
    n_multi_edge_message: int = 1
    axis_neuron: int = 4
    update_angle: bool = True
    update_style: str = "res_residual"
    update_residual: float = 0.1
    update_residual_init: str = "const"
    fix_stat_std: float = 0.3
    skip_stat: dataclasses.InitVar[bool] = False
    optim_update: bool = True
    smooth_edge_update: bool = False
    edge_init_use_dist: bool = False
    use_exp_switch: bool = False
    use_dynamic_sel: bool = False
    sel_reduce_factor: float = 10.0
    sequential_update: bool = False

    def __post_init__(self, skip_stat: bool) -> None:
        if skip_stat:
            self.fix_stat_std = 0.3
        validate_repflow(self)


@BaseDescriptor._register_builtin("dpa3")
class DescrptDPA3(ProjectedTypeDescriptor):
    """The DPA3 descriptor [1]_.

    RepFlow updates node, edge and optional angle features. The descriptor
    has ``n_dim`` channels, plus ``tebd_dim`` when ``concat_output_tebd`` is
    enabled. The edge features generate ``e_dim`` rotation basis vectors.

    Parameters
    ----------
    ntypes : int
        Number of element types.
    repflow : RepFlowArgs or dict
        RepFlow widths, neighborhoods and update rules.
    concat_output_tebd : bool, optional
        Append each atom's type embedding to its node features.
    activation_function : str, optional
        Activation used in RepFlow.
    precision : str, optional
        Numeric precision for the embedding network.
    exclude_types : list[list[int]], optional
        Type pairs omitted from message passing.
    env_protection : float, optional
        Offset added to distance denominators in the environment matrix.
    trainable : bool, optional
        Train the type and electronic embeddings and the RepFlow projections.
        Residual scales in ``res_residual`` mode remain trainable and start at
        zero when these weights are frozen.
    seed : int or list[int], optional
        Random seed for parameter initialization.
    use_econf_tebd : bool, optional
        Initialize type features from electronic configurations.
    use_tebd_bias : bool, optional
        Include a bias in the type embedding layer.
    use_loc_mapping : bool, optional
        Remap neighbor indices to local rows before the first layer. Disable
        this option for graph inference with inter-rank halo exchange.
    type_map : list[str], optional
        Element names in type order.
    add_chg_spin_ebd : bool, optional
        Condition node embeddings on frame charge and spin multiplicity.
    default_chg_spin : list[float], optional
        Default pair for ``call_graph``, which can also broadcast one explicit
        pair across frames. With conditioning enabled, ``call`` requires an
        explicit pair per frame.

    References
    ----------
    .. [1] Zhang, D., Peng, A., Cai, C. et al. Graph neural
       network model for the era of large atomistic models.
       arXiv preprint arXiv:2506.01686 (2025).
    """

    shared_levels = DESCRIPTOR_SHARING["dpa3"]

    def supports_ranked_neighbors(self) -> bool:
        """Evaluate a distance-ranked mixed neighborhood."""
        return True

    def __init__(
        self,
        ntypes: int,
        repflow: RepFlowArgs | dict,
        concat_output_tebd: bool = False,
        activation_function: str = "silu",
        precision: str = "float64",
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        use_econf_tebd: bool = False,
        use_tebd_bias: bool = False,
        use_loc_mapping: bool = True,
        type_map: list[str] | None = None,
        add_chg_spin_ebd: bool = False,
        default_chg_spin: list[float] | None = None,
    ) -> None:
        super().__init__()

        options = RepFlowArgs.deserialize(repflow, name="repflow")
        self.activation_function = activation_function
        self.repflows = DescrptBlockRepflows(
            **options.serialize(),
            ntypes=ntypes,
            activation_function=activation_function,
            use_loc_mapping=use_loc_mapping,
            exclude_types=exclude_types,
            env_protection=env_protection,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )

        self.use_econf_tebd = use_econf_tebd
        self.add_chg_spin_ebd = add_chg_spin_ebd
        self.default_chg_spin = (
            None
            if default_chg_spin is None
            else validate_charge_state(default_chg_spin)
        )
        self.use_tebd_bias = use_tebd_bias
        self.use_loc_mapping = use_loc_mapping
        self.type_map = type_map
        self.tebd_dim = self.repflows.n_dim
        self.type_embedding = TypeEmbedNet(
            ntypes=ntypes,
            neuron=[self.tebd_dim],
            padding=True,
            activation_function="Linear",
            precision=precision,
            use_econf_tebd=self.use_econf_tebd,
            use_tebd_bias=use_tebd_bias,
            type_map=type_map,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        self.concat_output_tebd = concat_output_tebd
        self.precision = precision

        if self.add_chg_spin_ebd:
            self.cs_activation_fn = get_activation_fn(activation_function)
            self.chg_embedding = TypeEmbedNet(
                ntypes=CHARGE_TABLE_ROWS,
                neuron=[self.tebd_dim],
                padding=True,
                activation_function="Linear",
                precision=precision,
                seed=child_seed(seed, 3),
                trainable=trainable,
            )
            self.spin_embedding = TypeEmbedNet(
                ntypes=MULTIPLICITY_TABLE_ROWS,
                neuron=[self.tebd_dim],
                padding=True,
                activation_function="Linear",
                precision=precision,
                seed=child_seed(seed, 4),
                trainable=trainable,
            )
            self.mix_cs_mlp = NativeLayer(
                2 * self.tebd_dim,
                self.tebd_dim,
                precision=precision,
                seed=child_seed(seed, 5),
                trainable=trainable,
            )
        else:
            self.chg_embedding = None
            self.spin_embedding = None
            self.mix_cs_mlp = None

        self.env_protection = env_protection
        self.trainable = trainable

        self.ntypes = ntypes

    def condition_tables(self) -> tuple[Array, ...]:
        if self.chg_embedding is None:
            return ()
        return (
            self.chg_embedding.embedding_net[0].w,
            self.spin_embedding.embedding_net[0].w,
        )

    def type_inputs(self) -> tuple[bool, tuple[()]]:
        return True, ()

    def response_layers(self, graph: NeighborGraph, atype: Array) -> tuple[Array, ...]:
        """RepFlow reads neighboring node features once per update."""
        block = self.repflows
        return (
            self._response_masks(graph, atype, block.emask, (block.get_rcut(),))
            * block.nlayers
        )

    def get_rcut(self) -> float:
        """Return the neighbor cutoff in Å."""
        return self.repflows.get_rcut()

    def get_dim_chg_spin(self) -> int:
        """Returns the dimension of charge_spin input."""
        return 2 if self.add_chg_spin_ebd else 0

    def has_chg_spin_ebd(self) -> bool:
        """Return whether a frame charge/spin condition is configured."""
        return self.add_chg_spin_ebd

    def get_default_chg_spin(self) -> list[float] | None:
        """Returns the default charge_spin values."""
        return self.default_chg_spin

    def get_rcut_smth(self) -> float:
        """Return the smoothing radius in Å."""
        return self.repflows.get_rcut_smth()

    def get_sel(self) -> list[int]:
        """Return the mixed-type neighbor capacity."""
        return self.repflows.get_sel()

    def supports_graph_vacuum(self) -> bool:
        """Isolated atoms have zero edge and angle contributions."""
        return True

    def get_ntypes(self) -> int:
        """Return the number of element types."""
        return self.ntypes

    def get_type_map(self) -> list[str] | None:
        """Return the element names in type order, when available."""
        return self.type_map

    def get_dim_out(self) -> int:
        """Return the width of the node features."""
        ret = self.repflows.dim_out
        if self.concat_output_tebd:
            ret += self.tebd_dim
        return ret

    def get_dim_emb(self) -> int:
        """Returns the embedding dimension of this descriptor."""
        return self.repflows.dim_emb

    def mixed_types(self) -> bool:
        """Use one neighbor list for all species."""
        return True

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.repflows.has_message_passing()

    def uses_multihop_geometry(self) -> bool:
        """Neighbor messages contain geometry only after the first layer."""
        return self.repflows.nlayers > 1

    def has_message_passing_across_ranks(self) -> bool:
        """Return whether each RepFlow layer exchanges halo features."""
        return self.repflows.has_message_passing_across_ranks()

    def supports_edge_parallel(self) -> bool:
        """A local owner map cannot route the features of remote centers."""
        return not self.has_message_passing() or self.has_message_passing_across_ranks()

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return True

    def get_env_protection(self) -> float:
        """Return the distance offset in the environment matrix."""
        return self.repflows.get_env_protection()

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Read the ordered exclusions from the active environment mask."""
        return self.repflows.exclude_types

    def _environment_blocks(self) -> tuple[DescrptBlockRepflows]:
        return (self.repflows,)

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
        source = (
            model_with_new_type_stat.repflows
            if model_with_new_type_stat is not None and any(i < 0 for i in remap_index)
            else None
        )
        self.repflows.remap_types(remap_index, pairs, source)

    @property
    def dim_out(self) -> int:
        return self.get_dim_out()

    @property
    def dim_emb(self) -> int:
        """Return the number of rotation basis vectors."""
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """Fit the RepFlow environment statistics from samples or a lazy sampler."""
        self.repflows.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: list[Array],
        stddev: list[Array],
    ) -> None:
        """Update mean and stddev for descriptor."""
        self.repflows.set_stat_mean_and_stddev(mean[0], stddev[0])

    def get_stat_mean_and_stddev(self) -> tuple[list[Array], list[Array]]:
        """Get mean and stddev for descriptor."""
        mean, stddev = self.repflows.get_stat_mean_and_stddev()
        return [mean], [stddev]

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
        """Evaluate RepFlow with explicit neighbor slots.

        Parameters
        ----------
        coord_ext
            Extended coordinates with shape (nf, nall * 3) or (nf, nall, 3).
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor indices with shape (nf, nloc, nnei).
        mapping
            Local owner of each extended atom, with shape (nf, nall).
            An image without an owner in its frame contributes no edge
            or angular messages.
        comm_dict
            Reserved for graph communication. Pass a row exchange to
            ``call_graph`` for inter-rank messages.
        charge_spin
            Supply charge and spin multiplicity with shape (nf, 2) when
            conditioning is enabled.

        Returns
        -------
        node_ebd
            Node features with shape (nf, nloc, dim_out).
        rot_mat
            Rotation basis with shape (nf, nloc, e_dim, 3).
        edge_ebd
            Edge features with shape (nf, nloc, nnei, e_dim) or (E, e_dim)
            for the E occupied slots with dynamic selection.
        h2
            Pair vectors with shape (nf, nloc, nnei, 3) or (E, 3).
        sw
            Switch weights with shape (nf, nloc, nnei) or (E,).
        """
        del fparam
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        nloc = nlist.shape[1]
        types = xp_take_first_n(atype_ext, 1, nloc)
        node_input = take_type_embedding(self.type_embedding(), types)

        if self.add_chg_spin_ebd:
            if charge_spin is None:
                raise ValueError("Explicit DPA3 neighbor slots require `charge_spin`.")
            sys_cs_embd = self._charge_spin_embedding(charge_spin)
            node_input = node_input + xp.expand_dims(sys_cs_embd, axis=1)

        node_ebd, edge_ebd, h2, rot_mat, sw = self.repflows(
            nlist,
            coord_ext,
            atype_ext,
            node_input,
            mapping,
            comm_dict=comm_dict,
        )
        if self.concat_output_tebd:
            node_ebd = xp.concat([node_ebd, node_input], axis=-1)
        return node_ebd, rot_mat, edge_ebd, h2, sw

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        charge_spin: Array | None = None,
        *,
        gather: Callable = xp_take_rows,
    ) -> GraphFeatures:
        """Evaluate RepFlow on a distance-ordered, bounded neighbor graph.

        Parameters
        ----------
        graph
            Graph after mixed neighbor selection and model pair exclusions.
            Periodic images share their owner's node index and retain their
            individual displacements.
        atype
            Node types with shape (N,), including halo nodes.
        type_embedding
            Optional type table with shape (ntypes + 1, tebd_dim).
        comm_dict
            Communication metadata for exchanging node states between ranks.
        charge_spin
            Charge and spin multiplicity with shape (nf, 2). A single pair
            broadcasts to all frames. Omission uses the configured default.

        Returns
        -------
        GraphFeatures
            Node invariants with shape (N, dim_out) and rotation matrices
            with shape (N, dim_emb, 3).
        """
        xp = array_api_compat.array_namespace(graph.edge_vec, atype)
        if type_embedding is None:
            type_embedding = self.type_embedding()
        node_input = take_type_embedding(type_embedding, atype)
        if self.add_chg_spin_ebd:
            states = canonicalize_charge_spin(
                charge_spin,
                self.default_chg_spin,
                nf=graph.n_node.shape[0],
                ref=node_input,
                cast=False,
            )
            frame = frame_id_from_n_node(graph.n_node, n_total=atype.shape[0])
            node_input = node_input + xp.take(
                self._charge_spin_embedding(states), frame, axis=0
            )

        node_ebd, rot_mat = self.repflows(
            graph, atype, node_input, comm_dict=comm_dict, gather=gather
        )
        if self.concat_output_tebd:
            node_ebd = xp.concat([node_ebd, node_input], axis=-1)
        return GraphFeatures.for_fitting(node_ebd, rot_mat)

    @torch.autocast("cuda", enabled=False)
    def _charge_spin_embedding(self, charge_spin: Array) -> Array:
        """Project the per-frame charge and spin condition."""
        xp = array_api_compat.array_namespace(charge_spin)
        assert self.chg_embedding is not None
        assert self.spin_embedding is not None
        chg_tebd = self.chg_embedding()
        spin_tebd = self.spin_embedding()
        charge, spin = frame_table_indices(charge_spin)
        chg_ebd = xp.take(chg_tebd, charge, axis=0)
        spin_ebd = xp.take(spin_tebd, spin, axis=0)
        cs_cat = xp.concat([chg_ebd, spin_ebd], axis=-1)
        return self.cs_activation_fn(self.mix_cs_mlp(cs_cat))

    @property
    def repflow_args(self) -> RepFlowArgs:
        """Snapshot the settings bound to the active message-passing block."""
        return RepFlowArgs(
            **{
                field.name: getattr(self.repflows, field.name)
                for field in dataclasses.fields(RepFlowArgs)
            }
        )

    def structure_signature(self) -> dict:
        """Return the DPA3 configuration independently of learned tensors."""
        return {
            "ntypes": self.ntypes,
            "repflow_args": self.repflow_args.serialize(),
            "concat_output_tebd": self.concat_output_tebd,
            "activation_function": self.activation_function,
            "precision": self.precision,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "trainable": self.trainable,
            "use_econf_tebd": self.use_econf_tebd,
            "use_tebd_bias": self.use_tebd_bias,
            "use_loc_mapping": self.use_loc_mapping,
            "add_chg_spin_ebd": self.add_chg_spin_ebd,
            "default_chg_spin": self.default_chg_spin,
            "type_map": self.type_map,
        }

    def serialize(self) -> dict:
        repflows = self.repflows
        data = {
            "@class": "Descriptor",
            "type": "dpa3",
            "@version": 2,
            **self.structure_signature(),
            "type_embedding": self.type_embedding.serialize(),
        }
        if self.add_chg_spin_ebd:
            data["chg_embedding"] = self.chg_embedding.serialize()
            data["spin_embedding"] = self.spin_embedding.serialize()
            data["mix_cs_mlp"] = self.mix_cs_mlp.serialize()
        data["repflow_variable"] = {
            **repflows._serialize_variables(),
            "env_mat": repflows.env_mat_edge.serialize(),
        }
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA3":
        data = data.copy()
        version = data.pop("@version")
        check_version_compatibility(version, 2, 1)
        data.pop("@class")
        data.pop("type")
        repflow_variable = data.pop("repflow_variable")
        type_embedding = data.pop("type_embedding")
        condition = {
            name: data.pop(name, None)
            for name in ("chg_embedding", "spin_embedding", "mix_cs_mlp")
        }
        if data.get("add_chg_spin_ebd"):
            missing = [name for name, value in condition.items() if value is None]
            if missing:
                raise ValueError(f"Missing DPA3 charge and spin weights: {missing}.")
        data["repflow"] = data.pop("repflow_args")
        obj = cls(**data)
        obj.type_embedding = TypeEmbedNet.deserialize(type_embedding)

        if obj.add_chg_spin_ebd:
            obj.chg_embedding = TypeEmbedNet.deserialize(condition["chg_embedding"])
            obj.spin_embedding = TypeEmbedNet.deserialize(condition["spin_embedding"])
            obj.mix_cs_mlp = restore_projection(
                obj.mix_cs_mlp, condition["mix_cs_mlp"], "mix_cs_mlp"
            )

        obj.repflows._restore_variables(repflow_variable)
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: "CapacityResolver") -> dict:
        """Resolve the edge and angle capacities at their respective cutoffs."""
        options = config["repflow"].copy()
        flow = selector.child("repflow")
        for cutoff, capacity in (("e_rcut", "e_sel"), ("a_rcut", "a_sel")):
            options[capacity] = flow.capacity(
                options, mixed_type=True, field=capacity, cutoff=cutoff
            )
        return {**config, "repflow": options}
