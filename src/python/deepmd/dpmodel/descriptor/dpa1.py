# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 type embeddings, neighborhood selection and atomic features."""

import warnings
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    Optional,
)

import array_api_compat

from deepmd.data.paths import (
    DPPath,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_first_n,
)
from deepmd.dpmodel.compression.tables import (
    build_tables,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_points,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
    take_type_embedding,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    cast_precision,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .attention import (
    DescrptBlockSeAtten,
    attention_tables,
    load_attention_tables,
    serialize_attention_tables,
)
from .base_descriptor import (
    BaseDescriptor,
    SelectableDescriptor,
)
from .features import (
    GraphFeatures,
)
from .se import (
    refresh_type_table,
    remap_type_embedding,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )


@BaseDescriptor.register("se_atten")
class DescrptDPA1(SelectableDescriptor):
    r"""DPA1 descriptor with a type embedding and neighbor attention [1]_.

    For center :math:`i`, let :math:`N_c` denote the configured capacity
    and :math:`\mathcal{R}^i` the normalized environment matrix
    for ``lmax=1``. Higher degrees append the weighted angular channels of
    :func:`~deepmd.dpmodel.descriptor.attention.build_dpa1_moment_basis`.
    The descriptor contracts the attention output :math:`\hat{\mathcal{G}}^i`
    and its first ``axis_neuron`` channels:

    .. math::
        \mathcal{D}^i = \frac{1}{N_c^2}(\hat{\mathcal{G}}^i)^T
        \mathcal{R}^i (\mathcal{R}^i)^T \hat{\mathcal{G}}^i_<.

    Each :class:`~deepmd.dpmodel.descriptor.attention.NeighborGatedAttentionLayer`
    returns ``LayerNorm(H + Attention(H))``. The logit multiplier is
    :math:`1/\sqrt{d\,s}`, where :math:`d` is the single head's width
    and :math:`s` is ``scaling_factor``. A specified ``temperature`` replaces
    this multiplier. See :class:`~deepmd.dpmodel.descriptor.attention.GatedAttentionLayer`
    for the cutoff switch and angular weights.

    Parameters
    ----------
    rcut: float
            The cut-off radius :math:`r_c`
    rcut_smth: float
            From where the environment matrix should be smoothed :math:`r_s`
    sel : list[int], int
            All atom types share one neighbor limit. A list contributes
            its sum. Ranked neighborhoods truncate at this capacity while
            full graphs use it only for normalization.
    ntypes : int
            Number of element types
    neuron : list[int]
            Widths of the embedding layers.
    axis_neuron: int
            Number of the axis neuron :math:`M_2` (number of columns of the sub-matrix of the embedding matrix)
    tebd_dim: int
            Dimension of the type embedding
    tebd_input_mode: str
            The input mode of the type embedding. Supported modes are ["concat", "strip"].
            - "concat": Concatenate the type embedding with the smoothed radial information as the union input for the embedding network.
            - "strip": Use a separated embedding network for the type embedding and combine the output with the radial embedding network output.
    resnet_dt: bool
            Time-step `dt` in the resnet construction:
            y = x + dt * \phi (Wx + b)
    trainable: bool
            Whether to train the descriptor weights.
    trainable_ln: bool
            Whether to use trainable shift and scale weights in layer normalization.
    ln_eps: float, Optional
            The epsilon value for layer normalization.
    type_one_side: bool
            If 'False', type embeddings of both neighbor and central atoms are considered.
            If 'True', only type embeddings of neighbor atoms are considered.
            Default is 'False'.
    attn: int
            Hidden dimension of the attention vectors
    attn_layer: int
            Number of attention layers
    attn_dotr: bool
            If dot the angular gate to the attention weights
    attn_mask: bool
            Whether to mask the diagonal of the attention weights.
            Only ``False`` is supported.
    exclude_types : list[list[int]]
            Type pairs excluded from the attention neighborhood.
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    set_davg_zero: bool
            Set the shift of embedding net input to zero.
    activation_function: str
            Activation function of the embedding network.
    precision: str
            Precision of the embedding network parameters.
    scaling_factor: float
            Factor in the denominator of the logit multiplier.
    normalize: bool
            Whether to normalize the hidden vectors in attention weights calculation.
    temperature: float
            If not None, the scaling of attention weights is `temperature` itself.
    smooth_type_embedding: bool
            Whether to use smooth process in attention weights calculation.
    concat_output_tebd: bool
            Whether to concat type embedding at the output of the descriptor.
    stripped_type_embedding: bool, Optional
            (Deprecated, kept only for compatibility.)
            Whether to strip the type embedding into a separate embedding network.
            Setting this parameter to `True` is equivalent to setting `tebd_input_mode` to 'strip'.
            Setting it to `False` is equivalent to setting `tebd_input_mode` to 'concat'.
            The default value is `None`, which means the `tebd_input_mode` setting will be used instead.
    use_econf_tebd: bool, Optional
            Whether to use electronic configuration type embedding.
    use_tebd_bias : bool, Optional
            Whether to use bias in the type embedding layer.
    type_map: list[str], Optional
            Element names in type-map order.
    lmax: int
            Maximum angular degree of the Cartesian moment basis. Supported
            values are 1 through 4.
    spin
            The descriptor accepts only ``None``.

    References
    ----------
    .. [1] Duo Zhang, Hangrui Bi, Fu-Zhi Dai, Wanrun Jiang, Linfeng Zhang, and Han Wang. 2022.
       DPA-1: Pretraining of Attention-based Deep Potential Model for Molecular Simulation.
       arXiv preprint arXiv:2208.08236.
    """

    _block_cls = DescrptBlockSeAtten
    shared_levels = (0, 1)
    _type_embedding_cls = TypeEmbedNet
    _tabulate_points = staticmethod(tabulate_points)

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: list[int] | int,
        ntypes: int,
        neuron: list[int] = [25, 50, 100],
        axis_neuron: int = 8,
        tebd_dim: int = 8,
        tebd_input_mode: str = "concat",
        resnet_dt: bool = False,
        trainable: bool = True,
        type_one_side: bool = False,
        attn: int = 128,
        attn_layer: int = 2,
        attn_dotr: bool = True,
        attn_mask: bool = False,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        set_davg_zero: bool = False,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float | None = 1e-5,
        smooth_type_embedding: bool = True,
        concat_output_tebd: bool = True,
        spin: None = None,
        stripped_type_embedding: bool | None = None,
        use_econf_tebd: bool = False,
        use_tebd_bias: bool = False,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        lmax: int = 1,
    ) -> None:
        if stripped_type_embedding is not None:
            tebd_input_mode = "strip" if stripped_type_embedding else "concat"
        if spin is not None:
            raise NotImplementedError("DPA1 requires spin=None.")
        if ln_eps is None:
            ln_eps = 1e-5

        self.se_atten = self._block_cls(
            rcut,
            rcut_smth,
            sel,
            ntypes,
            neuron=neuron,
            axis_neuron=axis_neuron,
            tebd_dim=tebd_dim,
            tebd_input_mode=tebd_input_mode,
            set_davg_zero=set_davg_zero,
            attn=attn,
            attn_layer=attn_layer,
            attn_dotr=attn_dotr,
            attn_mask=attn_mask,
            activation_function=activation_function,
            precision=precision,
            resnet_dt=resnet_dt,
            scaling_factor=scaling_factor,
            normalize=normalize,
            temperature=temperature,
            smooth=smooth_type_embedding,
            type_one_side=type_one_side,
            exclude_types=exclude_types,
            env_protection=env_protection,
            trainable_ln=trainable_ln,
            ln_eps=ln_eps,
            seed=child_seed(seed, 0),
            trainable=trainable,
            lmax=lmax,
        )
        self.use_econf_tebd = use_econf_tebd
        self.use_tebd_bias = use_tebd_bias
        self.type_map = type_map
        self.type_embedding = self._type_embedding_cls(
            ntypes=ntypes,
            neuron=[tebd_dim],
            padding=True,
            activation_function="Linear",
            precision=precision,
            use_econf_tebd=use_econf_tebd,
            use_tebd_bias=use_tebd_bias,
            type_map=type_map,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.tebd_dim = tebd_dim
        self.concat_output_tebd = concat_output_tebd
        self.trainable = trainable
        self.precision = precision
        self.type_embd_data = None
        self.geo_compress = False
        self.compress = False

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.se_atten.get_rcut()

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.se_atten.get_rcut_smth()

    def get_sel(self) -> list[int]:
        """Return the capacities whose sum limits the mixed neighborhood."""
        return self.se_atten.get_sel()

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.se_atten.get_ntypes()

    def get_type_map(self) -> list[str] | None:
        """Return the element names in type-index order, if available."""
        return self.type_map

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        ret = self.se_atten.get_dim_out()
        if self.concat_output_tebd:
            ret += self.tebd_dim
        return ret

    def get_dim_emb(self) -> int:
        return self.se_atten.dim_emb

    def mixed_types(self) -> bool:
        """All atom types share one neighbor list."""
        return self.se_atten.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.se_atten.has_message_passing()

    def graph_edge_dtype(self) -> str:
        """Accept single-precision edges for radial tables in that precision."""
        mean = self.se_atten.mean
        xp = array_api_compat.array_namespace(mean)
        if self.geo_compress and mean.dtype == xp.float32:
            return "float32"
        return "float64"

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether external neighbor rows require sorting by distance."""
        return self.se_atten.need_sorted_nlist_for_lower()

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.se_atten.get_env_protection()

    def get_numb_attn_layer(self) -> int:
        """Returns the number of se_atten attention layers."""
        return self.se_atten.attn_layer

    def supports_graph_lower(self) -> bool:
        """Both embedding modes can operate on the full neighborhood."""
        return True

    @property
    def dim_out(self) -> int:
        return self.get_dim_out()

    @property
    def dim_emb(self) -> int:
        return self.get_dim_emb()

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """Estimate the attention block's environment statistics on demand."""
        return self.se_atten.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: Array,
        stddev: Array,
    ) -> None:
        """Update mean and stddev for descriptor."""
        self.se_atten.set_stat_mean_and_stddev(mean, stddev)

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Get mean and stddev for descriptor."""
        return self.se_atten.get_stat_mean_and_stddev()

    def _environment_blocks(self) -> tuple[DescrptBlockSeAtten]:
        return (self.se_atten,)

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["DescrptDPA1"] = None,
    ) -> None:
        """Remap statistics and rebuild compressed single-type or pair gates."""
        remap_type_embedding(self, type_map, self.se_atten, model_with_new_type_stat)

    @cast_precision
    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        fparam: Array | None = None,
        comm_dict: dict | None = None,
        charge_spin: Array | None = None,
    ) -> tuple[Array, Array, None, None, Array]:
        """Evaluate all slots of an explicit mixed neighbor list.

        Parameters
        ----------
        coord_ext
            Extended atomic coordinates with shape (nf, nall, 3) or (nf, nall * 3).
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor indices with shape (nf, nloc, nnei). Padding slots retain
            their normalized environment rows.
        mapping
            Optional ghost-to-local indices. This descriptor reads the extended
            types directly and does not require the mapping.

        Returns
        -------
        descriptor
            Invariants with shape (nf, nloc, dim_out).
        gr
            Equivariant rotation matrix with shape (nf, nloc, ng, 3).
        g2
            ``None`` for this descriptor.
        h2
            ``None`` for this descriptor.
        sw
            Smooth switch values with shape (nf, nloc, nnei, 1).
        """
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        type_embedding = self.type_embedding()
        atype_embd_ext = take_type_embedding(type_embedding, atype_ext)
        grrg, _, _, rot_mat, sw = self.se_atten(
            nlist,
            coord_ext,
            atype_ext,
            atype_embd_ext,
            mapping=None,
            type_embedding=type_embedding,
            compression=attention_tables(self),
        )
        if self.concat_output_tebd:
            atype_embd = xp_take_first_n(atype_embd_ext, 1, nlist.shape[1])
            grrg = xp.concat([grrg, atype_embd], axis=-1)
        return grrg, rot_mat, None, None, sw

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        static_nnei: int | None = None,
        comm_dict: dict | None = None,
    ) -> GraphFeatures:
        """Evaluate the attention block and optional type features on a flat node axis.

        The switch weights are internal to the graph calculation. Only an
        explicit neighbor list exposes one switch value per slot.

        Notes
        -----
        A selected graph retains the ranks of model-excluded neighbors as
        vacant slots. Ordinary attention masks missing keys. In smooth
        attention each missing key contributes
        ``exp(-attnw_shift)`` to the softmax denominator. A full graph attends
        over the physical keys alone. A shape-static layout already contains
        its padding keys explicitly.

        Parameters
        ----------
        graph
            A :class:`~deepmd.dpmodel.neighbor.graph.NeighborGraph`.
        atype
            Local atom types with shape (N,), where ``N = sum(n_node)``.
        type_embedding
            Type table with shape (ntypes_with_padding, tebd_dim).
        static_nnei
            Width of an explicitly padded, center-major graph when present.
        comm_dict
            Unused. A single attention block needs no cross-rank messages.

        Returns
        -------
        GraphFeatures
            Invariants with shape (N, dim_out) and the fitting rotation
            matrix with shape (N, ng, 3).
        """
        xp = array_api_compat.array_namespace(graph.edge_vec)
        dev = array_api_compat.device(graph.edge_vec)
        edge_dtype = graph.edge_vec.dtype
        graph = self._cast_graph_edges(graph, xp)
        if type_embedding is None:
            type_embedding = self.graph_type_embedding_table()
        slots = None
        if graph.selection is not None:
            slots = mixed_slots(
                graph,
                atype.shape[0],
                preserve_holes=not self.need_sorted_nlist_for_lower(),
            )
        grrg, rot_mat = self.se_atten(
            graph,
            atype,
            type_embedding=type_embedding,
            static_nnei=static_nnei,
            slots=slots,
            compression=attention_tables(self),
        )
        if self.concat_output_tebd:
            # The embedding table already resides on the model device.
            # Converting it with xp.asarray would detach its gradients on Torch.
            atype_local = xp.asarray(atype, device=dev)
            atype_embd = take_type_embedding(type_embedding, atype_local)
            grrg = xp.concat([grrg, atype_embd], axis=-1)
        return self._graph_features(graph, grrg, rot_mat, edge_dtype)

    def compression_needs_min_nbor_dist(self) -> bool:
        """Only the radial table depends on the minimum neighbor distance."""
        return self.se_atten.tabulates_radial_embedding()

    def validate_compression(self) -> None:
        """Check the tabulation prerequisites without binding weights."""
        if self.compress:
            raise ValueError("Compression is already enabled.")
        self.se_atten.validate_compression(check_exclusions=True)

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Enable descriptor compression.

        For DPA-1, compression is available for stripped type embeddings. The
        type gate is precomputed for every pair. The radial embedding uses a
        spline table only when the descriptor has no attention layers.
        """
        self.validate_compression()

        if self.compression_needs_min_nbor_dist():
            self.compress_data, self.compress_info = build_tables(
                self.se_atten,
                min_nbor_dist,
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
            )
            self.geo_compress = True
        else:
            warnings.warn(
                "When attn_layer > 0, only type embedding is compressed.",
                UserWarning,
                stacklevel=2,
            )

        self.compress = True
        refresh_type_table(self, self.se_atten)

    def _type_options(self) -> dict:
        return {
            "concat_output_tebd": self.concat_output_tebd,
            "use_econf_tebd": self.use_econf_tebd,
            "use_tebd_bias": self.use_tebd_bias,
            "type_map": self.type_map,
            "trainable": self.trainable,
            "spin": None,
        }

    def structure_signature(self) -> dict:
        """Include the type embedding and the block consuming it."""
        return {**self.se_atten.structure_signature(), **self._type_options()}

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        # The descriptor record stores the attention block inline, with a
        # separate version and an explicit name for type-gate smoothing.
        data = self.se_atten.serialize()
        data["@class"] = "Descriptor"
        data["@version"] = 4 if self.se_atten.lmax != 1 else (3 if self.compress else 2)
        data["smooth_type_embedding"] = data.pop("smooth")
        data.update(
            self._type_options(), type_embedding=self.type_embedding.serialize()
        )
        if self._graph_lower_disabled:
            data["@variables"]["graph_lower_disabled"] = True
        if self.compress:
            data["compress"] = serialize_attention_tables(self)
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA1":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 4, 1)
        data.pop("@class")
        data.pop("type")
        bounded = data["@variables"].get("graph_lower_disabled", False)
        state = cls._block_cls.pop_state(data)
        type_embedding = data.pop("type_embedding")
        compress = data.pop("compress", None)
        # Version 1 type embeddings always include the bias.
        data.setdefault("use_tebd_bias", True)
        data.setdefault("lmax", 1)
        obj = cls(**data)

        if bounded:
            obj.disable_graph_lower()
        obj.se_atten.restore_state(*state)
        obj.type_embedding = cls._type_embedding_cls.deserialize(type_embedding)
        if compress is not None:
            load_attention_tables(obj, compress)
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve the total attention neighborhood capacity."""
        sel = selector.capacity(config, mixed_type=True)
        return {**config, "sel": sel}
