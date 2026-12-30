# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 type embeddings, neighborhood selection and atomic features."""

import dataclasses
import warnings
from collections.abc import (
    Callable,
)
from typing import (
    TYPE_CHECKING,
    NoReturn,
    Optional,
)

import array_api_compat

from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_pair_exclude_types,
)
from deepmd.dpmodel import (
    DEFAULT_PRECISION,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_first_n,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.common import (
    cast_precision,
    get_xp_precision,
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
    remap_type_rows,
    take_type_embedding,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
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
)
from .descriptor import (
    extend_descrpt_stat,
)
from .features import (
    GraphFeatures,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.update_sel import (
        UpdateSel,
    )


@BaseDescriptor.register("se_atten")
class DescrptDPA1(BaseDescriptor):
    r"""Attention-based descriptor which is proposed in the pretrainable DPA-1[1] model.

    This descriptor, :math:`\mathcal{D}^i \in \mathbb{R}^{M \times M_{<}}`, is given by

    .. math::
        \mathcal{D}^i = \frac{1}{N_c^2}(\hat{\mathcal{G}}^i)^T \mathcal{R}^i (\mathcal{R}^i)^T \hat{\mathcal{G}}^i_<,

    where :math:`\hat{\mathcal{G}}^i` represents the embedding matrix:math:`\mathcal{G}^i`
    after additional self-attention mechanism and :math:`\mathcal{R}^i` is defined by the full case in the se_e2_a descriptor.
    Note that we obtain :math:`\mathcal{G}^i` using the type embedding method by default in this descriptor.

    To perform the self-attention mechanism, the queries :math:`\mathcal{Q}^{i,l} \in \mathbb{R}^{N_c\times d_k}`,
    keys :math:`\mathcal{K}^{i,l} \in \mathbb{R}^{N_c\times d_k}`,
    and values :math:`\mathcal{V}^{i,l} \in \mathbb{R}^{N_c\times d_v}` are first obtained:

    .. math::
        \left(\mathcal{Q}^{i,l}\right)_{j}=Q_{l}\left(\left(\mathcal{G}^{i,l-1}\right)_{j}\right),

    .. math::
        \left(\mathcal{K}^{i,l}\right)_{j}=K_{l}\left(\left(\mathcal{G}^{i,l-1}\right)_{j}\right),

    .. math::
        \left(\mathcal{V}^{i,l}\right)_{j}=V_{l}\left(\left(\mathcal{G}^{i,l-1}\right)_{j}\right),

    where :math:`Q_{l}`, :math:`K_{l}`, :math:`V_{l}` represent three trainable linear transformations
    that output the queries and keys of dimension :math:`d_k` and values of dimension :math:`d_v`, and :math:`l`
    is the index of the attention layer.
    The input embedding matrix to the attention layers,  denoted by :math:`\mathcal{G}^{i,0}`,
    is chosen as the two-body embedding matrix.

    Then the scaled dot-product attention method is adopted:

    .. math::
        A(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l}, \mathcal{V}^{i,l}, \mathcal{R}^{i,l})=\varphi\left(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l},\mathcal{R}^{i,l}\right)\mathcal{V}^{i,l},

    where :math:`\varphi\left(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l},\mathcal{R}^{i,l}\right) \in \mathbb{R}^{N_c\times N_c}` is attention weights.
    In the original attention method,
    one typically has :math:`\varphi\left(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l}\right)=\mathrm{softmax}\left(\frac{\mathcal{Q}^{i,l} (\mathcal{K}^{i,l})^{T}}{\sqrt{d_{k}}}\right)`,
    with :math:`\sqrt{d_{k}}` being the normalization temperature.
    This is slightly modified to incorporate the angular information:

    .. math::
        \varphi\left(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l},\mathcal{R}^{i,l}\right) = \mathrm{softmax}\left(\frac{\mathcal{Q}^{i,l} (\mathcal{K}^{i,l})^{T}}{\sqrt{d_{k}}}\right) \odot \hat{\mathcal{R}}^{i}(\hat{\mathcal{R}}^{i})^{T},

    where :math:`\hat{\mathcal{R}}^{i} \in \mathbb{R}^{N_c\times 3}` denotes normalized relative coordinates,
     :math:`\hat{\mathcal{R}}^{i}_{j} = \frac{\boldsymbol{r}_{ij}}{\lVert \boldsymbol{r}_{ij} \lVert}`
     and :math:`\odot` means element-wise multiplication.

    Then layer normalization is added in a residual way to finally obtain the self-attention local embedding matrix
     :math:`\hat{\mathcal{G}}^{i} = \mathcal{G}^{i,L_a}` after :math:`L_a` attention layers:[^1]

    .. math::
        \mathcal{G}^{i,l} = \mathcal{G}^{i,l-1} + \mathrm{LayerNorm}(A(\mathcal{Q}^{i,l}, \mathcal{K}^{i,l}, \mathcal{V}^{i,l}, \mathcal{R}^{i,l})).

    Parameters
    ----------
    rcut: float
            The cut-off radius :math:`r_c`
    rcut_smth: float
            From where the environment matrix should be smoothed :math:`r_s`
    sel : list[int], int
            list[int]: sel[i] specifies the maxmum number of type i atoms in the cut-off radius
            int: the total maxmum number of atoms in the cut-off radius
    ntypes : int
            Number of element types
    neuron : list[int]
            Number of neurons in each hidden layers of the embedding net :math:`\mathcal{N}`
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
            If the weights of this descriptors are trainable.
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
            The excluded pairs of types which have no interaction with each other.
            For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    env_protection: float
            Protection parameter to prevent division by zero errors during environment matrix calculations.
    set_davg_zero: bool
            Set the shift of embedding net input to zero.
    activation_function: str
            The activation function in the embedding net. Supported options are |ACTIVATION_FN|
    precision: str
            The precision of the embedding net parameters. Supported options are |PRECISION|
    scaling_factor: float
            The scaling factor of normalization in calculations of attention weights.
            If `temperature` is None, the scaling of attention weights is (N_dim * scaling_factor)**0.5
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
            A list of strings. Give the name to each type of atoms.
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
            raise NotImplementedError("old implementation of spin is not supported.")
        if attn_mask:
            raise NotImplementedError(
                "old implementation of attn_mask is not supported."
            )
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
            attn_mask=False,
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
        self._graph_lower_disabled = False

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.se_atten.get_rcut()

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.se_atten.get_rcut_smth()

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return self.se_atten.get_nsel()

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.se_atten.get_sel()

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.se_atten.get_ntypes()

    def get_type_map(self) -> list[str]:
        """Get the name to each type of atoms."""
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
        """If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        """
        return self.se_atten.mixed_types()

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor has message passing."""
        return self.se_atten.has_message_passing()

    def has_message_passing_across_ranks(self) -> bool:
        """Neighbor attention uses local edges without exchanging node features."""
        return False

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

    def uses_graph_lower(self) -> bool:
        """Return whether the descriptor uses full neighborhoods."""
        return not self._graph_lower_disabled and self.supports_graph_lower()

    def supports_graph_lower(self) -> bool:
        """Type and radial embeddings act on each edge independently of selection."""
        return self.se_atten.tebd_input_mode in ("concat", "strip")

    @property
    def uses_neighbor_slots(self) -> bool:
        """Whether the model uses a finite set of ranked neighbor slots."""
        return not self.uses_graph_lower()

    def supports_ranked_graph(self) -> bool:
        """Evaluate the same descriptor with explicit neighbor ranks."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """Only a selected graph includes the normalized vacant rows."""
        return self.uses_neighbor_slots

    def graph_type_embedding_table(self) -> Array:
        """Full type-embedding table consumed by the graph-route forward.

        Returns
        -------
        Array
            The ``(ntypes + 1, tebd_dim)`` table from ``type_embedding``.
        """
        return self.type_embedding()

    def uses_compact_edge_pairs(self) -> bool:
        """Returns whether the graph lower traces compact edge pairs.

        The transformer attention lower (``attn_layer > 0``) enumerates
        neighbor pairs via the compact ``center_edge_pairs`` realization
        (unbacked-SymInt ``nonzero``/``repeat`` sizes, ``pairs.py``);
        the factorizable lower (``attn_layer == 0``) traces with backed
        symbols only.  ``check_graph_trace_torch_version`` keys its
        torch >= 2.6 requirement on this capability.

        Returns
        -------
        bool
            Whether tracing :meth:`call_graph` runs ``center_edge_pairs``.
        """
        return self.se_atten.attn_layer > 0

    def disable_graph_lower(self) -> None:
        """Retain bounded neighbor ranks across serialization."""
        self._graph_lower_disabled = True

    def share_params(
        self, base_class: "DescrptDPA1", shared_level: int, resume: bool = False
    ) -> NoReturn:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.
        If not start from checkpoint (resume is False),
        some separated parameters (e.g. mean and stddev) will be re-calculated across different classes.
        """
        raise NotImplementedError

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
        """
        Compute the input statistics (e.g. mean and stddev) for the descriptors from packed data.

        Parameters
        ----------
        merged : Union[Callable[[], list[dict]], list[dict]]
            - list[dict]: A list of data samples from various data systems.
                Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        path : Optional[DPPath]
            The path to the stat file.

        """
        return self.se_atten.compute_input_stats(merged, path)

    def set_stat_mean_and_stddev(
        self,
        mean: Array,
        stddev: Array,
    ) -> None:
        """Update mean and stddev for descriptor."""
        self.se_atten["davg"] = mean
        self.se_atten["dstd"] = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Get mean and stddev for descriptor."""
        return self.se_atten.mean, self.se_atten.stddev

    def change_type_map(
        self,
        type_map: list[str],
        model_with_new_type_stat: Optional["DescrptDPA1"] = None,
    ) -> None:
        """Change the type related params to new ones, according to `type_map` and the original one in the model.
        If there are new types in `type_map`, statistics will be updated accordingly to `model_with_new_type_stat` for these new types.
        """
        assert self.type_map is not None, (
            "'type_map' must be defined when performing type changing!"
        )
        remap_index, has_new_type = get_index_between_two_maps(self.type_map, type_map)
        obj = self.se_atten
        obj.ntypes = len(type_map)
        self.type_map = type_map
        self.type_embedding.change_type_map(type_map=type_map)
        obj.reinit_exclude(map_pair_exclude_types(obj.exclude_types, remap_index))
        if has_new_type:
            # the avg and std of new types need to be updated
            extend_descrpt_stat(
                obj,
                type_map,
                des_with_stat=model_with_new_type_stat.se_atten
                if model_with_new_type_stat is not None
                else None,
            )
        obj["davg"] = remap_type_rows(obj["davg"], remap_index)
        obj["dstd"] = remap_type_rows(obj["dstd"], remap_index)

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
        nf, nloc = nlist.shape[:2]
        nall = xp.reshape(coord_ext, (nf, -1)).shape[1] // 3
        type_embedding = self.type_embedding()
        # nf x nall x tebd_dim
        atype_embd_ext = xp.reshape(
            take_type_embedding(type_embedding, xp.reshape(atype_ext, (-1,))),
            (nf, nall, self.tebd_dim),
        )
        # nfnl x tebd_dim
        atype_embd = xp_take_first_n(atype_embd_ext, 1, nloc)
        grrg, _, _, rot_mat, sw = self.se_atten(
            nlist,
            coord_ext,
            atype_ext,
            atype_embd_ext,
            mapping=None,
            type_embedding=type_embedding,
            compression=attention_tables(self),
        )
        # nf x nloc x (ng x ng1 + tebd_dim)
        if self.concat_output_tebd:
            grrg = xp.concat(
                [grrg, xp.reshape(atype_embd, (nf, nloc, self.tebd_dim))], axis=-1
            )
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
        # Edge displacements are nested in the graph, outside cast_precision.
        edge_dtype = graph.edge_vec.dtype
        prec = get_xp_precision(xp, self.precision)
        if edge_dtype != prec:
            graph = dataclasses.replace(graph, edge_vec=xp.astype(graph.edge_vec, prec))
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
        if graph.selection is not None:
            return GraphFeatures.for_fitting(grrg, rot_mat)
        output_dtype = self.graph_output_dtype(xp, edge_dtype)
        if output_dtype != prec:
            grrg = xp.astype(grrg, output_dtype)
            rot_mat = xp.astype(rot_mat, output_dtype)
        return GraphFeatures(grrg, rot_mat)

    def compression_needs_min_nbor_dist(self) -> bool:
        """Only the radial table depends on the minimum neighbor distance."""
        return self.se_atten.attn_layer == 0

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
        if self.compress:
            raise ValueError("Compression is already enabled.")
        self.se_atten.validate_compression()
        self.se_atten.validate_compression_exclusions()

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
                "Attention layer is not 0, only type embedding is compressed. "
                "Geometric part is not compressed.",
                UserWarning,
                stacklevel=2,
            )

        gates = self.se_atten.strip_type_table(self.type_embedding())
        set_buffer(self, "type_embd_data", gates)
        self.compress = True

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        # The descriptor record stores the attention block inline, with a
        # separate version and an explicit name for type-gate smoothing.
        data = self.se_atten.serialize()
        data["@class"] = "Descriptor"
        data["@version"] = 4 if self.se_atten.lmax != 1 else (3 if self.compress else 2)
        data["smooth_type_embedding"] = data.pop("smooth")
        data.update(
            concat_output_tebd=self.concat_output_tebd,
            use_econf_tebd=self.use_econf_tebd,
            use_tebd_bias=self.use_tebd_bias,
            type_map=self.type_map,
            type_embedding=self.type_embedding.serialize(),
            trainable=self.trainable,
            spin=None,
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
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        type_embedding = data.pop("type_embedding")
        attention_layers = data.pop("attention_layers")
        data.pop("env_mat")
        compress = data.pop("compress", None)
        embeddings_strip = data.pop("embeddings_strip", None)
        # Version 1 type embeddings always include the bias.
        data.setdefault("use_tebd_bias", True)
        data.setdefault("lmax", 1)
        obj = cls(**data)

        if variables.get("graph_lower_disabled", False):
            obj.disable_graph_lower()
        block = obj.se_atten
        block._restore_embeddings(variables, embeddings, embeddings_strip)
        block.dpa1_attention = block._attention_cls.deserialize(attention_layers)
        obj.type_embedding = cls._type_embedding_cls.deserialize(type_embedding)
        if compress is not None:
            load_attention_tables(obj, compress)
        return obj

    @classmethod
    def update_sel(cls, config: dict, selector: "UpdateSel") -> dict:
        """Resolve the total attention neighborhood capacity."""
        sel = selector.update_one_sel(config["rcut"], config["sel"], mixed_type=True)
        return {**config, "sel": sel}
