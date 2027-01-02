# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    PRECISION_DICT,
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    Array,
    xp_take_along_axis,
    xp_take_first_n,
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.env_mat import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    apply_pair_exclusion,
    center_edge_pairs,
    edge_env_mat,
    segment_softmax,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.attention import (
    block_center_chunk_size,
    block_dense_softmax,
    try_build_block_dense_graph,
)
from deepmd.dpmodel.neighbor.graph.segment import (
    _slot_occupancy,
)
from deepmd.dpmodel.nn.network import (
    LayerNorm,
    NativeLayer,
    get_activation_fn,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.stats.env_mat import (
    EnvMatStatSe,
)
from deepmd.dpmodel.stats.environment import (
    StatItem,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .descriptor import (
    DescriptorBlock,
    FeatureMapping,
)
from .dpa1 import (
    np_softmax,
)


def xp_transpose_01423(x: Array) -> Array:
    xp = array_api_compat.array_namespace(x)
    x_shape2 = x.shape[2]
    x_shape3 = x.shape[3]
    x_shape4 = x.shape[4]
    x = xp.reshape(x, (x.shape[0], x.shape[1], x_shape2 * x_shape3, x_shape4))
    x = xp.matrix_transpose(x)
    x = xp.reshape(x, (x.shape[0], x.shape[1], x_shape4, x_shape2, x_shape3))
    return x


def xp_transpose_01342(x: Array) -> Array:
    xp = array_api_compat.array_namespace(x)
    x_shape2 = x.shape[2]
    x_shape3 = x.shape[3]
    x_shape4 = x.shape[4]
    x = xp.reshape(x, (x.shape[0], x.shape[1], x_shape2, x_shape3 * x_shape4))
    x = xp.matrix_transpose(x)
    x = xp.reshape(x, (x.shape[0], x.shape[1], x_shape3, x_shape4, x_shape2))
    return x


def _statically_compatible_shape(
    actual: tuple,
    expected: tuple,
) -> bool:
    if len(actual) != len(expected):
        return False
    static_int = (int, np.integer)
    return all(
        not isinstance(actual_dim, static_int)
        or not isinstance(expected_dim, static_int)
        or actual_dim == expected_dim
        for actual_dim, expected_dim in zip(actual, expected, strict=True)
    )


@DescriptorBlock.register("se_repformer")
@DescriptorBlock.register("se_uni")
class DescrptBlockRepformers(NativeOP, DescriptorBlock):
    r"""
    The repformer descriptor block.

    The repformer block iteratively updates single-atom (:math:`\mathcal{G}_1`),
    pair-atom (:math:`\mathcal{G}_2`), and equivariant pair-atom (:math:`\mathcal{H}_2`)
    representations through multiple layers:

    **Update of :math:`\mathcal{G}_1` (single-atom representation):**

    The update can include multiple terms:

    - Convolution term: :math:`\mathcal{G}_1^{i,l+1} \leftarrow \mathcal{G}_1^{i,l} + \mathrm{MLP}(\sum_j \mathcal{G}_2^{ij,l} \odot \mathcal{G}_1^{j,l})`
    - GRRG term: :math:`\mathcal{G}_1^{i,l+1} \leftarrow \mathcal{G}_1^{i,l} + \mathrm{MLP}((\mathcal{G}_2^{i,l})^T \mathcal{H}_2^{i,l} (\mathcal{H}_2^{i,l})^T \mathcal{G}_{2,<}^{i,l})`
    - DRRD term: :math:`\mathcal{G}_1^{i,l+1} \leftarrow \mathcal{G}_1^{i,l} + \mathrm{MLP}((\mathcal{G}_1^{j,l})^T \mathcal{H}_2^{i,l} (\mathcal{H}_2^{i,l})^T \mathcal{G}_{1,<}^{j,l})`
    - Attention term: :math:`\mathcal{G}_1^{i,l+1} \leftarrow \mathcal{G}_1^{i,l} + \mathrm{SelfAttention}(\mathcal{G}_1^{i,l}, \mathcal{G}_1^{j,l})`

    **Update of :math:`\mathcal{G}_2` (pair-atom representation):**

    - G1xG1 term: :math:`\mathcal{G}_2^{ij,l+1} \leftarrow \mathcal{G}_2^{ij,l} + \mathrm{MLP}(\mathcal{G}_1^{i,l} \otimes \mathcal{G}_1^{j,l})`
    - Attention term: :math:`\mathcal{G}_2^{ij,l+1} \leftarrow \mathcal{G}_2^{ij,l} + \mathrm{GatedSelfAttention}(\mathcal{G}_2^{ij,l})`

    **Update of :math:`\mathcal{H}_2` (equivariant pair-atom representation):**

    .. math::
        \mathcal{H}_2^{ij,l+1} = \mathcal{H}_2^{ij,l} + \mathrm{MLP}(\mathcal{G}_2^{ij,l}) \odot \mathcal{R}^{ij}.

    The final descriptor is the iteratively updated single-atom representation:

    .. math::
        \mathcal{D}^i = \mathcal{G}_1^{i,L},

    where :math:`L` is the number of repformer layers.

    Parameters
    ----------
    rcut : float
        The cut-off radius.
    rcut_smth : float
        Where to start smoothing. For example the 1/r term is smoothed from rcut to rcut_smth.
    sel : int
        Maximally possible number of selected neighbors.
    ntypes : int
        Number of element types
    nlayers : int, optional
        Number of repformer layers.
    g1_dim : int, optional
        Dimension of the first graph convolution layer.
    g2_dim : int, optional
        Dimension of the second graph convolution layer.
    axis_neuron : int, optional
        Size of the submatrix of G (embedding matrix).
    direct_dist : bool, optional
        Whether to use direct distance information (1/r term) in the repformer block.
    update_g1_has_conv : bool, optional
        Whether to update the g1 rep with convolution term.
    update_g1_has_drrd : bool, optional
        Whether to update the g1 rep with the drrd term.
    update_g1_has_grrg : bool, optional
        Whether to update the g1 rep with the grrg term.
    update_g1_has_attn : bool, optional
        Whether to update the g1 rep with the localized self-attention.
    update_g2_has_g1g1 : bool, optional
        Whether to update the g2 rep with the g1xg1 term.
    update_g2_has_attn : bool, optional
        Whether to update the g2 rep with the gated self-attention.
    update_h2 : bool, optional
        Whether to update the h2 rep.
    attn1_hidden : int, optional
        The hidden dimension of localized self-attention to update the g1 rep.
    attn1_nhead : int, optional
        The number of heads in localized self-attention to update the g1 rep.
    attn2_hidden : int, optional
        The hidden dimension of gated self-attention to update the g2 rep.
    attn2_nhead : int, optional
        The number of heads in gated self-attention to update the g2 rep.
    attn2_has_gate : bool, optional
        Whether to use gate in the gated self-attention to update the g2 rep.
    activation_function : str, optional
        The activation function in the embedding net.
    update_style : str, optional
        Style to update a representation.
        Supported options are:
        -'res_avg': Updates a rep `u` with: u = 1/\\sqrt{n+1} (u + u_1 + u_2 + ... + u_n)
        -'res_incr': Updates a rep `u` with: u = u + 1/\\sqrt{n} (u_1 + u_2 + ... + u_n)
        -'res_residual': Updates a rep `u` with: u = u + (r1*u_1 + r2*u_2 + ... + r3*u_n)
        where `r1`, `r2` ... `r3` are residual weights defined by `update_residual`
        and `update_residual_init`.
    update_residual : float, optional
        When update using residual mode, the initial std of residual vector weights.
    update_residual_init : str, optional
        When update using residual mode, the initialization mode of residual vector weights.
    set_davg_zero : bool, optional
        Set the normalization average to zero.
    precision : str, optional
        The precision of the embedding net parameters.
    smooth : bool, optional
        Whether to use smoothness in processes such as attention weights calculation.
    exclude_types : list[list[int]], optional
        The excluded pairs of types which have no interaction with each other.
        For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    env_protection : float, optional
        Protection parameter to prevent division by zero errors during environment matrix calculations.
        For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection.
    trainable_ln : bool, optional
        Whether to use trainable shift and scale weights in layer normalization.
    use_sqrt_nnei : bool, optional
        Whether to use the square root of the number of neighbors for symmetrization_op normalization instead of using the number of neighbors directly.
    g1_out_conv : bool, optional
        Whether to put the convolutional update of g1 separately outside the concatenated MLP update.
    g1_out_mlp : bool, optional
        Whether to put the self MLP update of g1 separately outside the concatenated MLP update.
    ln_eps : float, optional
        The epsilon value for layer normalization.
    seed : int, optional
        The random seed for initialization.
    trainable : bool, default: True
        Whether the block is trainable
    """

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: int,
        ntypes: int,
        nlayers: int = 3,
        g1_dim: int = 128,
        g2_dim: int = 16,
        axis_neuron: int = 4,
        direct_dist: bool = False,
        update_g1_has_conv: bool = True,
        update_g1_has_drrd: bool = True,
        update_g1_has_grrg: bool = True,
        update_g1_has_attn: bool = True,
        update_g2_has_g1g1: bool = True,
        update_g2_has_attn: bool = True,
        update_h2: bool = False,
        attn1_hidden: int = 64,
        attn1_nhead: int = 4,
        attn2_hidden: int = 16,
        attn2_nhead: int = 4,
        attn2_has_gate: bool = False,
        activation_function: str = "tanh",
        update_style: str = "res_avg",
        update_residual: float = 0.001,
        update_residual_init: str = "norm",
        set_davg_zero: bool = True,
        smooth: bool = True,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        precision: str = "float64",
        trainable_ln: bool = True,
        use_sqrt_nnei: bool = True,
        g1_out_conv: bool = True,
        g1_out_mlp: bool = True,
        ln_eps: float | None = 1e-5,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.ntypes = ntypes
        self.nlayers = nlayers
        sel = [sel] if isinstance(sel, int) else sel
        self.nnei = sum(sel)
        self.ndescrpt = self.nnei * 4  # use full descriptor.
        assert len(sel) == 1
        self.sel = sel
        self.sec = self.sel
        self.split_sel = self.sel
        self.axis_neuron = axis_neuron
        self.set_davg_zero = set_davg_zero
        self.g1_dim = g1_dim
        self.g2_dim = g2_dim
        self.update_g1_has_conv = update_g1_has_conv
        self.update_g1_has_drrd = update_g1_has_drrd
        self.update_g1_has_grrg = update_g1_has_grrg
        self.update_g1_has_attn = update_g1_has_attn
        self.update_g2_has_g1g1 = update_g2_has_g1g1
        self.update_g2_has_attn = update_g2_has_attn
        self.update_h2 = update_h2
        self.attn1_hidden = attn1_hidden
        self.attn1_nhead = attn1_nhead
        self.attn2_has_gate = attn2_has_gate
        self.attn2_hidden = attn2_hidden
        self.attn2_nhead = attn2_nhead
        self.activation_function = activation_function
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.direct_dist = direct_dist
        self.act = get_activation_fn(self.activation_function)
        self.smooth = smooth
        # order matters, placed after the assignment of self.ntypes
        self.reinit_exclude(exclude_types)
        self.env_protection = env_protection
        self.precision = precision
        self.trainable_ln = trainable_ln
        self.use_sqrt_nnei = use_sqrt_nnei
        self.g1_out_conv = g1_out_conv
        self.g1_out_mlp = g1_out_mlp
        self.ln_eps = ln_eps
        self.epsilon = 1e-4

        self.g2_embd = NativeLayer(
            1,
            self.g2_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        layers = []
        for ii in range(nlayers):
            layers.append(
                RepformerLayer(
                    self.rcut,
                    self.rcut_smth,
                    self.sel,
                    self.ntypes,
                    self.g1_dim,
                    self.g2_dim,
                    axis_neuron=self.axis_neuron,
                    update_chnnl_2=(ii != nlayers - 1),
                    update_g1_has_conv=self.update_g1_has_conv,
                    update_g1_has_drrd=self.update_g1_has_drrd,
                    update_g1_has_grrg=self.update_g1_has_grrg,
                    update_g1_has_attn=self.update_g1_has_attn,
                    update_g2_has_g1g1=self.update_g2_has_g1g1,
                    update_g2_has_attn=self.update_g2_has_attn,
                    update_h2=self.update_h2,
                    attn1_hidden=self.attn1_hidden,
                    attn1_nhead=self.attn1_nhead,
                    attn2_has_gate=self.attn2_has_gate,
                    attn2_hidden=self.attn2_hidden,
                    attn2_nhead=self.attn2_nhead,
                    activation_function=self.activation_function,
                    update_style=self.update_style,
                    update_residual=self.update_residual,
                    update_residual_init=self.update_residual_init,
                    smooth=self.smooth,
                    trainable_ln=self.trainable_ln,
                    ln_eps=self.ln_eps,
                    precision=precision,
                    use_sqrt_nnei=self.use_sqrt_nnei,
                    g1_out_conv=self.g1_out_conv,
                    g1_out_mlp=self.g1_out_mlp,
                    seed=child_seed(child_seed(seed, 1), ii),
                    trainable=trainable,
                )
            )
        self.layers = layers

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        self.mean = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.stddev = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.orig_sel = self.sel

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.rcut_smth

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.env_protection

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return sum(self.sel)

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.sel

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.ntypes

    def get_dim_in(self) -> int:
        """Returns the input dimension."""
        return self.dim_in

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return self.dim_out

    def get_dim_emb(self) -> int:
        """Returns the embedding dimension g2."""
        return self.g2_dim

    def __setitem__(self, key: str, value: Array) -> None:
        if key in ("avg", "data_avg", "davg"):
            self.mean = value
        elif key in ("std", "data_std", "dstd"):
            self.stddev = value
        else:
            raise KeyError(key)

    def __getitem__(self, key: str) -> Array:
        if key in ("avg", "data_avg", "davg"):
            return self.mean
        elif key in ("std", "data_std", "dstd"):
            return self.stddev
        else:
            raise KeyError(key)

    def mixed_types(self) -> bool:
        """If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        """
        return True

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.g1_dim

    @property
    def dim_in(self) -> int:
        """Returns the atomic input dimension of this descriptor."""
        return self.g1_dim

    @property
    def dim_emb(self) -> int:
        """Returns the embedding dimension g2."""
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
                Each element, `merged[i]`, is a data dictionary containing `keys`: `paddle.Tensor`
                originating from the `i`-th data system.
            - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
                only when needed. Since the sampling process can be slow and memory-intensive,
                the lazy function helps by only sampling once.
        path : Optional[DPPath]
            The path to the stat file.

        """
        env_mat_stat = EnvMatStatSe(self)
        if path is not None:
            path = path / env_mat_stat.get_hash()
        env_mat_stat.load_or_compute_stats(merged, path)
        self.stats = env_mat_stat.stats
        mean, stddev = env_mat_stat()
        xp = array_api_compat.array_namespace(self.stddev)
        device = array_api_compat.device(self.stddev)
        if not self.set_davg_zero:
            self.mean = xp.asarray(
                mean, dtype=self.mean.dtype, copy=True, device=device
            )
        self.stddev = xp.asarray(
            stddev, dtype=self.stddev.dtype, copy=True, device=device
        )

    def get_stats(self) -> dict[str, StatItem]:
        """Get the statistics of the descriptor."""
        if self.stats is None:
            raise RuntimeError(
                "The statistics of the descriptor has not been computed."
            )
        return self.stats

    def reinit_exclude(
        self,
        exclude_types: list[tuple[int, int]] = [],
    ) -> None:
        self.exclude_types = exclude_types
        self.emask = PairExcludeMask(self.ntypes, exclude_types=exclude_types)

    def _exchange_ghosts(
        self,
        g1: Array,
        feature_mapping: FeatureMapping | None,
        comm_dict: dict | None,
        nall: int,
        nloc: int,
    ) -> Array:
        """Refresh periodic images or delegate inter-rank exchange to the backend."""
        del comm_dict, nall, nloc
        if feature_mapping is None:
            raise ValueError("Extended feature rows require a local atom mapping.")
        return feature_mapping.gather(g1)

    def uses_edge_pairs(self) -> bool:
        """Only layers updating edge channels can require attention pairs."""
        return any(layer.update_g2_has_attn or layer.update_h2 for layer in self.layers)

    @staticmethod
    def _exchange_ghosts_graph(rows: Array, comm_dict: dict) -> Array:
        """Refresh halo rows of a single frame before a message-passing layer."""
        raise NotImplementedError(
            "Graph communication requires a backend with halo exchange."
        )

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        g1_input: Array,
        comm_dict: dict | None = None,
        static_nnei: int | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Update node and edge features on the graph.

        Parameters
        ----------
        graph
            A :class:`~deepmd.dpmodel.neighbor.graph.NeighborGraph` whose
            ``edge_index = [src, dst]`` (src = neighbor or halo, dst = center),
            ``edge_vec = r_src - r_dst`` and ``edge_mask`` marks real edges.
        atype
            (N,) flat node atom types (``N = sum(graph.n_node)``).
        g1_input
            Node features before activation with shape (N, g1_dim).
        comm_dict
            Local owner indices or a single-frame inter-rank exchange plan.
            Omit when edges address local owners directly.
        static_nnei
            When the graph uses the shape-static center-major layout
            (``graph_from_dense_quartet`` / ``from_dense_quartet(compact=False)``,
            ``E = n_center * nnei``), pass ``nnei`` so the attention edge-pair
            enumeration stays jit/export-traceable (no ``nonzero``). ``None``
            (carry-all / compact graphs) selects the dynamic eager form.

        Returns
        -------
        g1 : Array
            (N, dim_out) updated node channel.
        g2 : Array
            (E, ng2) updated edge channel, invariant.
        h2 : Array
            (E, 3) updated edge channel, equivariant.
        rot_mat : Array
            (N, dim_emb, 3) rotationally equivariant single-particle
            representation.
        sw : Array
            (E,) smooth switch, zeroed on padding edges.
        """
        xp = array_api_compat.array_namespace(graph.edge_vec, atype)
        n_total = atype.shape[0]
        graph = apply_pair_exclusion(graph, atype, self.emask)
        src, dst = graph.edge_index[0, :], graph.edge_index[1, :]
        edge_mask = graph.edge_mask
        rr, sw_e = edge_env_mat(
            graph.edge_vec,
            xp.take(atype, dst, axis=0),
            self.mean[:, 0, :],
            self.stddev[:, 0, :],
            self.rcut,
            self.rcut_smth,
            protection=self.env_protection,
            edge_mask=edge_mask,
            return_sw=True,
        )
        sw = sw_e[:, 0]
        g1 = self.act(g1_input)  # (N, g1_dim)
        if self.direct_dist:
            length = safe_for_vector_norm(graph.edge_vec, axis=-1, keepdims=True)
            g2, h2 = length / self.rcut, graph.edge_vec / self.rcut
        else:
            g2, h2 = rr[:, :1], rr[:, 1:]
        g2 = self.act(self.g2_embd(g2))  # (E, ng2)
        # Geometry-only smooth occupancy and block-dense attention topology
        # are layer-invariant across the Repformer stack.
        uses_pairs = self.uses_edge_pairs()
        vacant_count = None
        theta_edge = None
        free_center = None
        if self.smooth and (uses_pairs or self.update_g1_has_attn):
            if static_nnei is not None and static_nnei <= self.nnei:
                degree = segment_sum(xp.astype(edge_mask, xp.int64), dst, n_total)
                vacant_count = self.nnei - degree
            else:
                dev = array_api_compat.device(sw)
                m_f = xp.astype(edge_mask, sw.dtype)
                cap_edge = xp.full(
                    (n_total,), float(self.nnei), dtype=sw.dtype, device=dev
                )
                theta_edge = _slot_occupancy(sw * m_f, dst, n_total, cap_edge)
                occ_center = segment_sum(theta_edge, dst, n_total)
                free_center = xp.maximum(cap_edge - occ_center, xp.zeros_like(cap_edge))

        pairs = None
        atten2_cache: dict[str, Any] | None = None
        if uses_pairs:
            block = try_build_block_dense_graph(
                dst,
                edge_mask,
                n_total,
                presorted=graph.destination_sorted,
                static_nnei=static_nnei,
            )
            if block is None:
                pairs = center_edge_pairs(
                    dst,
                    edge_mask,
                    n_total,
                    presorted=graph.destination_sorted,
                    static_nnei=static_nnei,
                )
            else:
                no_h2_update = not any(layer.update_h2 for layer in self.layers)
                max_heads = max(
                    (
                        layer.attn2g_map.head_num
                        for layer in self.layers
                        if layer.attn2g_map is not None
                    ),
                    default=1,
                )
                max_layer_channels = max(
                    (
                        max(
                            self.g2_dim,
                            self.g2_dim * layer.attn2g_map.head_num,
                            2 * layer.attn2g_map.hidden_dim * layer.attn2g_map.head_num,
                        )
                        for layer in self.layers
                        if layer.attn2g_map is not None
                    ),
                    default=self.g2_dim,
                )
                cache_channels = (
                    (1 if self.smooth else 0)
                    + (1 if theta_edge is not None else 0)
                    + (3 if no_h2_update else 0)
                )
                single_chunk = (
                    not isinstance(n_total, int)
                    or block_center_chunk_size(
                        n_total,
                        block.dmax,
                        max_heads,
                        h2,
                        channels=max_layer_channels + cache_channels,
                    )
                    >= n_total
                )
                if single_chunk:
                    sw_b = block.gather(sw) if self.smooth else None
                    theta_b = (
                        block.gather(theta_edge) if theta_edge is not None else None
                    )
                    h2_b_const = block.gather(h2) if no_h2_update else None
                    h2h2t_b_const = (
                        xp.matmul(h2_b_const, xp.matrix_transpose(h2_b_const))
                        if h2_b_const is not None
                        else None
                    )
                    atten2_cache = {
                        "block": block,
                        "sw_b": sw_b,
                        "theta_b": theta_b,
                        "free_center": free_center,
                        "h2_b": h2_b_const,
                        "h2h2t_b": h2h2t_b_const,
                    }
                else:
                    atten2_cache = {
                        "block": block,
                        "sw_b": None,
                        "theta_b": None,
                        "sw_pad": block.pad_edge(sw) if self.smooth else None,
                        "theta_pad": (
                            block.pad_edge(theta_edge)
                            if theta_edge is not None
                            else None
                        ),
                        "free_center": free_center,
                        "h2_b": None,
                        "h2_pad": block.pad_edge(h2) if no_h2_update else None,
                        "h2h2t_b": None,
                    }

        for ll in self.layers:
            if comm_dict is not None:
                g1 = self._exchange_ghosts_graph(g1, comm_dict)
            g1, g2, h2 = ll.call_graph(
                g1,
                g2,
                h2,
                src,
                dst,
                edge_mask,
                sw,
                n_total,
                self.nnei,
                pairs,
                vacant_count=vacant_count,
                theta_edge=theta_edge,
                free_center=free_center,
                atten2_cache=atten2_cache,
            )
        h2g2 = _cal_hg_graph(
            g2,
            h2,
            edge_mask,
            sw,
            dst,
            n_total,
            self.nnei,
            smooth=self.smooth,
            epsilon=self.epsilon,
            use_sqrt_nnei=self.use_sqrt_nnei,
        )  # (N, 3, ng2)
        rot_mat = xp.matrix_transpose(h2g2)  # (N, ng2, 3)
        return g1, g2, h2, rot_mat, sw

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> Array:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        exclude_mask = self.emask.build_type_exclude_mask(nlist, atype_ext)
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nf x nloc x nnei x 4
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        nf, nloc, nnei, _ = dmatrix.shape
        # nf x nloc x nnei
        nlist_mask = nlist != -1
        # nf x nloc x nnei
        sw = xp.reshape(sw, (nf, nloc, nnei))
        sw = xp.where(nlist_mask, sw, xp.zeros_like(sw))
        # nf x nloc x tebd_dim
        atype_embd = xp_take_first_n(atype_embd_ext, 1, nloc)
        assert _statically_compatible_shape(atype_embd.shape, (nf, nloc, self.g1_dim))

        g1 = self.act(atype_embd)
        # nf x nloc x nnei x 1,  nf x nloc x nnei x 3
        if not self.direct_dist:
            g2, h2 = dmatrix[..., :1], dmatrix[..., 1:]
        else:
            g2, h2 = safe_for_vector_norm(diff, axis=-1, keepdims=True), diff
            g2 = g2 / self.rcut
            h2 = h2 / self.rcut
        # nf x nloc x nnei x ng2
        g2 = self.act(self.g2_embd(g2))
        # set all padding positions to index of 0
        # if a neighbor is real or not is indicated by nlist_mask
        nlist = xp.where(nlist == -1, xp.zeros_like(nlist), nlist)
        nall = atype_ext.shape[1]
        feature_mapping = (
            FeatureMapping.from_mapping(mapping, self.g1_dim)
            if mapping is not None
            else None
        )
        for ll in self.layers:
            g1_ext = self._exchange_ghosts(g1, feature_mapping, comm_dict, nall, nloc)
            g1, g2, h2 = ll.call(
                g1_ext,
                g2,
                h2,
                nlist,
                nlist_mask,
                sw,
            )

        # nf x nloc x 3 x ng2
        h2g2 = _cal_hg(
            g2,
            h2,
            nlist_mask,
            sw,
            smooth=self.smooth,
            epsilon=self.epsilon,
            use_sqrt_nnei=self.use_sqrt_nnei,
        )
        # (nf x nloc) x ng2 x 3
        # rot_mat = xp.transpose(h2g2, (0, 1, 3, 2))
        rot_mat = xp.matrix_transpose(h2g2)
        return g1, g2, h2, xp.reshape(rot_mat, (nf, nloc, self.dim_emb, 3)), sw

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return True

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer g1 needs MPI ghost exchange.

        Repformers has no ``use_loc_mapping`` opt-out; it always passes
        ``g1`` in ``[nb, nall, n_dim]`` layout, so multi-rank always needs
        cross-rank exchange of the per-atom feature tensor.
        """
        return True

    def need_sorted_nlist_for_lower(self) -> bool:
        """Returns whether the descriptor block needs sorted nlist when using `forward_lower`."""
        return False

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "DescrptBlockRepformers":
        """Deserialize the descriptor block."""
        data = data.copy()
        g2_embd = NativeLayer.deserialize(data.pop("g2_embd"))
        layers = [RepformerLayer.deserialize(dd) for dd in data.pop("repformer_layers")]
        env_mat = EnvMat.deserialize(data.pop("env_mat"))
        variables = data.pop("@variables")
        davg = variables["davg"]
        dstd = variables["dstd"]
        obj = cls(**data)
        obj.g2_embd = g2_embd
        obj.layers = layers
        obj.env_mat = env_mat
        obj.mean = davg
        obj.stddev = dstd
        return obj

    def serialize(self) -> dict[str, Any]:
        """Serialize the descriptor block."""
        return {
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "ntypes": self.ntypes,
            "nlayers": self.nlayers,
            "g1_dim": self.g1_dim,
            "g2_dim": self.g2_dim,
            "axis_neuron": self.axis_neuron,
            "direct_dist": self.direct_dist,
            "update_g1_has_conv": self.update_g1_has_conv,
            "update_g1_has_drrd": self.update_g1_has_drrd,
            "update_g1_has_grrg": self.update_g1_has_grrg,
            "update_g1_has_attn": self.update_g1_has_attn,
            "update_g2_has_g1g1": self.update_g2_has_g1g1,
            "update_g2_has_attn": self.update_g2_has_attn,
            "update_h2": self.update_h2,
            "attn1_hidden": self.attn1_hidden,
            "attn1_nhead": self.attn1_nhead,
            "attn2_hidden": self.attn2_hidden,
            "attn2_nhead": self.attn2_nhead,
            "attn2_has_gate": self.attn2_has_gate,
            "activation_function": self.activation_function,
            "update_style": self.update_style,
            "update_residual": self.update_residual,
            "update_residual_init": self.update_residual_init,
            "set_davg_zero": self.set_davg_zero,
            "smooth": self.smooth,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "precision": self.precision,
            "trainable_ln": self.trainable_ln,
            "use_sqrt_nnei": self.use_sqrt_nnei,
            "g1_out_conv": self.g1_out_conv,
            "g1_out_mlp": self.g1_out_mlp,
            "ln_eps": self.ln_eps,
            # variables
            "g2_embd": self.g2_embd.serialize(),
            "repformer_layers": [layer.serialize() for layer in self.layers],
            "env_mat": self.env_mat.serialize(),
            "@variables": {
                "davg": to_numpy_array(self["davg"]),
                "dstd": to_numpy_array(self["dstd"]),
            },
        }


# translated by GPT and modified
def get_residual(
    _dim: int,
    _scale: float,
    _mode: str = "norm",
    trainable: bool = True,
    precision: str = "float64",
    seed: int | list[int] | None = None,
) -> Array:
    """
    Get residual tensor for one update vector.

    Parameters
    ----------
    _dim : int
        The dimension of the update vector.
    _scale
        The initial scale of the residual tensor. See `_mode` for details.
    _mode
        The mode of residual initialization for the residual tensor.
        - "norm" (default): init residual using normal with `_scale` std.
        - "const": init residual using element-wise constants of `_scale`.
    trainable
        Whether the residual tensor is trainable.
    precision
        The precision of the residual tensor.
    """
    residual = np.zeros(_dim, dtype=PRECISION_DICT[precision])
    rng = np.random.default_rng(seed=seed)
    if trainable:
        if _mode == "norm":
            residual = rng.normal(scale=_scale, size=_dim).astype(
                PRECISION_DICT[precision]
            )
        elif _mode == "const":
            residual.fill(_scale)
        else:
            raise RuntimeError(f"Unsupported initialization mode '{_mode}'!")
    return residual


def _make_nei_g1(
    g1_ext: Array,
    nlist: Array,
) -> Array:
    """
    Make neighbor-wise atomic invariant rep.

    Parameters
    ----------
    g1_ext
        Extended atomic invariant rep, with shape [nf, nall, ng1].
    nlist
        Neighbor list, with shape [nf, nloc, nnei].

    Returns
    -------
    gg1: Array
        Neighbor-wise atomic invariant rep, with shape [nf, nloc, nnei, ng1].
    """
    xp = array_api_compat.array_namespace(g1_ext, nlist)
    # nlist: nf x nloc x nnei
    nf, nloc, nnei = nlist.shape
    # g1_ext: nf x nall x ng1
    ng1 = g1_ext.shape[-1]
    # index: nf x (nloc x nnei) x ng1
    index = xp.tile(xp.reshape(nlist, (nf, nloc * nnei, 1)), (1, 1, ng1))
    # gg1  : nf x (nloc x nnei) x ng1
    gg1 = xp_take_along_axis(g1_ext, index, axis=1)
    # gg1  : nf x nloc x nnei x ng1
    gg1 = xp.reshape(gg1, (nf, nloc, nnei, ng1))
    return gg1


def _apply_nlist_mask(
    gg: Array,
    nlist_mask: Array,
) -> Array:
    """
    Apply nlist mask to neighbor-wise rep tensors.

    Parameters
    ----------
    gg
        Neighbor-wise rep tensors, with shape [nf, nloc, nnei, d].
    nlist_mask
        Neighbor list mask, where zero means no neighbor, with shape [nf, nloc, nnei].
    """
    xp = array_api_compat.array_namespace(gg, nlist_mask)
    masked_gg = xp.where(nlist_mask[:, :, :, None], gg, xp.zeros_like(gg))
    return masked_gg


def _apply_switch(gg: Array, sw: Array) -> Array:
    """
    Apply switch function to neighbor-wise rep tensors.

    Parameters
    ----------
    gg
        Neighbor-wise rep tensors, with shape [nf, nloc, nnei, d].
    sw
        The switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
        and remains 0 beyond rcut, with shape [nf, nloc, nnei].
    """
    # gg: nf x nloc x nnei x d
    # sw: nf x nloc x nnei
    return gg * sw[:, :, :, None]


def _cal_hg(
    g: Array,
    h: Array,
    nlist_mask: Array,
    sw: Array,
    smooth: bool = True,
    epsilon: float = 1e-4,
    use_sqrt_nnei: bool = True,
) -> Array:
    """
    Calculate the transposed rotation matrix.

    Parameters
    ----------
    g
        Neighbor-wise/Pair-wise invariant rep tensors, with shape [nf, nloc, nnei, ng].
    h
        Neighbor-wise/Pair-wise equivariant rep tensors, with shape [nf, nloc, nnei, 3].
    nlist_mask
        Neighbor list mask, where zero means no neighbor, with shape [nf, nloc, nnei].
    sw
        The switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
        and remains 0 beyond rcut, with shape [nf, nloc, nnei].
    smooth
        Whether to use smoothness in processes such as attention weights calculation.
    epsilon
        Protection of 1./nnei.
    use_sqrt_nnei : bool, optional
        Whether to use the square root of the number of neighbors for symmetrization_op normalization instead of using the number of neighbors directly.

    Returns
    -------
    hg
        The transposed rotation matrix, with shape [nf, nloc, 3, ng].
    """
    xp = array_api_compat.array_namespace(g, h, nlist_mask, sw)
    # g: nf x nloc x nnei x ng
    # h: nf x nloc x nnei x 3
    # msk: nf x nloc x nnei
    nf, nloc, nnei, _ = g.shape
    ng = g.shape[-1]
    # nf x nloc x nnei x ng
    g = _apply_nlist_mask(g, nlist_mask)
    if not smooth:
        # nf x nloc
        if not use_sqrt_nnei:
            invnnei = 1.0 / (epsilon + xp.sum(xp.astype(nlist_mask, g.dtype), axis=-1))
        else:
            invnnei = 1.0 / (
                epsilon + xp.sqrt(xp.sum(xp.astype(nlist_mask, g.dtype), axis=-1))
            )
        # nf x nloc x 1 x 1
        invnnei = invnnei[:, :, xp.newaxis, xp.newaxis]
    else:
        g = _apply_switch(g, sw)
        if not use_sqrt_nnei:
            invnnei = (1.0 / float(nnei)) * xp.ones(
                (nf, nloc, 1, 1), dtype=g.dtype, device=array_api_compat.device(g)
            )
        else:
            invnnei = (1.0 / (float(nnei) ** 0.5)) * xp.ones(
                (nf, nloc, 1, 1), dtype=g.dtype, device=array_api_compat.device(g)
            )
    # nf x nloc x 3 x ng
    hg = xp.matmul(xp.matrix_transpose(h), g) * invnnei
    return hg


def _cal_grrg(hg: Array, axis_neuron: int) -> Array:
    """
    Calculate the atomic invariant rep.

    Parameters
    ----------
    hg
        The transposed rotation matrix, with shape [nf, nloc, 3, ng].
    axis_neuron
        Size of the submatrix.

    Returns
    -------
    grrg
        Atomic invariant rep, with shape [nf, nloc, (axis_neuron * ng)].
    """
    xp = array_api_compat.array_namespace(hg)
    # nf x nloc x 3 x ng
    nf, nloc, _, ng = hg.shape
    # nf x nloc x 3 x axis
    hgm = hg[..., :axis_neuron]
    # nf x nloc x axis_neuron x ng
    grrg = xp.matmul(xp.matrix_transpose(hgm), hg) / (3.0**1)
    # nf x nloc x (axis_neuron * ng)
    grrg = xp.reshape(grrg, (nf, nloc, axis_neuron * ng))
    return grrg


def symmetrization_op(
    g: Array,
    h: Array,
    nlist_mask: Array,
    sw: Array,
    axis_neuron: int,
    smooth: bool = True,
    epsilon: float = 1e-4,
    use_sqrt_nnei: bool = True,
) -> Array:
    """
    Symmetrization operator to obtain atomic invariant rep.

    Parameters
    ----------
    g
        Neighbor-wise/Pair-wise invariant rep tensors, with shape [nf, nloc, nnei, ng].
    h
        Neighbor-wise/Pair-wise equivariant rep tensors, with shape [nf, nloc, nnei, 3].
    nlist_mask
        Neighbor list mask, where zero means no neighbor, with shape [nf, nloc, nnei].
    sw
        The switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
        and remains 0 beyond rcut, with shape [nf, nloc, nnei].
    axis_neuron
        Size of the submatrix.
    smooth
        Whether to use smoothness in processes such as attention weights calculation.
    epsilon
        Protection of 1./nnei.
    use_sqrt_nnei : bool, optional
        Whether to use the square root of the number of neighbors for symmetrization_op normalization instead of using the number of neighbors directly.

    Returns
    -------
    grrg
        Atomic invariant rep, with shape [nf, nloc, (axis_neuron * ng)].
    """
    # g: nf x nloc x nnei x ng
    # h: nf x nloc x nnei x 3
    # msk: nf x nloc x nnei
    nf, nloc, nnei, _ = g.shape
    # nf x nloc x 3 x ng
    hg = _cal_hg(
        g,
        h,
        nlist_mask,
        sw,
        smooth=smooth,
        epsilon=epsilon,
        use_sqrt_nnei=use_sqrt_nnei,
    )
    # nf x nloc x (axis_neuron x ng)
    grrg = _cal_grrg(hg, axis_neuron)
    return grrg


def _cal_hg_graph(
    g: Array,
    h: Array,
    edge_mask: Array,
    sw: Array,
    dst: Array,
    n_total: int,
    nnei: int,
    smooth: bool = True,
    epsilon: float = 1e-4,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Graph twin of :func:`_cal_hg`: hg[n, a, b] = sum_{e: dst(e)=n} h_e[a] g_e[b].

    Parameters
    ----------
    g
        Flat edge-wise invariant rep, with shape [n_edge, ng].
    h
        Flat edge-wise equivariant rep, with shape [n_edge, 3].
    edge_mask
        Edge mask, where zero means no edge, with shape [n_edge].
    sw
        The switch function per edge, with shape [n_edge].
    dst
        Destination (center) node index of each edge, with shape [n_edge].
    n_total
        Total number of nodes.
    nnei
        The block width used for smooth normalization.
    smooth
        Whether to use the smooth (sw-weighted, sel-normalized) branch.
    epsilon
        Degree-normalization protection for the non-smooth branch.
    use_sqrt_nnei
        Whether to normalize by sqrt(nnei) instead of nnei.

    Returns
    -------
    hg : Array
        Transposed rotation matrix per node, with shape [n_total, 3, ng].
    """
    xp = array_api_compat.array_namespace(g, h)
    g = g * xp.astype(edge_mask[:, None], g.dtype)
    if not smooth:
        deg = segment_sum(xp.astype(edge_mask, g.dtype), dst, n_total)  # (N,)
        if not use_sqrt_nnei:
            invnnei = 1.0 / (epsilon + deg)
        else:
            invnnei = 1.0 / (epsilon + xp.sqrt(deg))
        invnnei = invnnei[:, None, None]
    else:
        g = g * sw[:, None]
        invnnei = 1.0 / float(nnei) if not use_sqrt_nnei else 1.0 / (float(nnei) ** 0.5)
    hg = segment_sum(h[:, :, None] * g[:, None, :], dst, n_total)  # (N, 3, ng)
    return hg * invnnei


def _cal_grrg_graph(hg: Array, axis_neuron: int) -> Array:
    """Graph twin of :func:`_cal_grrg` (node-local, no neighbor axis).

    Parameters
    ----------
    hg
        Transposed rotation matrix per node, with shape [n_total, 3, ng].
    axis_neuron
        Size of the submatrix of hg (embedding matrix).

    Returns
    -------
    grrg : Array
        Atomic invariant rep, with shape [n_total, axis_neuron * ng].
    """
    xp = array_api_compat.array_namespace(hg)
    n, _, ng = hg.shape
    hgm = hg[..., :axis_neuron]  # (N, 3, axis)
    grrg = xp.matmul(xp.matrix_transpose(hgm), hg) / (3.0**1)  # (N, axis, ng)
    return xp.reshape(grrg, (n, axis_neuron * ng))


def symmetrization_op_graph(
    g: Array,
    h: Array,
    edge_mask: Array,
    sw: Array,
    dst: Array,
    n_total: int,
    nnei: int,
    axis_neuron: int,
    smooth: bool = True,
    epsilon: float = 1e-4,
    use_sqrt_nnei: bool = True,
) -> Array:
    """Graph twin of :func:`symmetrization_op`.

    Parameters
    ----------
    g
        Flat edge-wise invariant rep, with shape [n_edge, ng].
    h
        Flat edge-wise equivariant rep, with shape [n_edge, 3].
    edge_mask
        Edge mask, where zero means no edge, with shape [n_edge].
    sw
        The switch function per edge, with shape [n_edge].
    dst
        Destination (center) node index of each edge, with shape [n_edge].
    n_total
        Total number of nodes.
    nnei
        The block sel (the smooth-branch normalization constant).
    axis_neuron
        Size of the submatrix of hg (embedding matrix).
    smooth
        Whether to use the smooth (sw-weighted, sel-normalized) branch.
    epsilon
        Degree-normalization protection for the non-smooth branch.
    use_sqrt_nnei
        Whether to normalize by sqrt(nnei) instead of nnei.

    Returns
    -------
    grrg : Array
        Atomic invariant rep, with shape [n_total, axis_neuron * ng].
    """
    hg = _cal_hg_graph(
        g,
        h,
        edge_mask,
        sw,
        dst,
        n_total,
        nnei,
        smooth=smooth,
        epsilon=epsilon,
        use_sqrt_nnei=use_sqrt_nnei,
    )
    return _cal_grrg_graph(hg, axis_neuron)


def _smooth_attention(
    logits: Array,
    query: Array,
    mask: Array,
    n_queries: int,
    sel: int,
    shift: float,
    key_switch: Array,
    vacant_count: Array | None,
    query_switch: Array | None = None,
    *,
    theta: Array | None = None,
    free_capacity: Array | None = None,
) -> Array:
    """Weight keys by the cutoff envelope before and after normalization.

    Edge queries also carry an envelope, constant across the keys in their
    row. At a vanishing key envelope the logit reaches ``-shift``, the
    contribution of one vacant key to the softmax.
    """
    xp = array_api_compat.array_namespace(logits)
    logits = logits + shift
    if query_switch is not None:
        logits = logits * query_switch[:, None]
    logits = logits * key_switch[:, None] - shift
    # Only full neighborhoods can exceed sel. Their signed count requires
    # the key envelope to keep the denominator positive and continuous.
    phantom_count = None
    if vacant_count is None:
        degree = segment_sum(xp.astype(mask, logits.dtype), query, n_queries)
        phantom_count = sel - degree
    weights = segment_softmax(
        logits,
        query,
        n_queries,
        mask=mask,
        phantom_count=phantom_count,
        phantom_logit=-shift,
        slot_weight=key_switch if vacant_count is None else None,
        vacant_count=vacant_count,
        theta=theta,
        free_capacity=free_capacity,
    )
    if query_switch is not None:
        weights = weights * query_switch[:, None]
    return weights * key_switch[:, None]


class Atten2Map(NativeOP):
    r"""Masked and smoothed angular attention map.

    Define the raw logits and the (not necessarily unit-vector) angular factor
    by

    .. math::

        L_{ijk}^{(h)}=\frac{q_{ij}^{(h)}\cdot k_{ik}^{(h)}}{\sqrt d},
        \qquad
        G_{ijk}=\mathbf h_{ij}\cdot\mathbf h_{ik}.

    When ``has_gate=True``, :math:`G_{ijk}` also gates the logits, so let
    :math:`\widetilde L=L G`; otherwise let :math:`\widetilde L=L`.  In the
    smooth path the normalized attention and returned map are

    .. math::

        \overline A_{ijk}^{(h)}=\operatorname{softmax}_k\!\left(
        (\widetilde L_{ijk}^{(h)}+c)s_{ij}s_{ik}-c\right),\qquad
        M_{ijk}^{(h)}=s_{ij}s_{ik}\overline A_{ijk}^{(h)}
        \frac{G_{ijk}}{\sqrt 3}.

    Without smoothing, masked softmax replaces the first expression and the
    cutoff factors are omitted.  Invalid query and key entries are zeroed.  The
    factor :math:`G_{ijk}/\sqrt 3` multiplies the returned map unconditionally,
    including when ``has_gate=False``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        head_num: int,
        has_gate: bool = False,  # apply gate to attn map
        smooth: bool = True,
        attnw_shift: float = 20.0,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Return neighbor-wise multi-head self-attention maps, with gate mechanism."""
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_num = head_num
        self.mapqk = NativeLayer(
            input_dim,
            hidden_dim * 2 * head_num,
            bias=False,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.has_gate = has_gate
        self.smooth = smooth
        self.attnw_shift = attnw_shift
        self.precision = precision

    def call(
        self,
        g2: Array,  # nf x nloc x nnei x ng2
        h2: Array,  # nf x nloc x nnei x 3
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        xp = array_api_compat.array_namespace(g2, h2, nlist_mask, sw)
        (
            nf,
            nloc,
            nnei,
            _,
        ) = g2.shape
        nd, nh = self.hidden_dim, self.head_num
        # nf x nloc x nnei x nd x (nh x 2)
        g2qk = self.mapqk(g2)
        g2qk = xp.reshape(g2qk, (nf, nloc, nnei, nd, nh * 2))
        # nf x nloc x (nh x 2) x nnei x nd
        g2qk = xp_transpose_01423(g2qk)
        # nf x nloc x nh x nnei x nd
        g2q = g2qk[:, :, :nh, :, :]
        g2k = g2qk[:, :, nh:, :, :]
        # nf x nloc x nh x nnei x nnei
        attnw = xp.matmul(g2q, xp.matrix_transpose(g2k)) / nd**0.5
        h2h2t = xp.matmul(h2, xp.matrix_transpose(h2))
        if self.has_gate:
            attnw = attnw * h2h2t[:, :, None, :, :]
        # mask the attenmap, nf x nloc x 1 x 1 x nnei
        attnw_mask = ~xp.expand_dims(xp.expand_dims(nlist_mask, axis=2), axis=2)
        # mask the attenmap, nf x nloc x 1 x nnei x 1
        attnw_mask_c = ~xp.expand_dims(xp.expand_dims(nlist_mask, axis=2), axis=-1)
        if self.smooth:
            attnw = (attnw + self.attnw_shift) * sw[:, :, None, :, None] * sw[
                :, :, None, None, :
            ] - self.attnw_shift
        else:
            attnw = xp.where(attnw_mask, xp.full_like(attnw, -xp.inf), attnw)
        attnw = np_softmax(attnw, axis=-1)
        attnw = xp.where(attnw_mask, xp.zeros_like(attnw), attnw)
        # nf x nloc x nh x nnei x nnei
        attnw = xp.where(attnw_mask_c, xp.zeros_like(attnw), attnw)
        if self.smooth:
            attnw = attnw * sw[:, :, None, :, None] * sw[:, :, None, None, :]
        # The same angular product gates logits and weights the output.
        return xp_transpose_01342(attnw * (h2h2t[:, :, None, :, :] / 3.0**0.5))

    def call_graph(
        self,
        g2: Array,
        h2: Array,
        sw: Array,
        q_e: Array,
        k_e: Array,
        pair_mask: Array,
        e_tot: int,
        sel: int,
        *,
        vacant_count: Array | None = None,
    ) -> Array:
        """Graph twin of :meth:`call`: per-pair attention map over edges sharing a center.

        The dense (nnei, nnei) square becomes ordered+self edge pairs; the
        softmax over the key axis becomes a segment_softmax grouped by the
        query edge. The dense post-softmax query-row AND key-column zeroing
        both collapse to ``pair_mask`` (a pair is real iff BOTH edges are
        real).

        Parameters
        ----------
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        sw
            The switch function per edge, with shape [n_edge].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        pair_mask
            Pair validity (both edges real), with shape [n_pair].
        e_tot
            Total number of edges (the number of softmax segments).
        sel
            The block sel: the fixed dense softmax width used for the
            phantom-count compensation of the smooth branch.
        vacant_count
            Vacant keys per query edge for a bounded neighborhood.

        Returns
        -------
        attn : Array
            Attention map on the flat pair axis, with shape [n_pair, nh].

        Notes
        -----
        Smooth attention includes every vacant key in the denominator at
        ``exp(-attnw_shift)``. Full neighborhoods use signed counts to
        preserve continuity when an edge crosses the cutoff beyond ``sel``.
        """
        xp = array_api_compat.array_namespace(g2, h2)
        e_ax = g2.shape[0]
        nd, nh = self.hidden_dim, self.head_num
        g2qk = self.mapqk(g2)  # (E, nd * nh * 2)
        g2qk = xp.reshape(g2qk, (e_ax, nd, nh * 2))  # heads LAST, dense order
        g2q = g2qk[:, :, :nh]  # (E, nd, nh)
        g2k = g2qk[:, :, nh:]  # (E, nd, nh)
        # per-pair, per-head logits
        attnw = (
            xp.sum(xp.take(g2q, q_e, axis=0) * xp.take(g2k, k_e, axis=0), axis=1)
            / nd**0.5
        )  # (P, nh)
        h2h2t = xp.sum(xp.take(h2, q_e, axis=0) * xp.take(h2, k_e, axis=0), axis=-1)
        if self.has_gate:
            attnw = attnw * h2h2t[:, None]
        if self.smooth:
            sw_q = xp.take(sw, q_e, axis=0)
            sw_k = xp.take(sw, k_e, axis=0)
            attnw = _smooth_attention(
                attnw,
                q_e,
                pair_mask,
                e_tot,
                sel,
                self.attnw_shift,
                sw_k,
                vacant_count,
                query_switch=sw_q,
            )
        else:
            attnw = segment_softmax(attnw, q_e, e_tot, mask=pair_mask)
        return attnw * (h2h2t[:, None] / 3.0**0.5)

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "Atten2Map",
            "@version": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "head_num": self.head_num,
            "has_gate": self.has_gate,
            "smooth": self.smooth,
            "attnw_shift": self.attnw_shift,
            "precision": self.precision,
            "mapqk": self.mapqk.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2Map":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapqk = data.pop("mapqk")
        obj = cls(**data)
        obj.mapqk = NativeLayer.deserialize(mapqk)
        return obj


class Atten2MultiHeadApply(NativeOP):
    r"""Multi-head attention application.

    ``Atten2Map`` has already applied masking, smoothing, and softmax.  This
    stage therefore computes the value aggregation and head projection only:

    .. math::
        O_{ij}^{(h)}=\sum_k A_{ijk}^{(h)}V_{ik}^{(h)},\qquad
        O_{ij}=\operatorname{HeadMap}\!\left(\operatorname{concat}_h
        O_{ij}^{(h)}\right).
    """

    def __init__(
        self,
        input_dim: int,
        head_num: int,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.head_num = head_num
        self.mapv = NativeLayer(
            input_dim,
            input_dim * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.head_map = NativeLayer(
            input_dim * head_num,
            input_dim,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.precision = precision

    def call(
        self,
        AA: Array,  # nf x nloc x nnei x nnei x nh
        g2: Array,  # nf x nloc x nnei x ng2
    ) -> Array:
        xp = array_api_compat.array_namespace(AA, g2)
        nf, nloc, nnei, ng2 = g2.shape
        nh = self.head_num
        # nf x nloc x nnei x ng2 x nh
        g2v = self.mapv(g2)
        g2v = xp.reshape(g2v, (nf, nloc, nnei, ng2, nh))
        # nf x nloc x nh x nnei x ng2
        g2v = xp_transpose_01423(g2v)
        # g2v = np.linalg.norm(g2v, axis=-1)
        # nf x nloc x nh x nnei x nnei
        AA = xp_transpose_01423(AA)
        # nf x nloc x nh x nnei x ng2
        ret = xp.matmul(AA, g2v)
        # nf x nloc x nnei x ng2 x nh
        ret = xp_transpose_01342(ret)
        ret = xp.reshape(ret, (nf, nloc, nnei, (ng2 * nh)))
        # nf x nloc x nnei x ng2
        return self.head_map(ret)

    def call_graph(
        self, AA: Array, g2: Array, q_e: Array, k_e: Array, e_tot: int
    ) -> Array:
        """Graph twin of :meth:`call`: out[q] = sum_k AA[q,k] g2v[k] per head.

        Parameters
        ----------
        AA
            Attention map on the flat pair axis, with shape [n_pair, nh].
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        e_tot
            Total number of edges.

        Returns
        -------
        g2_new : Array
            Attention-updated edge channel, with shape [n_edge, ng2].
        """
        xp = array_api_compat.array_namespace(AA, g2)
        e_ax, ng2 = g2.shape
        nh = self.head_num
        g2v = xp.reshape(self.mapv(g2), (e_ax, ng2, nh))
        contrib = AA[:, None, :] * xp.take(g2v, k_e, axis=0)  # (P, ng2, nh)
        ret = segment_sum(contrib, q_e, e_tot)  # (E, ng2, nh)
        ret = xp.reshape(ret, (e_ax, ng2 * nh))  # nh-fastest == dense reshape
        return self.head_map(ret)  # (E, ng2)

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "Atten2MultiHeadApply",
            "@version": 1,
            "input_dim": self.input_dim,
            "head_num": self.head_num,
            "precision": self.precision,
            "mapv": self.mapv.serialize(),
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2MultiHeadApply":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapv = data.pop("mapv")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.mapv = NativeLayer.deserialize(mapv)
        obj.head_map = NativeLayer.deserialize(head_map)
        return obj


class Atten2EquiVarApply(NativeOP):
    r"""Equivariant attention application preserving rotation laws.

    For attention matrix :math:`A_{ijk}^{(h)}` and equivariant neighbor vectors
    :math:`\mathbf h_{ik}`, each head produces

    .. math::
        \mathbf u_{ij}^{(h)} = \sum_k A_{ijk}^{(h)}\mathbf h_{ik},
        \qquad
        \mathbf u_{ij} = \sum_h w_h\mathbf u_{ij}^{(h)}.

    The attention weights and head mixing coefficients are scalars, so the
    output follows the same rotation law as :math:`\mathbf h`.
    """

    def __init__(
        self,
        input_dim: int,
        head_num: int,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.head_num = head_num
        self.head_map = NativeLayer(
            head_num,
            1,
            bias=False,
            precision=precision,
            seed=seed,
            trainable=trainable,
        )
        self.precision = precision

    def call(
        self,
        AA: Array,  # nf x nloc x nnei x nnei x nh
        h2: Array,  # nf x nloc x nnei x 3
    ) -> Array:
        xp = array_api_compat.array_namespace(AA, h2)
        nf, nloc, nnei, _ = h2.shape
        nh = self.head_num
        # nf x nloc x nh x nnei x nnei
        AA = xp_transpose_01423(AA)
        h2m = xp.expand_dims(h2, axis=2)
        # nf x nloc x nh x nnei x 3
        h2m = xp.tile(h2m, (1, 1, nh, 1, 1))
        # nf x nloc x nh x nnei x 3
        ret = xp.matmul(AA, h2m)
        # nf x nloc x nnei x 3 x nh
        ret = xp_transpose_01342(ret)
        ret = xp.reshape(ret, (nf, nloc, nnei, 3, nh))
        # nf x nloc x nnei x 3
        return xp.squeeze(self.head_map(ret), axis=-1)

    def call_graph(
        self, AA: Array, h2: Array, q_e: Array, k_e: Array, e_tot: int
    ) -> Array:
        """Graph twin of :meth:`call` (heads applied to the equivariant channel).

        Parameters
        ----------
        AA
            Attention map on the flat pair axis, with shape [n_pair, nh].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        q_e
            Query edge index of each pair, with shape [n_pair].
        k_e
            Key edge index of each pair, with shape [n_pair].
        e_tot
            Total number of edges.

        Returns
        -------
        h2_new : Array
            Attention-updated equivariant edge channel, with shape
            [n_edge, 3].
        """
        xp = array_api_compat.array_namespace(AA, h2)
        contrib = AA[:, None, :] * xp.take(h2, k_e, axis=0)[:, :, None]  # (P, 3, nh)
        ret = segment_sum(contrib, q_e, e_tot)  # (E, 3, nh)
        return xp.squeeze(self.head_map(ret), axis=-1)  # (E, 3)

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "Atten2EquiVarApply",
            "@version": 1,
            "input_dim": self.input_dim,
            "head_num": self.head_num,
            "precision": self.precision,
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Atten2EquiVarApply":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.head_map = NativeLayer.deserialize(head_map)
        return obj


class LocalAtten(NativeOP):
    r"""Local attention with masked, smoothed softmax weights.

    For each head, the query is formed from the destination feature and keys
    and values from its neighbors.  The logits use the standard scaling and
    the cutoff-smoothed softmax when enabled:

    .. math::
        L_{ij}^{(h)}=q_i^{(h)}\cdot k_{ij}^{(h)}/\sqrt{d},\qquad
        A_{ij}^{(h)}=s_{ij}\operatorname{softmax}_j\!\left(
        (L_{ij}^{(h)}+c)s_{ij}-c\right),\qquad
        O_i=\operatorname{HeadMap}\!\left(\operatorname{concat}_h
        \sum_j A_{ij}^{(h)}v_{ij}^{(h)}\right).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        head_num: int,
        smooth: bool = True,
        attnw_shift: float = 20.0,
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_num = head_num
        self.mapq = NativeLayer(
            input_dim,
            hidden_dim * 1 * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.mapkv = NativeLayer(
            input_dim,
            (hidden_dim + input_dim) * head_num,
            bias=False,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.head_map = NativeLayer(
            input_dim * head_num,
            input_dim,
            precision=precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        self.smooth = smooth
        self.attnw_shift = attnw_shift
        self.precision = precision

    def call(
        self,
        g1: Array,  # nf x nloc x ng1
        gg1: Array,  # nf x nloc x nnei x ng1
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        xp = array_api_compat.array_namespace(g1, gg1, nlist_mask, sw)
        nf, nloc, nnei = nlist_mask.shape
        ni, nd, nh = self.input_dim, self.hidden_dim, self.head_num
        assert ni == g1.shape[-1]
        assert ni == gg1.shape[-1]
        # nf x nloc x nd x nh
        g1q = self.mapq(g1)
        g1q = xp.reshape(g1q, (nf, nloc, nd, nh))
        # nf x nloc x nh x nd
        g1q = xp.matrix_transpose(g1q)
        # nf x nloc x nnei x (nd+ni) x nh
        gg1kv = self.mapkv(gg1)
        gg1kv = xp.reshape(gg1kv, (nf, nloc, nnei, nd + ni, nh))
        gg1kv = xp_transpose_01423(gg1kv)
        # nf x nloc x nh x nnei x nd, nf x nloc x nh x nnei x ng1
        # gg1k, gg1v = xp.split(gg1kv, [nd], axis=-1)
        gg1k = gg1kv[:, :, :, :, :nd]
        gg1v = gg1kv[:, :, :, :, nd:]

        # nf x nloc x nh x 1 x nnei
        attnw = (
            xp.matmul(xp.expand_dims(g1q, axis=-2), xp.matrix_transpose(gg1k)) / nd**0.5
        )
        # nf x nloc x nh x nnei
        attnw = xp.squeeze(attnw, axis=-2)
        # mask the attenmap, nf x nloc x 1 x nnei
        attnw_mask = ~xp.expand_dims(nlist_mask, axis=-2)
        # nf x nloc x nh x nnei
        if self.smooth:
            attnw = (attnw + self.attnw_shift) * xp.expand_dims(
                sw, axis=-2
            ) - self.attnw_shift
        else:
            attnw = xp.where(attnw_mask, xp.full_like(attnw, -xp.inf), attnw)
        attnw = np_softmax(attnw, axis=-1)
        attnw = xp.where(attnw_mask, xp.zeros_like(attnw), attnw)
        if self.smooth:
            attnw = attnw * xp.expand_dims(sw, axis=-2)

        # nf x nloc x nh x ng1
        ret = xp.matmul(xp.expand_dims(attnw, axis=-2), gg1v)
        ret = xp.squeeze(ret, axis=-2)
        ret = xp.reshape(ret, (nf, nloc, nh * ni))
        # nf x nloc x ng1
        ret = self.head_map(ret)
        return ret

    def call_graph(
        self,
        g1: Array,
        gg1: Array,
        edge_mask: Array,
        sw: Array,
        dst: Array,
        n_total: int,
        sel: int,
        *,
        vacant_count: Array | None = None,
        theta: Array | None = None,
        free_capacity: Array | None = None,
        src: Array | None = None,
    ) -> Array:
        """Graph twin of :meth:`call`: per-center attention over its edges.

        The dense softmax over the neighbor axis becomes a segment_softmax
        over ``dst``.

        Parameters
        ----------
        g1
            Flat node-wise atomic invariant rep, with shape [n_total, ng1].
        gg1
            Neighbor (source-node) g1 gathered per edge, with shape
            [n_edge, ng1].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        sw
            The switch function per edge, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape
            [n_edge].
        n_total
            Total number of nodes (the number of softmax segments).
        sel
            The block sel: the fixed dense softmax width used for the
            phantom-count compensation of the smooth branch.
        vacant_count
            Vacant keys per center for a bounded neighborhood.
        theta
            Optional precomputed per-edge slot occupancy for smooth attention.
        free_capacity
            Optional precomputed per-center unoccupied slot capacity.
        src
            Optional source node indices; when provided (and ``gg1`` is
            ``g1[src]``), ``mapkv`` runs on ``n_total`` nodes before gathering.

        Returns
        -------
        g1_attn : Array
            Attention-updated node channel, with shape [n_total, ng1].

        Notes
        -----
        The denominator follows :meth:`Atten2Map.call_graph`, with one
        query per center.
        """
        xp = array_api_compat.array_namespace(g1, gg1)
        ni, nd, nh = self.input_dim, self.hidden_dim, self.head_num
        g1q = xp.reshape(self.mapq(g1), (n_total, nd, nh))
        if src is not None:
            g1_kv = xp.reshape(self.mapkv(g1), (n_total, nd + ni, nh))
            gg1kv = xp_take_rows(g1_kv, src)
        else:
            gg1kv = xp.reshape(self.mapkv(gg1), (gg1.shape[0], nd + ni, nh))
        gg1k = gg1kv[:, :nd, :]  # (E, nd, nh)
        gg1v = gg1kv[:, nd:, :]  # (E, ni, nh)
        attnw = xp.sum(xp.take(g1q, dst, axis=0) * gg1k, axis=1) / nd**0.5  # (E, nh)
        if self.smooth:
            attnw = _smooth_attention(
                attnw,
                dst,
                edge_mask,
                n_total,
                sel,
                self.attnw_shift,
                sw,
                vacant_count,
                theta=theta,
                free_capacity=free_capacity,
            )
        else:
            attnw = segment_softmax(attnw, dst, n_total, mask=edge_mask)
        # out[n, h, :] = sum_{e in n} w[e, h] v[e, :, h]  (head-major, dense order)
        contrib = attnw[:, :, None] * xp.matrix_transpose(gg1v)  # (E, nh, ni)
        ret = segment_sum(contrib, dst, n_total)  # (N, nh, ni)
        ret = xp.reshape(ret, (n_total, nh * ni))
        return self.head_map(ret)  # (N, ng1)

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "LocalAtten",
            "@version": 1,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "head_num": self.head_num,
            "smooth": self.smooth,
            "attnw_shift": self.attnw_shift,
            "precision": self.precision,
            "mapq": self.mapq.serialize(),
            "mapkv": self.mapkv.serialize(),
            "head_map": self.head_map.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "LocalAtten":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        mapq = data.pop("mapq")
        mapkv = data.pop("mapkv")
        head_map = data.pop("head_map")
        obj = cls(**data)
        obj.mapq = NativeLayer.deserialize(mapq)
        obj.mapkv = NativeLayer.deserialize(mapkv)
        obj.head_map = NativeLayer.deserialize(head_map)
        return obj


class RepformerLayer(NativeOP):
    r"""Residual representation update :math:`(G_1,G_2,H_2)^{l+1}=\Phi_l(...)`."""

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        sel: int,
        ntypes: int,
        g1_dim: int = 128,
        g2_dim: int = 16,
        axis_neuron: int = 4,
        update_chnnl_2: bool = True,
        update_g1_has_conv: bool = True,
        update_g1_has_drrd: bool = True,
        update_g1_has_grrg: bool = True,
        update_g1_has_attn: bool = True,
        update_g2_has_g1g1: bool = True,
        update_g2_has_attn: bool = True,
        update_h2: bool = False,
        attn1_hidden: int = 64,
        attn1_nhead: int = 4,
        attn2_hidden: int = 16,
        attn2_nhead: int = 4,
        attn2_has_gate: bool = False,
        activation_function: str = "tanh",
        update_style: str = "res_avg",
        update_residual: float = 0.001,
        update_residual_init: str = "norm",
        smooth: bool = True,
        precision: str = "float64",
        trainable_ln: bool = True,
        use_sqrt_nnei: bool = True,
        g1_out_conv: bool = True,
        g1_out_mlp: bool = True,
        ln_eps: float | None = 1e-5,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.epsilon = 1e-4  # protection of 1./nnei
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.ntypes = ntypes
        sel = [sel] if isinstance(sel, int) else sel
        self.nnei = sum(sel)
        assert len(sel) == 1
        self.sel = sel
        self.sec = self.sel
        self.axis_neuron = axis_neuron
        self.activation_function = activation_function
        self.act = get_activation_fn(self.activation_function)
        self.update_g1_has_grrg = update_g1_has_grrg
        self.update_g1_has_drrd = update_g1_has_drrd
        self.update_g1_has_conv = update_g1_has_conv
        self.update_g1_has_attn = update_g1_has_attn
        self.update_chnnl_2 = update_chnnl_2
        self.update_g2_has_g1g1 = update_g2_has_g1g1 if self.update_chnnl_2 else False
        self.update_g2_has_attn = update_g2_has_attn if self.update_chnnl_2 else False
        self.update_h2 = update_h2 if self.update_chnnl_2 else False
        del update_g2_has_g1g1, update_g2_has_attn, update_h2
        self.attn1_hidden = attn1_hidden
        self.attn1_nhead = attn1_nhead
        self.attn2_hidden = attn2_hidden
        self.attn2_nhead = attn2_nhead
        self.attn2_has_gate = attn2_has_gate
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.smooth = smooth
        self.g1_dim = g1_dim
        self.g2_dim = g2_dim
        self.trainable_ln = trainable_ln
        self.use_sqrt_nnei = use_sqrt_nnei
        self.g1_out_conv = g1_out_conv
        self.g1_out_mlp = g1_out_mlp
        self.ln_eps = ln_eps
        self.precision = precision

        assert update_residual_init in [
            "norm",
            "const",
        ], "'update_residual_init' only support 'norm' or 'const'!"
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        g1_residual = []
        g2_residual = []
        h2_residual = []

        if self.update_style == "res_residual":
            g1_residual.append(
                get_residual(
                    g1_dim,
                    self.update_residual,
                    self.update_residual_init,
                    precision=precision,
                    seed=child_seed(seed, 0),
                    trainable=trainable,
                )
            )

        g1_in_dim = self.cal_1_dim(g1_dim, g2_dim, self.axis_neuron)
        self.linear1 = NativeLayer(
            g1_in_dim,
            g1_dim,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        self.linear2 = None
        self.proj_g1g2 = None
        self.proj_g1g1g2 = None
        self.attn2g_map = None
        self.attn2_mh_apply = None
        self.attn2_lm = None
        self.attn2_ev_apply = None
        self.loc_attn = None

        if self.update_chnnl_2:
            self.linear2 = NativeLayer(
                g2_dim,
                g2_dim,
                precision=precision,
                seed=child_seed(seed, 2),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g2_residual.append(
                    get_residual(
                        g2_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 3),
                        trainable=trainable,
                    )
                )
        if self.g1_out_mlp:
            self.g1_self_mlp = NativeLayer(
                g1_dim,
                g1_dim,
                precision=precision,
                seed=child_seed(seed, 15),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g1_residual.append(
                    get_residual(
                        g1_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 16),
                        trainable=trainable,
                    )
                )
        else:
            self.g1_self_mlp = None
        if self.update_g1_has_conv:
            if not self.g1_out_conv:
                self.proj_g1g2 = NativeLayer(
                    g1_dim,
                    g2_dim,
                    bias=False,
                    precision=precision,
                    seed=child_seed(seed, 4),
                    trainable=trainable,
                )
            else:
                self.proj_g1g2 = NativeLayer(
                    g2_dim,
                    g1_dim,
                    bias=False,
                    precision=precision,
                    seed=child_seed(seed, 4),
                    trainable=trainable,
                )
                if self.update_style == "res_residual":
                    g1_residual.append(
                        get_residual(
                            g1_dim,
                            self.update_residual,
                            self.update_residual_init,
                            precision=precision,
                            seed=child_seed(seed, 17),
                            trainable=trainable,
                        )
                    )
        if self.update_g2_has_g1g1:
            self.proj_g1g1g2 = NativeLayer(
                g1_dim,
                g2_dim,
                bias=False,
                precision=precision,
                seed=child_seed(seed, 5),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g2_residual.append(
                    get_residual(
                        g2_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 6),
                        trainable=trainable,
                    )
                )
        if self.update_g2_has_attn or self.update_h2:
            self.attn2g_map = Atten2Map(
                g2_dim,
                attn2_hidden,
                attn2_nhead,
                attn2_has_gate,
                self.smooth,
                precision=precision,
                seed=child_seed(seed, 7),
                trainable=trainable,
            )
            if self.update_g2_has_attn:
                self.attn2_mh_apply = Atten2MultiHeadApply(
                    g2_dim,
                    attn2_nhead,
                    precision=precision,
                    seed=child_seed(seed, 8),
                    trainable=trainable,
                )
                self.attn2_lm = LayerNorm(
                    g2_dim,
                    eps=ln_eps,
                    trainable=trainable_ln,
                    precision=precision,
                    seed=child_seed(seed, 9),
                )
                if self.update_style == "res_residual":
                    g2_residual.append(
                        get_residual(
                            g2_dim,
                            self.update_residual,
                            self.update_residual_init,
                            precision=precision,
                            seed=child_seed(seed, 10),
                            trainable=trainable,
                        )
                    )

            if self.update_h2:
                self.attn2_ev_apply = Atten2EquiVarApply(
                    g2_dim,
                    attn2_nhead,
                    precision=precision,
                    seed=child_seed(seed, 11),
                    trainable=trainable,
                )
                if self.update_style == "res_residual":
                    h2_residual.append(
                        get_residual(
                            1,
                            self.update_residual,
                            self.update_residual_init,
                            precision=precision,
                            seed=child_seed(seed, 12),
                            trainable=trainable,
                        )
                    )
        if self.update_g1_has_attn:
            self.loc_attn = LocalAtten(
                g1_dim,
                attn1_hidden,
                attn1_nhead,
                self.smooth,
                precision=precision,
                seed=child_seed(seed, 13),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                g1_residual.append(
                    get_residual(
                        g1_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 14),
                        trainable=trainable,
                    )
                )

        self.g1_residual = g1_residual
        self.g2_residual = g2_residual
        self.h2_residual = h2_residual

    def cal_1_dim(self, g1d: int, g2d: int, ax: int) -> int:
        ret = g1d if not self.g1_out_mlp else 0
        if self.update_g1_has_grrg:
            ret += g2d * ax
        if self.update_g1_has_drrd:
            ret += g1d * ax
        if self.update_g1_has_conv and not self.g1_out_conv:
            ret += g2d
        return ret

    def _update_h2(
        self,
        h2: Array,
        attn: Array,
    ) -> Array:
        """
        Calculate the attention weights update for pair-wise equivariant rep.

        Parameters
        ----------
        h2
            Pair-wise equivariant rep tensors, with shape nf x nloc x nnei x 3.
        attn
            Attention weights from g2 attention, with shape nf x nloc x nnei x nnei x nh2.
        """
        assert self.attn2_ev_apply is not None
        # nf x nloc x nnei x nh2
        h2_1 = self.attn2_ev_apply(attn, h2)
        return h2_1

    def _update_g1_conv(
        self,
        gg1: Array,
        g2: Array,
        nlist_mask: Array,
        sw: Array,
    ) -> Array:
        """
        Calculate the convolution update for atomic invariant rep.

        Parameters
        ----------
        gg1
            Neighbor-wise atomic invariant rep, with shape nf x nloc x nnei x ng1.
        g2
            Pair invariant rep, with shape nf x nloc x nnei x ng2.
        nlist_mask
            Neighbor list mask, where zero means no neighbor, with shape nf x nloc x nnei.
        sw
            The switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
            and remains 0 beyond rcut, with shape nf x nloc x nnei.
        """
        xp = array_api_compat.array_namespace(gg1, g2, nlist_mask, sw)
        assert self.proj_g1g2 is not None
        nf, nloc, nnei, _ = g2.shape
        ng1 = gg1.shape[-1]
        ng2 = g2.shape[-1]
        if not self.g1_out_conv:
            # gg1  : nf x nloc x nnei x ng2
            gg1 = self.proj_g1g2(gg1)
            gg1 = xp.reshape(gg1, (nf, nloc, nnei, ng2))
        else:
            # gg1  : nf x nloc x nnei x ng1
            gg1 = xp.reshape(gg1, (nf, nloc, nnei, ng1))
        # nf x nloc x nnei x ng2/ng1
        gg1 = _apply_nlist_mask(gg1, nlist_mask)
        if not self.smooth:
            # normalized by number of neighbors, not smooth
            # nf x nloc
            invnnei = 1.0 / (
                self.epsilon + xp.sum(xp.astype(nlist_mask, gg1.dtype), axis=-1)
            )
            # nf x nloc x 1
            invnnei = invnnei[:, :, xp.newaxis]
        else:
            gg1 = _apply_switch(gg1, sw)
            invnnei = (1.0 / float(nnei)) * xp.ones(
                (nf, nloc, 1), dtype=gg1.dtype, device=array_api_compat.device(gg1)
            )
        if not self.g1_out_conv:
            # nf x nloc x ng2
            g1_11 = xp.sum(g2 * gg1, axis=2) * invnnei
        else:
            # nf x nloc x ng1
            g2 = self.proj_g1g2(g2)
            g2 = xp.reshape(g2, (nf, nloc, nnei, ng1))
            # nb x nloc x ng1
            g1_11 = xp.sum(g2 * gg1, axis=2) * invnnei
        return g1_11

    def _update_g1_conv_graph(
        self,
        gg1: Array,
        g2: Array,
        edge_mask: Array,
        sw: Array,
        dst: Array,
        n_total: int,
        nnei: int,
    ) -> Array:
        """
        Graph twin of :meth:`_update_g1_conv` (segment_sum over dst).

        Parameters
        ----------
        gg1
            Edge-wise atomic invariant rep, with shape [n_edge, ng1].
        g2
            Edge-wise pair invariant rep, with shape [n_edge, ng2].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        sw
            The switch function, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape [n_edge].
        n_total
            Total number of nodes.
        nnei
            The block sel: the smooth-branch normalization constant AND the
            fixed dense softmax width for the attention phantom-count
            compensation (see :meth:`Atten2Map.call_graph`).

        Returns
        -------
        g1_conv : Array
            Convolution-updated node channel, with shape [n_total, ng1].
        """
        xp = array_api_compat.array_namespace(gg1, g2, edge_mask, sw)
        assert self.proj_g1g2 is not None
        if not self.g1_out_conv:
            # gg1  : n_edge x ng2
            gg1 = self.proj_g1g2(gg1)
        # else gg1  : n_edge x ng1
        gg1 = gg1 * xp.astype(edge_mask[:, None], gg1.dtype)
        if not self.smooth:
            # normalized by number of neighbors, not smooth
            deg = segment_sum(xp.astype(edge_mask, gg1.dtype), dst, n_total)  # (N,)
            invnnei = (1.0 / (self.epsilon + deg))[:, None]  # (N, 1)
        else:
            gg1 = gg1 * sw[:, None]
            invnnei = 1.0 / float(nnei)
        if not self.g1_out_conv:
            # (N, ng2)
            return segment_sum(g2 * gg1, dst, n_total) * invnnei
        # (N, ng1)
        g2p = self.proj_g1g2(g2)
        return segment_sum(g2p * gg1, dst, n_total) * invnnei

    def _update_g2_g1g1(
        self,
        g1: Array,  # nf x nloc x ng1
        gg1: Array,  # nf x nloc x nnei x ng1
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # nf x nloc x nnei
    ) -> Array:
        """
        Update the g2 using element-wise dot g1_i * g1_j.

        Parameters
        ----------
        g1
            Atomic invariant rep, with shape nf x nloc x ng1.
        gg1
            Neighbor-wise atomic invariant rep, with shape nf x nloc x nnei x ng1.
        nlist_mask
            Neighbor list mask, where zero means no neighbor, with shape nf x nloc x nnei.
        sw
            The switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
            and remains 0 beyond rcut, with shape nf x nloc x nnei.
        """
        xp = array_api_compat.array_namespace(g1, gg1, nlist_mask, sw)
        ret = xp.expand_dims(g1, axis=-2) * gg1
        # nf x nloc x nnei x ng1
        ret = _apply_nlist_mask(ret, nlist_mask)
        if self.smooth:
            ret = _apply_switch(ret, sw)
        return ret

    def _update_g2_g1g1_graph(
        self,
        g1: Array,
        src: Array,
        dst: Array,
        edge_mask: Array,
        sw: Array,
    ) -> Array:
        """
        Graph twin of :meth:`_update_g2_g1g1`: per-edge g1_center * g1_neighbor.

        Parameters
        ----------
        g1
            Atomic invariant rep, with shape [n_total, ng1].
        src
            Source (neighbor) node index of each edge, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape [n_edge].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        sw
            The switch function, with shape [n_edge].

        Returns
        -------
        g1g1 : Array
            Per-edge center-neighbor g1 product, with shape [n_edge, ng1].
        """
        xp = array_api_compat.array_namespace(g1, edge_mask, sw)
        # (n_edge, ng1)
        ret = xp.take(g1, dst, axis=0) * xp.take(g1, src, axis=0)
        ret = ret * xp.astype(edge_mask[:, None], ret.dtype)
        if self.smooth:
            ret = ret * sw[:, None]
        return ret

    def call(
        self,
        g1_ext: Array,  # nf x nall x ng1
        g2: Array,  # nf x nloc x nnei x ng2
        h2: Array,  # nf x nloc x nnei x 3
        nlist: Array,  # nf x nloc x nnei
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # switch func, nf x nloc x nnei
    ) -> tuple[Array, Array]:
        """
        Parameters
        ----------
        g1_ext : nf x nall x ng1         extended single-atom channel
        g2 : nf x nloc x nnei x ng2  pair-atom channel, invariant
        h2 : nf x nloc x nnei x 3    pair-atom channel, equivariant
        nlist : nf x nloc x nnei        neighbor list (padded neis are set to 0)
        nlist_mask : nf x nloc x nnei   masks of the neighbor list. real nei 1 otherwise 0
        sw : nf x nloc x nnei        switch function

        Returns
        -------
        g1:     nf x nloc x ng1         updated single-atom channel
        g2:     nf x nloc x nnei x ng2  updated pair-atom channel, invariant
        h2:     nf x nloc x nnei x 3    updated pair-atom channel, equivariant
        """
        xp = array_api_compat.array_namespace(g1_ext, g2, h2, nlist, nlist_mask, sw)
        cal_gg1 = (
            self.update_g1_has_drrd
            or self.update_g1_has_conv
            or self.update_g1_has_attn
            or self.update_g2_has_g1g1
        )

        nf, nloc, nnei, _ = g2.shape
        # g1, _ = xp.split(g1_ext, [nloc], axis=1)
        g1 = xp_take_first_n(g1_ext, 1, nloc)
        assert _statically_compatible_shape(g1.shape[:2], (nf, nloc))
        assert _statically_compatible_shape(h2.shape[:3], (nf, nloc, nnei))

        g2_update: list[Array] = [g2]
        h2_update: list[Array] = [h2]
        g1_update: list[Array] = [g1]
        g1_mlp: list[Array] = [g1] if not self.g1_out_mlp else []
        if self.g1_out_mlp:
            assert self.g1_self_mlp is not None
            g1_self_mlp = self.act(self.g1_self_mlp(g1))
            g1_update.append(g1_self_mlp)

        if cal_gg1:
            gg1 = _make_nei_g1(g1_ext, nlist)
        else:
            gg1 = None

        if self.update_chnnl_2:
            # mlp(g2)
            assert self.linear2 is not None
            # nf x nloc x nnei x ng2
            g2_1 = self.act(self.linear2(g2))
            g2_update.append(g2_1)

            if self.update_g2_has_g1g1:
                # linear(g1_i * g1_j)
                assert gg1 is not None
                assert self.proj_g1g1g2 is not None
                g2_update.append(
                    self.proj_g1g1g2(self._update_g2_g1g1(g1, gg1, nlist_mask, sw))
                )

            if self.update_g2_has_attn or self.update_h2:
                # gated_attention(g2, h2)
                assert self.attn2g_map is not None
                # nf x nloc x nnei x nnei x nh
                AAg = self.attn2g_map(g2, h2, nlist_mask, sw)

                if self.update_g2_has_attn:
                    assert self.attn2_mh_apply is not None
                    assert self.attn2_lm is not None
                    # nf x nloc x nnei x ng2
                    g2_2 = self.attn2_mh_apply(AAg, g2)
                    g2_2 = self.attn2_lm(g2_2)
                    g2_update.append(g2_2)

                if self.update_h2:
                    # linear_head(attention_weights * h2)
                    h2_update.append(self._update_h2(h2, AAg))

        if self.update_g1_has_conv:
            assert gg1 is not None
            g1_conv = self._update_g1_conv(gg1, g2, nlist_mask, sw)
            if not self.g1_out_conv:
                g1_mlp.append(g1_conv)
            else:
                g1_update.append(g1_conv)

        if self.update_g1_has_grrg:
            g1_mlp.append(
                symmetrization_op(
                    g2,
                    h2,
                    nlist_mask,
                    sw,
                    self.axis_neuron,
                    smooth=self.smooth,
                    epsilon=self.epsilon,
                    use_sqrt_nnei=self.use_sqrt_nnei,
                )
            )

        if self.update_g1_has_drrd:
            assert gg1 is not None
            g1_mlp.append(
                symmetrization_op(
                    gg1,
                    h2,
                    nlist_mask,
                    sw,
                    self.axis_neuron,
                    smooth=self.smooth,
                    epsilon=self.epsilon,
                    use_sqrt_nnei=self.use_sqrt_nnei,
                )
            )

            # nf x nloc x [ng1+ng2+(axisxng2)+(axisxng1)]
            #                  conv   grrg      drrd
        g1_1 = self.act(self.linear1(xp.concat(g1_mlp, axis=-1)))
        g1_update.append(g1_1)

        if self.update_g1_has_attn:
            assert gg1 is not None
            assert self.loc_attn is not None
            g1_update.append(self.loc_attn(g1, gg1, nlist_mask, sw))

        # update
        if self.update_chnnl_2:
            g2_new = self.list_update(g2_update, "g2")
            h2_new = self.list_update(h2_update, "h2")
        else:
            g2_new, h2_new = g2, h2
        g1_new = self.list_update(g1_update, "g1")
        return g1_new, g2_new, h2_new

    def _call_atten2_block_dense(
        self,
        g2: Array,
        h2: Array,
        nnei: int,
        vacant_count: Array | None,
        atten2_cache: dict[str, Any],
    ) -> tuple[Array | None, Array | None]:
        """Compute g2/h2 attention updates via per-center block-dense GEMMs."""
        xp = array_api_compat.array_namespace(g2, h2)
        assert self.attn2g_map is not None
        a2m = self.attn2g_map
        block = atten2_cache["block"]
        h2_b = atten2_cache["h2_b"]
        h2h2t_b = atten2_cache["h2h2t_b"]
        sw_b = atten2_cache["sw_b"]
        theta_b = atten2_cache["theta_b"]
        sw_pad = atten2_cache.get("sw_pad")
        theta_pad = atten2_cache.get("theta_pad")
        h2_pad_const = atten2_cache.get("h2_pad")
        free_b = atten2_cache["free_center"]
        n_total = block.n_total
        nh = a2m.head_num
        nd = a2m.hidden_dim
        ng2 = g2.shape[-1]

        def _run_chunk(
            g2_c: Array,
            h2_c: Array,
            h2h2t_c: Array | None,
            valid_c: Array,
            sw_c: Array | None,
            theta_c: Array | None,
            free_c: Array | None,
            deg_c: Array,
            vc_c: Array | None,
        ) -> tuple[Array | None, Array | None]:
            c_len, d_len = g2_c.shape[0], g2_c.shape[1]
            g2qk = xp.reshape(a2m.mapqk(g2_c), (c_len, d_len, nd, nh * 2))
            g2qk = xp.permute_dims(g2qk, (0, 3, 1, 2))
            g2q = g2qk[:, :nh, :, :]
            g2k = g2qk[:, nh:, :, :]
            attnw = xp.matmul(g2q, xp.matrix_transpose(g2k)) / nd**0.5
            if h2h2t_c is None:
                h2h2t_c = xp.matmul(h2_c, xp.matrix_transpose(h2_c))
            if a2m.has_gate:
                attnw = attnw * h2h2t_c[:, None, :, :]
            attnw = block_dense_softmax(
                attnw,
                valid_c,
                smooth=a2m.smooth,
                shift=a2m.attnw_shift,
                sw_b=sw_c,
                theta_b=theta_c,
                free_b=free_c,
                degree=deg_c,
                sel=nnei,
                vacant_count=vc_c,
                allow_masked_keys_in_smooth=False,
            )
            aa = attnw * (h2h2t_c[:, None, :, :] / 3.0**0.5)
            g2_out_c = None
            if self.update_g2_has_attn:
                assert self.attn2_mh_apply is not None
                mha = self.attn2_mh_apply
                g2v = xp.reshape(mha.mapv(g2_c), (c_len, d_len, ng2, nh))
                g2v = xp.permute_dims(g2v, (0, 3, 1, 2))
                ret_g2 = xp.matmul(aa, g2v)
                ret_g2 = xp.permute_dims(ret_g2, (0, 2, 3, 1))
                ret_g2 = xp.reshape(ret_g2, (c_len, d_len, ng2 * nh))
                g2_out_c = mha.head_map(ret_g2)
            h2_out_c = None
            if self.update_h2:
                assert self.attn2_ev_apply is not None
                ev = self.attn2_ev_apply
                ret_h2 = xp.matmul(aa, h2_c[:, None, :, :])
                ret_h2 = xp.permute_dims(ret_h2, (0, 2, 3, 1))
                h2_out_c = xp.squeeze(ev.head_map(ret_h2), axis=-1)
            return g2_out_c, h2_out_c

        chunk_channels = (
            max(ng2, ng2 * nh, 2 * nd * nh)
            + 3
            + (1 if a2m.smooth else 0)
            + (1 if theta_b is not None or theta_pad is not None else 0)
        )
        chunk = block_center_chunk_size(
            n_total, block.dmax, nh, g2, channels=chunk_channels
        )
        if not isinstance(n_total, int) or chunk >= n_total:
            g2_b = block.gather(g2)
            if h2_b is None:
                h2_b = (
                    block.gather_padded(h2_pad_const)
                    if h2_pad_const is not None
                    else block.gather(h2)
                )
            if sw_b is None and sw_pad is not None:
                sw_b = block.gather_padded(sw_pad)
            if theta_b is None and theta_pad is not None:
                theta_b = block.gather_padded(theta_pad)
            g2_out_b, h2_out_b = _run_chunk(
                g2_b,
                h2_b,
                h2h2t_b,
                block.valid,
                sw_b,
                theta_b,
                free_b,
                block.degree,
                vacant_count,
            )
            g2_out = block.scatter_sum(g2_out_b) if g2_out_b is not None else None
            h2_out = block.scatter_sum(h2_out_b) if h2_out_b is not None else None
            return g2_out, h2_out

        g2_pad = block.pad_edge(g2)
        h2_pad = (
            h2_pad_const
            if h2_pad_const is not None
            else (block.pad_edge(h2) if h2_b is None else None)
        )
        g2_val_chunks: list[Array] = []
        g2_idx_chunks: list[Array] = []
        h2_val_chunks: list[Array] = []
        h2_idx_chunks: list[Array] = []
        for c0 in range(0, n_total, chunk):
            c1 = min(c0 + chunk, n_total)
            g2_c = block.gather_padded(g2_pad, c0, c1)
            if h2_b is not None:
                h2_c = h2_b[c0:c1, ...]
            else:
                assert h2_pad is not None
                h2_c = block.gather_padded(h2_pad, c0, c1)
            sw_c = (
                sw_b[c0:c1, ...]
                if sw_b is not None
                else (
                    block.gather_padded(sw_pad, c0, c1) if sw_pad is not None else None
                )
            )
            theta_c = (
                theta_b[c0:c1, ...]
                if theta_b is not None
                else (
                    block.gather_padded(theta_pad, c0, c1)
                    if theta_pad is not None
                    else None
                )
            )
            g2_c_out, h2_c_out = _run_chunk(
                g2_c,
                h2_c,
                h2h2t_b[c0:c1, ...] if h2h2t_b is not None else None,
                block.valid[c0:c1, ...],
                sw_c,
                theta_c,
                free_b[c0:c1, ...] if free_b is not None else None,
                block.degree[c0:c1, ...],
                vacant_count[c0:c1, ...] if vacant_count is not None else None,
            )
            if g2_c_out is not None:
                v_c, i_c = block.extract_chunk_scatter(g2_c_out, c0, c1)
                g2_val_chunks.append(v_c)
                if i_c is not None:
                    g2_idx_chunks.append(i_c)
            if h2_c_out is not None:
                v_c, i_c = block.extract_chunk_scatter(h2_c_out, c0, c1)
                h2_val_chunks.append(v_c)
                if i_c is not None:
                    h2_idx_chunks.append(i_c)
        g2_out = (
            block.scatter_extracted(g2_val_chunks, g2_idx_chunks, g2, g2.shape[1:])
            if self.update_g2_has_attn
            else None
        )
        h2_out = (
            block.scatter_extracted(h2_val_chunks, h2_idx_chunks, h2, h2.shape[1:])
            if self.update_h2
            else None
        )
        return g2_out, h2_out

    def call_graph(
        self,
        g1: Array,
        g2: Array,
        h2: Array,
        src: Array,
        dst: Array,
        edge_mask: Array,
        sw: Array,
        n_total: int,
        nnei: int,
        pairs: tuple[Array, Array, Array] | None = None,
        *,
        vacant_count: Array | None = None,
        theta_edge: Array | None = None,
        free_center: Array | None = None,
        atten2_cache: dict[str, Any] | None = None,
    ) -> tuple[Array, Array, Array]:
        """Graph twin of :meth:`call`. One residual update of (g1, g2, h2) on
        the flat node/edge axes; the neighbor axis of every dense reduction is
        replaced by segment ops over ``dst``.

        Parameters
        ----------
        g1
            Flat node-wise atomic invariant rep, with shape [n_total, ng1].
            Unlike :meth:`call`, this is the FULL node channel with no
            local/ghost slice: ghost-free graphs have no ghosts, and extended
            (multi-rank) graphs deliberately compute ghost rows here and let
            the later communication step overwrite them.
        g2
            Flat edge-wise pair invariant rep, with shape [n_edge, ng2].
        h2
            Flat edge-wise pair equivariant rep, with shape [n_edge, 3].
        src
            Source (neighbor) node index of each edge, with shape [n_edge].
        dst
            Destination (center) node index of each edge, with shape [n_edge].
        edge_mask
            Edge mask, where zero means no edge, with shape [n_edge].
        sw
            The switch function, with shape [n_edge].
        n_total
            Total number of nodes.
        nnei
            The block sel: the smooth-branch normalization constant AND the
            fixed dense softmax width for the attention phantom-count
            compensation (see :meth:`Atten2Map.call_graph`).
        pairs
            ``(q_e, k_e, pair_mask)`` from
            :func:`~deepmd.dpmodel.neighbor.graph.center_edge_pairs`.
            Required iff ``self.update_g2_has_attn or self.update_h2``.
        vacant_count
            Vacant keys per center for smooth attention in bounded neighborhoods.
        theta_edge
            Optional precomputed per-edge slot occupancy from
            :func:`_slot_occupancy` for smooth attention.
        free_center
            Optional precomputed per-center unoccupied slot capacity.
        atten2_cache
            Optional layer-invariant per-center block-dense topology and
            cached geometry/switch buffers shared across layers.

        Returns
        -------
        g1_new : [n_total, ng1]     updated node channel
        g2_new : [n_edge, ng2]      updated edge channel, invariant
        h2_new : [n_edge, 3]        updated edge channel, equivariant
        """
        xp = array_api_compat.array_namespace(g1, g2, h2)
        cal_gg1 = (
            self.update_g1_has_drrd
            or self.update_g1_has_conv
            or self.update_g1_has_attn
            or self.update_g2_has_g1g1
        )
        e_tot = g2.shape[0]

        g2_update: list[Array] = [g2]
        h2_update: list[Array] = [h2]
        g1_update: list[Array] = [g1]
        g1_mlp: list[Array] = [g1] if not self.g1_out_mlp else []
        if self.g1_out_mlp:
            assert self.g1_self_mlp is not None
            g1_update.append(self.act(self.g1_self_mlp(g1)))

        gg1 = xp.take(g1, src, axis=0) if cal_gg1 else None  # (E, ng1)

        if self.update_chnnl_2:
            assert self.linear2 is not None
            g2_update.append(self.act(self.linear2(g2)))

            if self.update_g2_has_g1g1:
                assert self.proj_g1g1g2 is not None
                g2_update.append(
                    self.proj_g1g1g2(
                        self._update_g2_g1g1_graph(g1, src, dst, edge_mask, sw)
                    )
                )

            if self.update_g2_has_attn or self.update_h2:
                assert self.attn2g_map is not None
                if atten2_cache is not None:
                    g2_2, h2_2 = self._call_atten2_block_dense(
                        g2, h2, nnei, vacant_count, atten2_cache
                    )
                    if self.update_g2_has_attn:
                        assert g2_2 is not None
                        assert self.attn2_lm is not None
                        g2_update.append(self.attn2_lm(g2_2))
                    if self.update_h2:
                        assert h2_2 is not None
                        h2_update.append(h2_2)
                else:
                    assert pairs is not None, (
                        "center_edge_pairs required for g2 attention on the graph path"
                    )
                    q_e, k_e, pair_mask = pairs
                    AAg = self.attn2g_map.call_graph(
                        g2,
                        h2,
                        sw,
                        q_e,
                        k_e,
                        pair_mask,
                        e_tot,
                        nnei,
                        vacant_count=(
                            xp_take_rows(vacant_count, dst)
                            if vacant_count is not None
                            else None
                        ),
                    )  # (P, nh)
                    if self.update_g2_has_attn:
                        assert self.attn2_mh_apply is not None
                        assert self.attn2_lm is not None
                        g2_2 = self.attn2_mh_apply.call_graph(AAg, g2, q_e, k_e, e_tot)
                        g2_update.append(self.attn2_lm(g2_2))
                    if self.update_h2:
                        assert self.attn2_ev_apply is not None
                        h2_update.append(
                            self.attn2_ev_apply.call_graph(AAg, h2, q_e, k_e, e_tot)
                        )

        if self.update_g1_has_conv:
            assert gg1 is not None
            g1_conv = self._update_g1_conv_graph(
                gg1, g2, edge_mask, sw, dst, n_total, nnei
            )
            if not self.g1_out_conv:
                g1_mlp.append(g1_conv)
            else:
                g1_update.append(g1_conv)

        if self.update_g1_has_grrg:
            g1_mlp.append(
                symmetrization_op_graph(
                    g2,
                    h2,
                    edge_mask,
                    sw,
                    dst,
                    n_total,
                    nnei,
                    self.axis_neuron,
                    smooth=self.smooth,
                    epsilon=self.epsilon,
                    use_sqrt_nnei=self.use_sqrt_nnei,
                )
            )

        if self.update_g1_has_drrd:
            assert gg1 is not None
            g1_mlp.append(
                symmetrization_op_graph(
                    gg1,
                    h2,
                    edge_mask,
                    sw,
                    dst,
                    n_total,
                    nnei,
                    self.axis_neuron,
                    smooth=self.smooth,
                    epsilon=self.epsilon,
                    use_sqrt_nnei=self.use_sqrt_nnei,
                )
            )

        g1_1 = self.act(self.linear1(xp.concat(g1_mlp, axis=-1)))
        g1_update.append(g1_1)

        if self.update_g1_has_attn:
            assert gg1 is not None
            assert self.loc_attn is not None
            g1_update.append(
                self.loc_attn.call_graph(
                    g1,
                    gg1,
                    edge_mask,
                    sw,
                    dst,
                    n_total,
                    nnei,
                    vacant_count=vacant_count,
                    theta=theta_edge,
                    free_capacity=free_center,
                    src=src,
                )
            )

        if self.update_chnnl_2:
            g2_new = self.list_update(g2_update, "g2")
            h2_new = self.list_update(h2_update, "h2")
        else:
            g2_new, h2_new = g2, h2
        g1_new = self.list_update(g1_update, "g1")
        return g1_new, g2_new, h2_new

    def list_update_res_avg(
        self,
        update_list: list[Array],
    ) -> Array:
        nitem = len(update_list)
        uu = update_list[0]
        for ii in range(1, nitem):
            uu = uu + update_list[ii]
        return uu / (float(nitem) ** 0.5)

    def list_update_res_incr(self, update_list: list[Array]) -> Array:
        nitem = len(update_list)
        uu = update_list[0]
        scale = 1.0 / (float(nitem - 1) ** 0.5) if nitem > 1 else 0.0
        for ii in range(1, nitem):
            uu = uu + scale * update_list[ii]
        return uu

    def list_update_res_residual(
        self, update_list: list[Array], update_name: str = "g1"
    ) -> Array:
        nitem = len(update_list)
        uu = update_list[0]
        if update_name == "g1":
            for ii, vv in enumerate(self.g1_residual):
                uu = uu + vv * update_list[ii + 1]
        elif update_name == "g2":
            for ii, vv in enumerate(self.g2_residual):
                uu = uu + vv * update_list[ii + 1]
        elif update_name == "h2":
            for ii, vv in enumerate(self.h2_residual):
                uu = uu + vv * update_list[ii + 1]
        else:
            raise NotImplementedError
        return uu

    def list_update(self, update_list: list[Array], update_name: str = "g1") -> Array:
        if self.update_style == "res_avg":
            return self.list_update_res_avg(update_list)
        elif self.update_style == "res_incr":
            return self.list_update_res_incr(update_list)
        elif self.update_style == "res_residual":
            return self.list_update_res_residual(update_list, update_name=update_name)
        else:
            raise RuntimeError(f"unknown update style {self.update_style}")

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        data = {
            "@class": "RepformerLayer",
            "@version": 2,
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "sel": self.sel,
            "ntypes": self.ntypes,
            "g1_dim": self.g1_dim,
            "g2_dim": self.g2_dim,
            "axis_neuron": self.axis_neuron,
            "update_chnnl_2": self.update_chnnl_2,
            "update_g1_has_conv": self.update_g1_has_conv,
            "update_g1_has_drrd": self.update_g1_has_drrd,
            "update_g1_has_grrg": self.update_g1_has_grrg,
            "update_g1_has_attn": self.update_g1_has_attn,
            "update_g2_has_g1g1": self.update_g2_has_g1g1,
            "update_g2_has_attn": self.update_g2_has_attn,
            "update_h2": self.update_h2,
            "attn1_hidden": self.attn1_hidden,
            "attn1_nhead": self.attn1_nhead,
            "attn2_hidden": self.attn2_hidden,
            "attn2_nhead": self.attn2_nhead,
            "attn2_has_gate": self.attn2_has_gate,
            "activation_function": self.activation_function,
            "update_style": self.update_style,
            "smooth": self.smooth,
            "precision": self.precision,
            "trainable_ln": self.trainable_ln,
            "use_sqrt_nnei": self.use_sqrt_nnei,
            "g1_out_conv": self.g1_out_conv,
            "g1_out_mlp": self.g1_out_mlp,
            "ln_eps": self.ln_eps,
            "linear1": self.linear1.serialize(),
        }
        if self.update_chnnl_2:
            data.update(
                {
                    "linear2": self.linear2.serialize(),
                }
            )
        if self.update_g1_has_conv:
            data.update(
                {
                    "proj_g1g2": self.proj_g1g2.serialize(),
                }
            )
        if self.update_g2_has_g1g1:
            data.update(
                {
                    "proj_g1g1g2": self.proj_g1g1g2.serialize(),
                }
            )
        if self.update_g2_has_attn or self.update_h2:
            data.update(
                {
                    "attn2g_map": self.attn2g_map.serialize(),
                }
            )
            if self.update_g2_has_attn:
                data.update(
                    {
                        "attn2_mh_apply": self.attn2_mh_apply.serialize(),
                        "attn2_lm": self.attn2_lm.serialize(),
                    }
                )

            if self.update_h2:
                data.update(
                    {
                        "attn2_ev_apply": self.attn2_ev_apply.serialize(),
                    }
                )
        if self.update_g1_has_attn:
            data.update(
                {
                    "loc_attn": self.loc_attn.serialize(),
                }
            )
        if self.g1_out_mlp:
            data.update(
                {
                    "g1_self_mlp": self.g1_self_mlp.serialize(),
                }
            )
        if self.update_style == "res_residual":
            data.update(
                {
                    "@variables": {
                        "g1_residual": [to_numpy_array(aa) for aa in self.g1_residual],
                        "g2_residual": [to_numpy_array(aa) for aa in self.g2_residual],
                        "h2_residual": [to_numpy_array(aa) for aa in self.h2_residual],
                    }
                }
            )
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "RepformerLayer":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        linear1 = data.pop("linear1")
        update_chnnl_2 = data["update_chnnl_2"]
        update_g1_has_conv = data["update_g1_has_conv"]
        update_g2_has_g1g1 = data["update_g2_has_g1g1"]
        update_g2_has_attn = data["update_g2_has_attn"]
        update_h2 = data["update_h2"]
        update_g1_has_attn = data["update_g1_has_attn"]
        update_style = data["update_style"]
        g1_out_mlp = data["g1_out_mlp"]

        linear2 = data.pop("linear2", None)
        proj_g1g2 = data.pop("proj_g1g2", None)
        proj_g1g1g2 = data.pop("proj_g1g1g2", None)
        attn2g_map = data.pop("attn2g_map", None)
        attn2_mh_apply = data.pop("attn2_mh_apply", None)
        attn2_lm = data.pop("attn2_lm", None)
        attn2_ev_apply = data.pop("attn2_ev_apply", None)
        loc_attn = data.pop("loc_attn", None)
        g1_self_mlp = data.pop("g1_self_mlp", None)
        variables = data.pop("@variables", {})
        g1_residual = variables.get("g1_residual", data.pop("g1_residual", []))
        g2_residual = variables.get("g2_residual", data.pop("g2_residual", []))
        h2_residual = variables.get("h2_residual", data.pop("h2_residual", []))

        obj = cls(**data)
        obj.linear1 = NativeLayer.deserialize(linear1)
        if update_chnnl_2:
            assert isinstance(linear2, dict)
            obj.linear2 = NativeLayer.deserialize(linear2)
        if update_g1_has_conv:
            assert isinstance(proj_g1g2, dict)
            obj.proj_g1g2 = NativeLayer.deserialize(proj_g1g2)
        if update_g2_has_g1g1:
            assert isinstance(proj_g1g1g2, dict)
            obj.proj_g1g1g2 = NativeLayer.deserialize(proj_g1g1g2)
        if update_g2_has_attn or update_h2:
            assert isinstance(attn2g_map, dict)
            obj.attn2g_map = Atten2Map.deserialize(attn2g_map)
            if update_g2_has_attn:
                assert isinstance(attn2_mh_apply, dict)
                assert isinstance(attn2_lm, dict)
                obj.attn2_mh_apply = Atten2MultiHeadApply.deserialize(attn2_mh_apply)
                obj.attn2_lm = LayerNorm.deserialize(attn2_lm)
            if update_h2:
                assert isinstance(attn2_ev_apply, dict)
                obj.attn2_ev_apply = Atten2EquiVarApply.deserialize(attn2_ev_apply)
        if update_g1_has_attn:
            assert isinstance(loc_attn, dict)
            obj.loc_attn = LocalAtten.deserialize(loc_attn)
        if g1_out_mlp:
            assert isinstance(g1_self_mlp, dict)
            obj.g1_self_mlp = NativeLayer.deserialize(g1_self_mlp)
        if update_style == "res_residual":
            obj.g1_residual = g1_residual
            obj.g2_residual = g2_residual
            obj.h2_residual = h2_residual
        return obj
