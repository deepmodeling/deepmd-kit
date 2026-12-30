# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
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
    compute_exp_sw,
    compute_smooth_weight,
)
from deepmd.dpmodel.neighbor.exclusions import (
    PairExcludeMask,
)
from deepmd.dpmodel.neighbor.graph import (
    NeighborGraph,
    center_edge_pairs,
    graph_angle_cos,
    segment_sum,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    mixed_slots,
)
from deepmd.dpmodel.nn.network import (
    NativeLayer,
    get_activation_fn,
    get_graph_index,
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
    neighbor_capacity,
)
from .repformers import (
    _cal_grrg,
    _cal_hg,
    _make_nei_g1,
    _statically_compatible_shape,
    get_residual,
    symmetrization_op,
)


@DescriptorBlock.register("se_repflow")
class DescrptBlockRepflows(NativeOP, DescriptorBlock):
    r"""
    The repflow descriptor block.

    The repflow descriptor maintains three types of representations and updates them
    iteratively through message passing:

    - **Node representation** :math:`\mathbf{n}^i \in \mathbb{R}^{n_{dim}}`: single-atom features
    - **Edge representation** :math:`\mathbf{e}^{ij} \in \mathbb{R}^{e_{dim}}`: pair-atom features
    - **Angle representation** :math:`\mathbf{a}^{ijk} \in \mathbb{R}^{a_{dim}}`: three-body features

    The update equations for layer :math:`l` are:

    .. math::
        \mathbf{n}^{i,l+1} = \mathbf{n}^{i,l} + \text{MLP}_n\left(\sum_{j \in \mathcal{N}(i)} \mathbf{e}^{ij,l}\right),

    .. math::
        \mathbf{e}^{ij,l+1} = \mathbf{e}^{ij,l} + \text{MLP}_e\left([\mathbf{n}^{i,l}, \mathbf{n}^{j,l}, \mathbf{e}^{ij,l}, \sum_k \mathbf{a}^{ijk,l}]\right),

    .. math::
        \mathbf{a}^{ijk,l+1} = \mathbf{a}^{ijk,l} + \text{MLP}_a\left([\mathbf{e}^{ij,l}, \mathbf{e}^{ik,l}, \cos\theta_{jik}]\right).

    The final descriptor is computed via symmetrization:

    .. math::
        \mathcal{D}^i = \frac{1}{N_c^2} (\mathcal{N}^i)^T \mathcal{E}^i (\mathcal{E}^i)^T \mathcal{N}^i_<,

    where :math:`\mathcal{N}^i_<` denotes the first `axis_neuron` columns of :math:`\mathcal{N}^i`.

    Parameters
    ----------
    n_dim : int, optional
        The dimension of node representation.
    e_dim : int, optional
        The dimension of edge representation.
    a_dim : int, optional
        The dimension of angle representation.
    nlayers : int, optional
        Number of repflow layers.
    e_rcut : float, optional
        The edge cut-off radius.
    e_rcut_smth : float, optional
        Where to start smoothing for edge. For example the 1/r term is smoothed from rcut to rcut_smth.
    e_sel : int, optional
        Maximum number of selected edge neighbors. Must be positive for normalization.
    a_rcut : float, optional
        The angle cut-off radius.
    a_rcut_smth : float, optional
        Where to start smoothing for angle. For example the 1/r term is smoothed from rcut to rcut_smth.
    a_sel : int, optional
        Maximally possible number of selected angle neighbors.
    a_compress_rate : int, optional
        The compression rate for angular messages. The default value is 0, indicating no compression.
        If a non-zero integer c is provided, the node and edge dimensions will be compressed
        to a_dim/c and a_dim/2c, respectively, within the angular message.
    a_compress_e_rate : int, optional
        The extra compression rate for edge in angular message compression. The default value is 1.
        When using angular message compression with a_compress_rate c and a_compress_e_rate c_e,
        the edge dimension will be compressed to (c_e * a_dim / 2c) within the angular message.
    a_compress_use_split : bool, optional
        Whether to split first sub-vectors instead of linear mapping during angular message compression.
        The default value is False.
    n_multi_edge_message : int, optional
        The head number of multiple edge messages to update node feature.
        Default is 1, indicating one head edge message.
    axis_neuron : int, optional
        The number of dimension of submatrix in the symmetrization ops.
    update_angle : bool, optional
        Where to update the angle rep. If not, only node and edge rep will be used.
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
    fix_stat_std : float, optional
        If non-zero (default is 0.3), use this constant as the normalization standard deviation
        instead of computing it from data statistics.
    optim_update : bool, optional
        Whether to enable the optimized update method.
        Uses a more efficient process when enabled. Defaults to True
    smooth_edge_update : bool, optional
        Whether to make edge update smooth.
        If True, the edge update from angle message will not use self as padding.
    edge_init_use_dist : bool, optional
        Whether to use direct distance r to initialize the edge features instead of 1/r.
        Note that when using this option, the activation function will not be used when initializing edge features.
    use_exp_switch : bool, optional
        Whether to use an exponential switch function instead of a polynomial one in the neighbor update.
        The exponential switch function ensures neighbor contributions smoothly diminish as the interatomic distance
        `r` approaches the cutoff radius `rcut`. Specifically, the function is defined as:
        s(r) = \\exp(-\\exp(20 * (r - rcut_smth) / rcut_smth)) for 0 < r \\leq rcut, and s(r) = 0 for r > rcut.
        Here, `rcut_smth` is an adjustable smoothing factor and `rcut_smth` should be chosen carefully
        according to `rcut`, ensuring s(r) approaches zero smoothly at the cutoff.
        Typical recommended values are `rcut_smth` = 5.3 for `rcut` = 6.0, and 3.5 for `rcut` = 4.0.
    use_dynamic_sel : bool, optional
        Whether to dynamically select neighbors within the cutoff radius.
        If True, the exact number of neighbors within the cutoff radius is used
        without padding to a fixed selection numbers.
        When enabled, users can safely set larger values for `e_sel` or `a_sel` (e.g., 1200 or 300, respectively)
        to guarantee capturing all neighbors within the cutoff radius.
        Note that when using dynamic selection, the `smooth_edge_update` must be True.
    sel_reduce_factor : float, optional
        Reduction factor applied to neighbor-scale normalization when `use_dynamic_sel` is True.
        In the dynamic selection case, neighbor-scale normalization will use `e_sel / sel_reduce_factor`
        or `a_sel / sel_reduce_factor` instead of the raw `e_sel` or `a_sel` values,
        accommodating larger selection numbers.
    use_loc_mapping : bool, optional
        Whether to use local atom index mapping in training or non-parallel inference.
        When True, local indexing and mapping are applied to neighbor lists and embeddings during descriptor computation.
    ntypes : int
        Number of element types
    activation_function : str, optional
        The activation function in the embedding net.
    set_davg_zero : bool, optional
        Set the normalization average to zero.
    precision : str, optional
        The precision of the embedding net parameters.
    exclude_types : list[list[int]], optional
        The excluded pairs of types which have no interaction with each other.
        For example, `[[0, 1]]` means no interaction between type 0 and type 1.
    env_protection : float, optional
        Protection parameter to prevent division by zero errors during environment matrix calculations.
        For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection.
    seed : int, optional
        Random seed for parameter initialization.
    trainable : bool, default: True
        Whether the block is trainable
    """

    def __init__(
        self,
        e_rcut: float,
        e_rcut_smth: float,
        e_sel: int,
        a_rcut: float,
        a_rcut_smth: float,
        a_sel: int,
        ntypes: int,
        nlayers: int = 6,
        n_dim: int = 128,
        e_dim: int = 64,
        a_dim: int = 64,
        a_compress_rate: int = 0,
        a_compress_e_rate: int = 1,
        a_compress_use_split: bool = False,
        n_multi_edge_message: int = 1,
        axis_neuron: int = 4,
        update_angle: bool = True,
        activation_function: str = "silu",
        update_style: str = "res_residual",
        update_residual: float = 0.1,
        update_residual_init: str = "const",
        set_davg_zero: bool = True,
        exclude_types: list[tuple[int, int]] = [],
        env_protection: float = 0.0,
        precision: str = "float64",
        fix_stat_std: float = 0.3,
        optim_update: bool = True,
        smooth_edge_update: bool = False,
        edge_init_use_dist: bool = False,
        use_exp_switch: bool = False,
        use_dynamic_sel: bool = False,
        sel_reduce_factor: float = 10.0,
        sequential_update: bool = False,
        use_loc_mapping: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.e_rcut = float(e_rcut)
        self.e_rcut_smth = float(e_rcut_smth)
        self.e_sel = e_sel
        self.a_rcut = float(a_rcut)
        self.a_rcut_smth = float(a_rcut_smth)
        self.a_sel = a_sel
        self.ntypes = ntypes
        self.nlayers = nlayers
        sel = [e_sel] if isinstance(e_sel, int) else e_sel
        self.nnei = neighbor_capacity(sel, "e_sel")
        self.ndescrpt = self.nnei * 4  # use full descriptor.
        assert len(sel) == 1
        self.sel = sel
        self.rcut = e_rcut
        self.rcut_smth = e_rcut_smth
        self.sec = self.sel
        self.split_sel = self.sel
        self.a_compress_rate = a_compress_rate
        self.a_compress_e_rate = a_compress_e_rate
        self.n_multi_edge_message = n_multi_edge_message
        self.axis_neuron = axis_neuron
        self.set_davg_zero = set_davg_zero
        self.fix_stat_std = fix_stat_std
        self.set_stddev_constant = fix_stat_std != 0.0
        self.a_compress_use_split = a_compress_use_split
        self.optim_update = optim_update
        self.smooth_edge_update = smooth_edge_update
        self.edge_init_use_dist = edge_init_use_dist
        self.use_exp_switch = use_exp_switch
        self.use_dynamic_sel = use_dynamic_sel
        self.use_loc_mapping = use_loc_mapping
        self.sel_reduce_factor = sel_reduce_factor
        self.sequential_update = sequential_update
        if self.use_dynamic_sel and not self.smooth_edge_update:
            raise NotImplementedError(
                "smooth_edge_update must be True when use_dynamic_sel is True!"
            )
        if self.sel_reduce_factor <= 0:
            raise ValueError(
                f"`sel_reduce_factor` must be > 0, got {self.sel_reduce_factor}"
            )

        self.n_dim = n_dim
        self.e_dim = e_dim
        self.a_dim = a_dim
        self.update_angle = update_angle

        self.activation_function = activation_function
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.act = get_activation_fn(self.activation_function)
        self.prec = PRECISION_DICT[precision]

        # order matters, placed after the assignment of self.ntypes
        self.reinit_exclude(exclude_types)
        self.env_protection = env_protection
        self.precision = precision
        self.epsilon = 1e-4
        self.seed = seed

        self.edge_embd = NativeLayer(
            1,
            self.e_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.angle_embd = NativeLayer(
            1,
            self.a_dim,
            precision=precision,
            bias=False,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )
        layers = []
        for ii in range(nlayers):
            layers.append(
                RepFlowLayer(
                    e_rcut=self.e_rcut,
                    e_rcut_smth=self.e_rcut_smth,
                    e_sel=self.sel,
                    a_rcut=self.a_rcut,
                    a_rcut_smth=self.a_rcut_smth,
                    a_sel=self.a_sel,
                    ntypes=self.ntypes,
                    n_dim=self.n_dim,
                    e_dim=self.e_dim,
                    a_dim=self.a_dim,
                    a_compress_rate=self.a_compress_rate,
                    a_compress_use_split=self.a_compress_use_split,
                    a_compress_e_rate=self.a_compress_e_rate,
                    n_multi_edge_message=self.n_multi_edge_message,
                    axis_neuron=self.axis_neuron,
                    update_angle=self.update_angle,
                    activation_function=self.activation_function,
                    update_style=self.update_style,
                    update_residual=self.update_residual,
                    update_residual_init=self.update_residual_init,
                    precision=precision,
                    optim_update=self.optim_update,
                    use_dynamic_sel=self.use_dynamic_sel,
                    sel_reduce_factor=self.sel_reduce_factor,
                    sequential_update=self.sequential_update,
                    smooth_edge_update=self.smooth_edge_update,
                    seed=child_seed(child_seed(seed, 1), ii),
                    trainable=trainable,
                )
            )
        self.layers = layers

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat_edge = EnvMat(
            self.e_rcut,
            self.e_rcut_smth,
            protection=self.env_protection,
            use_exp_switch=self.use_exp_switch,
        )
        self.env_mat_angle = EnvMat(
            self.a_rcut,
            self.a_rcut_smth,
            protection=self.env_protection,
            use_exp_switch=self.use_exp_switch,
        )
        self.mean = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.stddev = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])
        if self.set_stddev_constant:
            self.stddev = self.stddev * self.fix_stat_std

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.e_rcut

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.e_rcut_smth

    def get_nsel(self) -> int:
        """Returns the number of selected atoms in the cut-off radius."""
        return sum(self.sel)

    def get_sel(self) -> list[int]:
        """Returns the number of selected atoms for each type."""
        return self.sel

    def get_ntypes(self) -> int:
        """Returns the number of element types."""
        return self.ntypes

    def get_dim_out(self) -> int:
        """Returns the output dimension."""
        return self.dim_out

    def get_dim_in(self) -> int:
        """Returns the input dimension."""
        return self.dim_in

    def get_dim_emb(self) -> int:
        """Returns the embedding dimension e_dim."""
        return self.e_dim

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

    def get_env_protection(self) -> float:
        """Returns the protection of building environment matrix."""
        return self.env_protection

    @property
    def dim_out(self) -> int:
        """Returns the output dimension of this descriptor."""
        return self.n_dim

    @property
    def dim_in(self) -> int:
        """Returns the atomic input dimension of this descriptor."""
        return self.n_dim

    @property
    def dim_emb(self) -> int:
        """Returns the embedding dimension e_dim."""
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
            One dictionary of sampled arrays per system, or a callable that
            loads the samples only when the statistics need to be computed.
        path : Optional[DPPath]
            The path to the stat file.

        """
        if self.set_stddev_constant and self.set_davg_zero:
            return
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
        if not self.set_stddev_constant:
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
        node_ebd: Array,
        feature_mapping: FeatureMapping | None,
        comm_dict: dict | None,
        nall: int,
        nloc: int,
    ) -> Array:
        """Extend local node rows unless the neighbor list addresses owners."""
        del comm_dict, nall, nloc
        if self.use_loc_mapping:
            return node_ebd
        if feature_mapping is None:
            raise ValueError(
                "`mapping` is required when use_loc_mapping=False unless "
                "`_exchange_ghosts` is overridden for parallel comm handling."
            )
        return feature_mapping.gather(node_ebd)

    @staticmethod
    def _exchange_ghosts_graph(rows: Array, comm_dict: dict) -> Array:
        """Refresh halo features in graph order before a message-passing layer."""
        raise NotImplementedError(
            "Graph communication requires a backend with halo exchange."
        )

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        node_ebd: Array,
        comm_dict: dict | None = None,
    ) -> tuple[Array, Array]:
        """Update node embeddings using the bounded, distance-ordered graph.

        Parameters
        ----------
        graph
            Mixed neighborhood after the model selection and pair exclusions.
            Source indices address owner rows or explicit halo rows.
        atype
            Atom types with shape (N,).
        node_ebd
            Input embeddings, including any frame conditioning, with shape
            (N, n_dim).
        comm_dict
            Local owner indices for all frames or a single-frame inter-rank plan.
            Omit when edges address local owners directly.

        Returns
        -------
        Array
            Invariant node features with shape (N, n_dim).
        Array
            Rotation matrices with shape (N, e_dim, 3).
        """
        if (
            self.use_loc_mapping
            and comm_dict is not None
            and "owner_index" not in comm_dict
        ):
            raise RuntimeError(
                "RepFlow inter-rank exchange is incompatible with use_loc_mapping=True."
            )

        xp = array_api_compat.array_namespace(graph.edge_vec)
        n_nodes = atype.shape[0]
        # Descriptor exclusions leave holes in the angular prefix and in
        # slot-dependent statistics. Their switch vanishes in every reduction.
        keep = None
        if self.emask.get_exclude_types():
            keep = self.emask.build_edge_exclude_mask(graph.edge_index, atype) != 0
        group = mixed_slots(graph, n_nodes, keep=keep)
        rows = slot_env_mat(
            graph,
            atype,
            group.edges,
            group.slot,
            self.mean,
            self.stddev,
            self.e_rcut,
            self.e_rcut_smth,
            self.env_protection,
            precision=self.precision,
            use_exp_switch=self.use_exp_switch,
        )
        src = xp_take_rows(graph.edge_index[0, :], group.edges)
        edge_index = (rows.dst, src)
        sw, h2 = rows.sw[:, 0], rows.env[:, 1:]
        if self.edge_init_use_dist:
            edge_ebd = self.edge_embd(rows.length)
        else:
            edge_ebd = self.act(self.edge_embd(rows.env[:, :1]))

        angle_index = angle_ebd = a_sw = angular = None
        if self.update_angle and self.nlayers:
            distance = rows.length[:, 0]
            angular = (group.slot < self.a_sel) & (distance < self.a_rcut)
            ij, ik, _ = center_edge_pairs(rows.dst, angular, n_nodes, presorted=True)
            angle_index = (xp_take_rows(rows.dst, ij), ij, ik)
            switch = compute_exp_sw if self.use_exp_switch else compute_smooth_weight
            weight = switch(distance, self.a_rcut_smth, self.a_rcut)
            a_sw = xp_take_rows(weight, ij) * xp_take_rows(weight, ik)

            cosine = graph_angle_cos((ij, ik), rows.vec, length=rows.length)
            angle_ebd = self.angle_embd(cosine[:, None] / (xp.pi**0.5))

        # Flat indices already include the frame offsets. The node axis is
        # shared by all frames, while each layer retains its batch axis.
        node_ebd = self.act(node_ebd)
        for layer in self.layers:
            if comm_dict is not None:
                node_ebd = self._exchange_ghosts_graph(node_ebd, comm_dict)
            nodes = node_ebd[None, ...]
            updated, edge_ebd, angle_ebd = layer._update(
                nodes,
                nodes,
                edge_ebd,
                h2,
                angle_ebd,
                sw,
                a_sw,
                angular,
                edge_index=edge_index,
                angle_index=angle_index,
            )
            node_ebd = updated[0, ...]

        factor = self.sel_reduce_factor if self.use_dynamic_sel else 1.0
        hg = _cal_hg_dynamic(
            edge_ebd,
            h2,
            sw,
            rows.dst,
            num_owner=n_nodes,
            nb=1,
            nloc=n_nodes,
            scale_factor=(self.nnei / factor) ** (-0.5),
        )
        return node_ebd, xp.matrix_transpose(hg[0, ...])

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        comm_dict: dict | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        nframes, nloc, nnei = nlist.shape
        nall = xp.reshape(coord_ext, (nframes, -1)).shape[1] // 3
        exclude_mask = self.emask.build_type_exclude_mask(nlist, atype_ext)
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        # nb x nloc x nnei
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nb x nloc x nnei x 4, nb x nloc x nnei x 3, nb x nloc x nnei x 1
        dmatrix, diff, sw = self.env_mat_edge.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        # nb x nloc x nnei
        nlist_mask = nlist != -1
        sw = xp.reshape(sw, (nframes, nloc, nnei))
        # beyond the cutoff sw should be 0.0
        sw = xp.where(nlist_mask, sw, xp.zeros_like(sw))

        # get angle nlist (maybe smaller)
        a_dist_mask = (safe_for_vector_norm(diff, axis=-1) < self.a_rcut)[
            :, :, : self.a_sel
        ]
        a_nlist = nlist[:, :, : self.a_sel]
        a_nlist = xp.where(a_dist_mask, a_nlist, xp.full_like(a_nlist, -1))

        _, a_diff, a_sw = self.env_mat_angle.call(
            coord_ext,
            atype_ext,
            a_nlist,
            self.mean[:, : self.a_sel, :],
            self.stddev[:, : self.a_sel, :],
        )

        # nb x nloc x a_nnei
        a_nlist_mask = a_nlist != -1
        a_sw = xp.reshape(a_sw, (nframes, nloc, self.a_sel))
        # beyond the cutoff sw should be 0.0
        a_sw = xp.where(a_nlist_mask, a_sw, xp.zeros_like(a_sw))
        # set all padding positions to index of 0
        # if a neighbor is real or not is indicated by nlist_mask
        nlist = xp.where(nlist == -1, xp.zeros_like(nlist), nlist)
        a_nlist = xp.where(a_nlist == -1, xp.zeros_like(a_nlist), a_nlist)

        # get node embedding
        # nb x nloc x tebd_dim
        atype_embd = xp_take_first_n(atype_embd_ext, 1, nloc)
        assert _statically_compatible_shape(
            atype_embd.shape, (nframes, nloc, self.n_dim)
        )

        node_ebd = self.act(atype_embd)

        # get edge and angle embedding input
        # nb x nloc x nnei x 1,  nb x nloc x nnei x 3
        # edge_input, h2 = xp.split(dmatrix, [1], axis=-1)
        # nb x nloc x nnei x 1
        if self.edge_init_use_dist:
            edge_input = safe_for_vector_norm(diff, axis=-1, keepdims=True)
        else:
            edge_input = dmatrix[:, :, :, :1]
        h2 = dmatrix[:, :, :, 1:]

        # nf x nloc x a_nnei x 3
        normalized_diff_i = a_diff / (
            safe_for_vector_norm(a_diff, axis=-1, keepdims=True) + 1e-6
        )
        # nf x nloc x 3 x a_nnei
        normalized_diff_j = xp.matrix_transpose(normalized_diff_i)
        # nf x nloc x a_nnei x a_nnei
        # 1 - 1e-6 for torch.acos stability
        cosine_ij = xp.matmul(normalized_diff_i, normalized_diff_j) * (1 - 1e-6)
        # nf x nloc x a_nnei x a_nnei x 1
        angle_input = xp.reshape(
            cosine_ij, (nframes, nloc, self.a_sel, self.a_sel, 1)
        ) / (xp.pi**0.5)

        if self.use_loc_mapping:
            assert mapping is not None
            flat_map = xp.reshape(mapping, (nframes, -1))
            nlist = xp.reshape(
                xp_take_along_axis(flat_map, xp.reshape(nlist, (nframes, -1)), axis=1),
                nlist.shape,
            )

        edge_index = angle_index = None
        if self.use_dynamic_sel:
            edge_index, angle_index = get_graph_index(
                nlist,
                nlist_mask,
                a_nlist_mask,
                nall,
                use_loc_mapping=self.use_loc_mapping,
            )
            a_sw = a_sw[:, :, :, None] * a_sw[:, :, None, :]
            edge_input = edge_input[nlist_mask]
            h2 = h2[nlist_mask]
            sw = sw[nlist_mask]
            pairs = a_nlist_mask[:, :, :, None] & a_nlist_mask[:, :, None, :]
            angle_input = angle_input[pairs]
            a_sw = a_sw[pairs]

        # nb x nloc x nnei x e_dim [OR] n_edge x e_dim
        if not self.edge_init_use_dist:
            edge_ebd = self.act(self.edge_embd(edge_input))
        else:
            edge_ebd = self.edge_embd(edge_input)
        # nf x nloc x a_nnei x a_nnei x a_dim [OR] n_angle x a_dim
        angle_ebd = self.angle_embd(angle_input)

        feature_mapping = (
            FeatureMapping.from_mapping(mapping, self.n_dim)
            if not self.use_loc_mapping and mapping is not None
            else None
        )
        for layer in self.layers:
            # node_ebd:     nb x nloc x n_dim
            # node_ebd_ext: nb x nall x n_dim (or nb x nloc x n_dim when
            #               use_loc_mapping=True)
            node_ebd_ext = self._exchange_ghosts(
                node_ebd,
                feature_mapping,
                comm_dict,
                nall,
                nloc,
            )
            # Local mapping already addresses the owner rows. Only a
            # gathered or exchanged tensor needs its owner prefix selected.
            centers = (
                node_ebd
                if self.use_loc_mapping
                else xp_take_first_n(node_ebd_ext, 1, nloc)
            )
            node_ebd, edge_ebd, angle_ebd = layer.call(
                centers,
                node_ebd_ext,
                edge_ebd,
                h2,
                angle_ebd,
                nlist,
                nlist_mask,
                sw,
                a_nlist,
                a_nlist_mask,
                a_sw,
                edge_index=edge_index,
                angle_index=angle_index,
            )

        # nb x nloc x 3 x e_dim
        h2g2 = (
            _cal_hg(edge_ebd, h2, nlist_mask, sw)
            if edge_index is None
            else _cal_hg_dynamic(
                edge_ebd,
                h2,
                sw,
                owner=edge_index[0, :],
                num_owner=nframes * nloc,
                nb=nframes,
                nloc=nloc,
                scale_factor=(self.nnei / self.sel_reduce_factor) ** (-0.5),
            )
        )
        # nb x nloc x e_dim x 3
        rot_mat = xp.matrix_transpose(h2g2)

        return (
            node_ebd,
            edge_ebd,
            h2,
            xp.reshape(rot_mat, (nframes, nloc, self.dim_emb, 3)),
            sw,
        )

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return True

    def has_message_passing_across_ranks(self) -> bool:
        """Returns whether per-layer node embeddings need MPI ghost exchange.

        Repflows passes ``node_ebd`` either in ``[nb, nloc, n_dim]`` layout
        (``use_loc_mapping=True``: messages stay within the rank's local atoms)
        or ``[nb, nall, n_dim]`` layout (``use_loc_mapping=False``: ghost slots
        must be filled by cross-rank exchange before each layer).
        """
        return not self.use_loc_mapping

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return True

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptBlockRepflows":
        """Deserialize the descriptor block."""
        data = data.copy()
        edge_embd = NativeLayer.deserialize(data.pop("edge_embd"))
        angle_embd = NativeLayer.deserialize(data.pop("angle_embd"))
        layers = [RepFlowLayer.deserialize(dd) for dd in data.pop("repflow_layers")]
        env_mat_edge = EnvMat.deserialize(data.pop("env_mat_edge"))
        env_mat_angle = EnvMat.deserialize(data.pop("env_mat_angle"))
        variables = data.pop("@variables")
        davg = variables["davg"]
        dstd = variables["dstd"]
        obj = cls(**data)
        obj.edge_embd = edge_embd
        obj.angle_embd = angle_embd
        obj.layers = layers
        obj.env_mat_edge = env_mat_edge
        obj.env_mat_angle = env_mat_angle
        obj.mean = davg
        obj.stddev = dstd
        return obj

    def serialize(self) -> dict:
        """Serialize the descriptor block."""
        return {
            "e_rcut": self.e_rcut,
            "e_rcut_smth": self.e_rcut_smth,
            "e_sel": self.e_sel,
            "a_rcut": self.a_rcut,
            "a_rcut_smth": self.a_rcut_smth,
            "a_sel": self.a_sel,
            "ntypes": self.ntypes,
            "nlayers": self.nlayers,
            "n_dim": self.n_dim,
            "e_dim": self.e_dim,
            "a_dim": self.a_dim,
            "a_compress_rate": self.a_compress_rate,
            "a_compress_e_rate": self.a_compress_e_rate,
            "a_compress_use_split": self.a_compress_use_split,
            "n_multi_edge_message": self.n_multi_edge_message,
            "axis_neuron": self.axis_neuron,
            "update_angle": self.update_angle,
            "activation_function": self.activation_function,
            "update_style": self.update_style,
            "update_residual": self.update_residual,
            "update_residual_init": self.update_residual_init,
            "set_davg_zero": self.set_davg_zero,
            "exclude_types": self.exclude_types,
            "env_protection": self.env_protection,
            "precision": self.precision,
            "fix_stat_std": self.fix_stat_std,
            "optim_update": self.optim_update,
            "edge_init_use_dist": self.edge_init_use_dist,
            "use_exp_switch": self.use_exp_switch,
            "smooth_edge_update": self.smooth_edge_update,
            "use_dynamic_sel": self.use_dynamic_sel,
            "sel_reduce_factor": self.sel_reduce_factor,
            "sequential_update": self.sequential_update,
            "use_loc_mapping": self.use_loc_mapping,
            # variables
            "edge_embd": self.edge_embd.serialize(),
            "angle_embd": self.angle_embd.serialize(),
            "repflow_layers": [layer.serialize() for layer in self.layers],
            "env_mat_edge": self.env_mat_edge.serialize(),
            "env_mat_angle": self.env_mat_angle.serialize(),
            "@variables": {
                "davg": to_numpy_array(self["davg"]),
                "dstd": to_numpy_array(self["dstd"]),
            },
        }


def _cal_hg_dynamic(
    flat_edge_ebd: Array,
    flat_h2: Array,
    flat_sw: Array,
    owner: Array,
    num_owner: int,
    nb: int,
    nloc: int,
    scale_factor: float,
) -> Array:
    """
    Calculate the transposed rotation matrix.

    Parameters
    ----------
    flat_edge_ebd
        Flatted neighbor-wise/pair-wise invariant rep tensors, with shape n_edge x e_dim.
    flat_h2
        Flatted neighbor-wise/pair-wise equivariant rep tensors, with shape n_edge x 3.
    flat_sw
        Flatted switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
        and remains 0 beyond rcut, with shape n_edge.
    owner
        The owner index of the neighbor to reduce on.
    num_owner : int
        The total number of the owner.
    nb : int
        The number of batches.
    nloc : int
        The number of local atoms.
    scale_factor : float
        The scale factor to apply after reduce.

    Returns
    -------
    hg
        The transposed rotation matrix, with shape nf x nloc x 3 x e_dim.
    """
    xp = array_api_compat.array_namespace(flat_edge_ebd, flat_h2, flat_sw, owner)
    e_dim = flat_edge_ebd.shape[-1]
    flat_edge_ebd = flat_edge_ebd * flat_sw[:, None]
    # n_edge x 3 x e_dim
    flat_h2g2 = xp.reshape(
        (xp.expand_dims(flat_h2, axis=-1) * xp.expand_dims(flat_edge_ebd, axis=1)),
        (-1, 3 * e_dim),
    )

    # nf x nloc x 3 x e_dim
    h2g2 = segment_sum(flat_h2g2, owner, num_owner)
    h2g2 = xp.reshape(h2g2, (nb, nloc, 3, e_dim)) * scale_factor

    return h2g2


def symmetrization_op_dynamic(
    flat_edge_ebd: Array,
    flat_h2: Array,
    flat_sw: Array,
    owner: Array,
    num_owner: int,
    nb: int,
    nloc: int,
    scale_factor: float,
    axis_neuron: int,
) -> Array:
    """
    Symmetrization operator to obtain atomic invariant rep.

    Parameters
    ----------
    flat_edge_ebd
        Flatted neighbor-wise/pair-wise invariant rep tensors, with shape n_edge x e_dim.
    flat_h2
        Flatted neighbor-wise/pair-wise equivariant rep tensors, with shape n_edge x 3.
    flat_sw
        Flatted switch function, which equals 1 within the rcut_smth range, smoothly decays from 1 to 0 between rcut_smth and rcut,
        and remains 0 beyond rcut, with shape n_edge.
    owner
        The owner index of the neighbor to reduce on.
    num_owner : int
        The total number of the owner.
    nb : int
        The number of batches.
    nloc : int
        The number of local atoms.
    scale_factor : float
        The scale factor to apply after reduce.
    axis_neuron
        Size of the submatrix.

    Returns
    -------
    grrg
        Atomic invariant rep, with shape nb x nloc x (axis_neuron x e_dim)
    """
    # nb x nloc x 3 x e_dim
    h2g2 = _cal_hg_dynamic(
        flat_edge_ebd,
        flat_h2,
        flat_sw,
        owner,
        num_owner,
        nb,
        nloc,
        scale_factor,
    )
    # nb x nloc x (axis x e_dim)
    grrg = _cal_grrg(h2g2, axis_neuron)
    return grrg


class RepFlowLayer(NativeOP):
    r"""Residual node/edge/angle update :math:`(n,e,a)^{l+1}=\Phi_l(n,e,a)`."""

    _gather_features = staticmethod(xp_take_rows)

    def __init__(
        self,
        e_rcut: float,
        e_rcut_smth: float,
        e_sel: int | list[int],
        a_rcut: float,
        a_rcut_smth: float,
        a_sel: int,
        ntypes: int,
        n_dim: int = 128,
        e_dim: int = 16,
        a_dim: int = 64,
        a_compress_rate: int = 0,
        a_compress_use_split: bool = False,
        a_compress_e_rate: int = 1,
        n_multi_edge_message: int = 1,
        axis_neuron: int = 4,
        update_angle: bool = True,
        optim_update: bool = True,
        use_dynamic_sel: bool = False,
        sel_reduce_factor: float = 10.0,
        sequential_update: bool = False,
        smooth_edge_update: bool = False,
        activation_function: str = "silu",
        update_style: str = "res_residual",
        update_residual: float = 0.1,
        update_residual_init: str = "const",
        precision: str = "float64",
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        super().__init__()
        self.epsilon = 1e-4  # protection of 1./nnei
        self.e_rcut = float(e_rcut)
        self.e_rcut_smth = float(e_rcut_smth)
        self.ntypes = ntypes
        e_sel = [e_sel] if isinstance(e_sel, int) else e_sel
        self.nnei = sum(e_sel)
        assert len(e_sel) == 1
        self.e_sel = e_sel
        self.sec = self.e_sel
        self.a_rcut = a_rcut
        self.a_rcut_smth = a_rcut_smth
        self.a_sel = a_sel
        self.n_dim = n_dim
        self.e_dim = e_dim
        self.a_dim = a_dim
        self.a_compress_rate = a_compress_rate
        if a_compress_rate != 0:
            assert (a_dim * a_compress_e_rate) % (2 * a_compress_rate) == 0, (
                f"For a_compress_rate of {a_compress_rate}, a_dim*a_compress_e_rate must be divisible by {2 * a_compress_rate}. "
                f"Currently, a_dim={a_dim} and a_compress_e_rate={a_compress_e_rate} is not valid."
            )
        self.n_multi_edge_message = n_multi_edge_message
        assert self.n_multi_edge_message >= 1, "n_multi_edge_message must >= 1!"
        self.axis_neuron = axis_neuron
        self.update_angle = update_angle
        self.activation_function = activation_function
        self.act = get_activation_fn(self.activation_function)
        self.update_style = update_style
        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.a_compress_e_rate = a_compress_e_rate
        self.a_compress_use_split = a_compress_use_split
        self.precision = precision
        self.seed = seed
        self.prec = PRECISION_DICT[precision]
        self.optim_update = optim_update
        self.smooth_edge_update = smooth_edge_update
        self.use_dynamic_sel = use_dynamic_sel
        self.sel_reduce_factor = sel_reduce_factor
        self.sequential_update = sequential_update
        factor = self.sel_reduce_factor if self.use_dynamic_sel else 1.0
        self.edge_norm = self.nnei / factor
        # A zero-width angular prefix contributes a zero sum to the biased
        # edge projection. It has no angular neighbors to normalize over.
        self.angle_norm = (self.a_sel / factor) ** 0.5 if self.a_sel else 1.0
        if self.sequential_update and self.update_style != "res_residual":
            raise NotImplementedError(
                "sequential_update only supports update_style='res_residual'!"
            )
        if self.sequential_update and not self.update_angle:
            raise NotImplementedError("sequential_update requires update_angle=True!")

        assert update_residual_init in [
            "norm",
            "const",
        ], "'update_residual_init' only support 'norm' or 'const'!"

        self.update_residual = update_residual
        self.update_residual_init = update_residual_init
        self.n_residual = []
        self.e_residual = []
        self.a_residual = []
        self.edge_info_dim = self.n_dim * 2 + self.e_dim

        # node self mlp
        self.node_self_mlp = NativeLayer(
            n_dim,
            n_dim,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            self.n_residual.append(
                get_residual(
                    n_dim,
                    self.update_residual,
                    self.update_residual_init,
                    precision=precision,
                    seed=child_seed(seed, 1),
                    trainable=trainable,
                )
            )

        # node sym (grrg + drrd)
        self.n_sym_dim = n_dim * self.axis_neuron + e_dim * self.axis_neuron
        self.node_sym_linear = NativeLayer(
            self.n_sym_dim,
            n_dim,
            precision=precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            self.n_residual.append(
                get_residual(
                    n_dim,
                    self.update_residual,
                    self.update_residual_init,
                    precision=precision,
                    seed=child_seed(seed, 3),
                    trainable=trainable,
                )
            )

        # node edge message
        self.node_edge_linear = NativeLayer(
            self.edge_info_dim,
            self.n_multi_edge_message * n_dim,
            precision=precision,
            seed=child_seed(seed, 4),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            for head_index in range(self.n_multi_edge_message):
                self.n_residual.append(
                    get_residual(
                        n_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(child_seed(seed, 5), head_index),
                        trainable=trainable,
                    )
                )

        # edge self message
        self.edge_self_linear = NativeLayer(
            self.edge_info_dim,
            e_dim,
            precision=precision,
            seed=child_seed(seed, 6),
            trainable=trainable,
        )
        if self.update_style == "res_residual":
            self.e_residual.append(
                get_residual(
                    e_dim,
                    self.update_residual,
                    self.update_residual_init,
                    precision=precision,
                    seed=child_seed(seed, 7),
                    trainable=trainable,
                )
            )

        if self.update_angle:
            self.angle_dim = self.a_dim
            if self.a_compress_rate == 0:
                # angle + node + edge * 2
                self.angle_dim += self.n_dim + 2 * self.e_dim
                self.a_compress_n_linear = None
                self.a_compress_e_linear = None
                self.e_a_compress_dim = e_dim
                self.n_a_compress_dim = n_dim
            else:
                # angle + a_dim/c + a_dim/2c * 2 * e_rate
                self.angle_dim += (1 + self.a_compress_e_rate) * (
                    self.a_dim // self.a_compress_rate
                )
                self.e_a_compress_dim = (
                    self.a_dim // (2 * self.a_compress_rate) * self.a_compress_e_rate
                )
                self.n_a_compress_dim = self.a_dim // self.a_compress_rate
                if not self.a_compress_use_split:
                    self.a_compress_n_linear = NativeLayer(
                        self.n_dim,
                        self.n_a_compress_dim,
                        precision=precision,
                        bias=False,
                        seed=child_seed(seed, 8),
                        trainable=trainable,
                    )
                    self.a_compress_e_linear = NativeLayer(
                        self.e_dim,
                        self.e_a_compress_dim,
                        precision=precision,
                        bias=False,
                        seed=child_seed(seed, 9),
                        trainable=trainable,
                    )
                else:
                    self.a_compress_n_linear = None
                    self.a_compress_e_linear = None

            # edge angle message
            self.edge_angle_linear1 = NativeLayer(
                self.angle_dim,
                self.e_dim,
                precision=precision,
                seed=child_seed(seed, 10),
                trainable=trainable,
            )
            self.edge_angle_linear2 = NativeLayer(
                self.e_dim,
                self.e_dim,
                precision=precision,
                seed=child_seed(seed, 11),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                self.e_residual.append(
                    get_residual(
                        self.e_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 12),
                        trainable=trainable,
                    )
                )

            # angle self message
            self.angle_self_linear = NativeLayer(
                self.angle_dim,
                self.a_dim,
                precision=precision,
                seed=child_seed(seed, 13),
                trainable=trainable,
            )
            if self.update_style == "res_residual":
                self.a_residual.append(
                    get_residual(
                        self.a_dim,
                        self.update_residual,
                        self.update_residual_init,
                        precision=precision,
                        seed=child_seed(seed, 14),
                        trainable=trainable,
                    )
                )
        else:
            self.angle_self_linear = None
            self.edge_angle_linear1 = None
            self.edge_angle_linear2 = None
            self.a_compress_n_linear = None
            self.a_compress_e_linear = None
            self.angle_dim = 0

    def _angle_projections(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        feat: str,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Project channels before expanding the node and edge axes to pairs."""
        xp = array_api_compat.array_namespace(angles, nodes, edges)
        if feat == "edge":
            linear = self.edge_angle_linear1
        elif feat == "angle":
            linear = self.angle_self_linear
        else:
            raise NotImplementedError
        assert linear is not None and linear.b is not None
        # The projection follows the concatenation order (angle, center, ik, ij).
        a = angles.shape[-1]
        n = a + nodes.shape[-1]
        k = n + edges.shape[-1]
        assert k + edges.shape[-1] == linear.w.shape[0]
        angle = xp.matmul(angles, linear.w[:a, :])
        center = xp.matmul(nodes, linear.w[a:n, :])
        ik = xp.matmul(edges, linear.w[n:k, :])
        ij = xp.matmul(edges, linear.w[k:, :])
        return linear.b, angle, center, ik, ij

    def optim_angle_update(
        self,
        angle_ebd: Array,
        node_ebd: Array,
        edge_ebd: Array,
        feat: str = "edge",
    ) -> Array:
        bias, angle, center, ik, ij = self._angle_projections(
            angle_ebd, node_ebd, edge_ebd, feat
        )
        return (
            bias
            + center[:, :, None, None, :]
            + ik[:, :, None, :, :]
            + ij[:, :, :, None, :]
            + angle
        )

    def optim_angle_update_dynamic(
        self,
        flat_angle_ebd: Array,
        node_ebd: Array,
        flat_edge_ebd: Array,
        n2a_index: Array,
        eij2a_index: Array,
        eik2a_index: Array,
        feat: str = "edge",
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, angle, center, ik, ij = self._angle_projections(
            flat_angle_ebd, node_ebd, flat_edge_ebd, feat
        )
        center = self._gather_features(
            xp.reshape(center, (-1, center.shape[-1])), n2a_index
        )
        ik = self._gather_features(ik, eik2a_index)
        ij = self._gather_features(ij, eij2a_index)
        return bias + center + ik + ij + angle

    def _edge_weights(self, feat: str) -> tuple[Array, Array, Array, Array]:
        """Partition the affine map by center, neighbor and edge channel."""
        if feat == "node":
            linear = self.node_edge_linear
        elif feat == "edge":
            linear = self.edge_self_linear
        else:
            raise NotImplementedError
        n = self.n_dim
        assert linear.b is not None and linear.w.shape[0] == self.edge_info_dim
        return linear.b, linear.w[:n, :], linear.w[n : 2 * n, :], linear.w[2 * n :, :]

    def optim_edge_update(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        edge_ebd: Array,
        nlist: Array,
        feat: str = "node",
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, local, extended, edge = self._edge_weights(feat)
        center = xp.matmul(node_ebd, local)
        neighbor = _make_nei_g1(xp.matmul(node_ebd_ext, extended), nlist)
        return bias + center[:, :, None, :] + xp.matmul(edge_ebd, edge) + neighbor

    def optim_edge_update_dynamic(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        flat_edge_ebd: Array,
        n2e_index: Array,
        n_ext2e_index: Array,
        feat: str = "node",
    ) -> Array:
        xp = array_api_compat.array_namespace(node_ebd)
        bias, local, extended, edge = self._edge_weights(feat)
        center = xp.matmul(node_ebd, local)
        center = self._gather_features(
            xp.reshape(center, (-1, center.shape[-1])), n2e_index
        )
        neighbor = xp.matmul(node_ebd_ext, extended)
        neighbor = self._gather_features(
            xp.reshape(neighbor, (-1, neighbor.shape[-1])), n_ext2e_index
        )
        return bias + center + xp.matmul(flat_edge_ebd, edge) + neighbor

    def call(
        self,
        node_ebd: Array,  # nf x nloc x n_dim
        node_ebd_ext: Array,  # nf x nall x n_dim
        edge_ebd: Array,  # nf x nloc x nnei x e_dim
        h2: Array,  # nf x nloc x nnei x 3
        angle_ebd: Array,  # nf x nloc x a_nnei x a_nnei x a_dim
        nlist: Array,  # nf x nloc x nnei
        nlist_mask: Array,  # nf x nloc x nnei
        sw: Array,  # switch func, nf x nloc x nnei
        a_nlist: Array,  # nf x nloc x a_nnei
        a_nlist_mask: Array,  # nf x nloc x a_nnei
        a_sw: Array,  # switch func, nf x nloc x a_nnei
        edge_index: Array | None,  # 2 x n_edge
        angle_index: Array | None,  # 3 x n_angle
    ) -> tuple[Array, Array, Array]:
        """
        Parameters
        ----------
        node_ebd : nf x nloc x n_dim
            Center embeddings in local atom order.
        node_ebd_ext : nf x nall x n_dim
            Embeddings addressed by neighbor indices.
        edge_ebd : nf x nloc x nnei x e_dim
            Edge embedding.
        h2 : nf x nloc x nnei x 3
            Pair-atom channel, equivariant.
        angle_ebd : nf x nloc x a_nnei x a_nnei x a_dim
            Angle embedding.
        nlist : nf x nloc x nnei
            Neighbor list. (padded neis are set to 0)
        nlist_mask : nf x nloc x nnei
            Masks of the neighbor list. real nei 1 otherwise 0
        sw : nf x nloc x nnei
            Switch function.
        a_nlist : nf x nloc x a_nnei
            Neighbor list for angle. (padded neis are set to 0)
        a_nlist_mask : nf x nloc x a_nnei
            Masks of the neighbor list for angle. real nei 1 otherwise 0
        a_sw : nf x nloc x a_nnei
            Switch function for angle.
        edge_index : Optional for dynamic sel, 2 x n_edge
            n2e_index : n_edge
                Broadcast indices from node(i) to edge(ij), or reduction indices from edge(ij) to node(i).
            n_ext2e_index : n_edge
                Broadcast indices from extended node(j) to edge(ij).
        angle_index : Optional for dynamic sel, 3 x n_angle
            n2a_index : n_angle
                Owner index of angle(ijk), also given by the center of edge(ik).
            eij2a_index : n_angle
                Broadcast indices from extended edge(ij) to angle(ijk), or reduction indices from angle(ijk) to edge(ij).
            eik2a_index : n_angle
                Broadcast indices from extended edge(ik) to angle(ijk).

        Returns
        -------
        n_updated:     nf x nloc x n_dim
            Updated node embedding.
        e_updated:     nf x nloc x nnei x e_dim
            Updated edge embedding.
        a_updated : nf x nloc x a_nnei x a_nnei x a_dim
            Updated angle embedding.
        """
        nb, nloc, nnei = nlist.shape
        assert _statically_compatible_shape(node_ebd.shape[:2], (nb, nloc))
        edge_rows = angle_rows = None
        if self.use_dynamic_sel:
            assert edge_index is not None and angle_index is not None
            owner = edge_index[0, :]
            assert _statically_compatible_shape(h2.shape, (owner.shape[0], 3))
            edge_rows = (owner, edge_index[1, :])
            angle_rows = (angle_index[0, :], angle_index[1, :], angle_index[2, :])
        else:
            assert _statically_compatible_shape(h2.shape[:3], (nb, nloc, nnei))

        nodes, edges, angles = self._update(
            node_ebd,
            node_ebd_ext,
            edge_ebd,
            h2,
            angle_ebd,
            sw,
            a_sw,
            a_nlist_mask,
            edge_index=edge_rows,
            angle_index=angle_rows,
            nlist=nlist,
            nlist_mask=nlist_mask,
        )
        assert angles is not None
        return nodes, edges, angles

    def _update(
        self,
        node_ebd: Array,
        node_ebd_ext: Array,
        edge_ebd: Array,
        h2: Array,
        angle_ebd: Array | None,
        sw: Array,
        a_sw: Array | None,
        angular: Array | None,
        *,
        edge_index: tuple[Array, Array] | None,
        angle_index: tuple[Array, Array, Array] | None,
        nlist: Array | None = None,
        nlist_mask: Array | None = None,
    ) -> tuple[Array, Array, Array | None]:
        """Apply one RepFlow layer with either indexed or rectangular messages.

        Indexed edges carry (center, neighbor). The angle tuple holds the
        center index and the two edge IDs (ij, ik) for each angle.
        The storage layout is independent of the selection normalization.
        Sequential updates propagate each residual immediately, while
        parallel updates read the inputs of the layer throughout.
        """
        xp = array_api_compat.array_namespace(node_ebd)
        if edge_index is None:
            assert nlist is not None
            neighbors = _make_nei_g1(node_ebd_ext, nlist)
        else:
            neighbors = self._gather_features(
                xp.reshape(node_ebd_ext, (-1, self.n_dim)), edge_index[1]
            )

        # Parallel layers evaluate node messages on the input edges first.
        # Keeping the gather next to its reductions preserves their ordering
        # in the compiled backward of the force loss.
        node_inputs = (
            node_ebd,
            node_ebd_ext,
            neighbors,
            h2,
            sw,
            edge_index,
            nlist,
            nlist_mask,
        )
        if not self.sequential_update:
            node_updated = self._update_nodes(edge_ebd, *node_inputs)

        edge_self = self._edge_message(
            node_ebd, node_ebd_ext, edge_ebd, neighbors, edge_index, nlist, "edge"
        )
        if self.update_angle:
            assert angle_ebd is not None and a_sw is not None and angular is not None
            edges_for_angle = (
                edge_ebd + self.e_residual[0] * edge_self
                if self.sequential_update
                else edge_ebd
            )
            node_input, edge_input = self._prepare_angle_embeddings(
                node_ebd, edges_for_angle, angular if angle_index is None else None
            )
            if self.sequential_update:
                angle_ebd = self._update_angles(
                    angle_ebd, node_input, edge_input, angle_index
                )
            edge_angle = self._reduce_angles(
                self._angle_message(
                    angle_ebd,
                    node_input,
                    edge_input,
                    angle_index,
                    "edge",
                ),
                edges_for_angle,
                a_sw,
                angular,
                angle_index,
            )
            if self.sequential_update:
                edge_updated = edges_for_angle + self.e_residual[1] * edge_angle
            else:
                edge_updated = self.list_update(
                    [edge_ebd, edge_self, edge_angle], "edge"
                )
                angle_ebd = self._update_angles(
                    angle_ebd, node_input, edge_input, angle_index
                )
        else:
            edge_updated = self.list_update([edge_ebd, edge_self], "edge")

        if self.sequential_update:
            node_updated = self._update_nodes(edge_updated, *node_inputs)
        return node_updated, edge_updated, angle_ebd

    def _update_nodes(
        self,
        edges: Array,
        node_ebd: Array,
        node_ebd_ext: Array,
        neighbors: Array,
        h2: Array,
        sw: Array,
        edge_index: tuple[Array, Array] | None,
        nlist: Array | None,
        nlist_mask: Array | None,
    ) -> Array:
        """Combine node self, symmetrization and per-head edge messages."""
        xp = array_api_compat.array_namespace(node_ebd)
        node_updates = [node_ebd, self.act(self.node_self_mlp(node_ebd))]
        node_updates.append(
            self._node_sym(edges, neighbors, h2, sw, edge_index, nlist_mask, node_ebd)
        )
        message = self._edge_message(
            node_ebd, node_ebd_ext, edges, neighbors, edge_index, nlist, "node"
        )
        message = message * sw[..., None]
        nb, nloc = node_ebd.shape[:2]
        if edge_index is None:
            message = xp.sum(message, axis=-2)
        else:
            message = segment_sum(message, edge_index[0], nb * nloc)
        message = (
            xp.reshape(message, (nb, nloc, self.n_multi_edge_message, self.n_dim))
            / self.edge_norm
        )
        for head in range(self.n_multi_edge_message):
            node_updates.append(message[:, :, head, :])
        return self.list_update(node_updates, "node")

    def _node_sym(
        self,
        edges: Array,
        neighbors: Array,
        h2: Array,
        sw: Array,
        edge_index: tuple[Array, Array] | None,
        nlist_mask: Array | None,
        node_ebd: Array,
    ) -> Array:
        """Contract edge and neighboring node channels with the same vectors."""
        xp = array_api_compat.array_namespace(edges)
        nb, nloc = node_ebd.shape[:2]
        invariants = []
        for features in (edges, neighbors):
            if edge_index is None:
                assert nlist_mask is not None
                sym = symmetrization_op(features, h2, nlist_mask, sw, self.axis_neuron)
            else:
                sym = symmetrization_op_dynamic(
                    features,
                    h2,
                    sw,
                    owner=edge_index[0],
                    num_owner=nb * nloc,
                    nb=nb,
                    nloc=nloc,
                    scale_factor=self.edge_norm ** (-0.5),
                    axis_neuron=self.axis_neuron,
                )
            invariants.append(sym)
        return self.act(self.node_sym_linear(xp.concat(invariants, axis=-1)))

    def _edge_message(
        self,
        nodes: Array,
        extended: Array,
        edges: Array,
        neighbors: Array,
        edge_index: tuple[Array, Array] | None,
        nlist: Array | None,
        feat: str,
    ) -> Array:
        """Project the center, neighbor and edge channels in checkpoint order."""
        if self.optim_update:
            if edge_index is not None:
                return self.act(
                    self.optim_edge_update_dynamic(
                        nodes, extended, edges, *edge_index, feat
                    )
                )
            assert nlist is not None
            return self.act(self.optim_edge_update(nodes, extended, edges, nlist, feat))
        xp = array_api_compat.array_namespace(edges)
        if edge_index is None:
            centers = xp.broadcast_to(nodes[:, :, None, :], neighbors.shape)
        else:
            centers = self._gather_features(
                xp.reshape(nodes, (-1, self.n_dim)), edge_index[0]
            )
        linear = self.node_edge_linear if feat == "node" else self.edge_self_linear
        return self.act(linear(xp.concat([centers, neighbors, edges], axis=-1)))

    def _prepare_angle_embeddings(
        self,
        nodes: Array,
        edges: Array,
        slot_mask: Array | None,
    ) -> tuple[Array, Array]:
        """Compress angle channels and select the prefix for rectangular edges."""
        if self.a_compress_rate != 0:
            if self.a_compress_use_split:
                nodes = nodes[..., : self.n_a_compress_dim]
                edges = edges[..., : self.e_a_compress_dim]
            else:
                assert self.a_compress_n_linear is not None
                assert self.a_compress_e_linear is not None
                nodes = self.a_compress_n_linear(nodes)
                edges = self.a_compress_e_linear(edges)
        if slot_mask is not None:
            xp = array_api_compat.array_namespace(edges)
            edges = edges[..., : self.a_sel, :]
            edges = xp.where(slot_mask[..., None], edges, xp.zeros_like(edges))
        return nodes, edges

    def _update_angles(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        angle_index: tuple[Array, Array, Array] | None,
    ) -> Array:
        message = self._angle_message(angles, nodes, edges, angle_index, "angle")
        return self.list_update([angles, message], "angle")

    def _angle_message(
        self,
        angles: Array,
        nodes: Array,
        edges: Array,
        angle_index: tuple[Array, Array, Array] | None,
        feat: str,
    ) -> Array:
        """Project (angle, center, ik, ij) for the message reduced onto ij."""
        if self.optim_update:
            if angle_index is not None:
                return self.act(
                    self.optim_angle_update_dynamic(
                        angles, nodes, edges, *angle_index, feat
                    )
                )
            return self.act(self.optim_angle_update(angles, nodes, edges, feat))

        xp = array_api_compat.array_namespace(angles)
        if angle_index is None:
            shape = angles.shape[:-1]
            center = xp.broadcast_to(
                nodes[:, :, None, None, :], (*shape, nodes.shape[-1])
            )
            edge_k = xp.broadcast_to(edges[:, :, None, :, :], (*shape, edges.shape[-1]))
            edge_j = xp.broadcast_to(edges[:, :, :, None, :], (*shape, edges.shape[-1]))
        else:
            owner, ij, ik = angle_index
            center = self._gather_features(
                xp.reshape(nodes, (-1, self.n_a_compress_dim)), owner
            )
            edge_k = self._gather_features(edges, ik)
            edge_j = self._gather_features(edges, ij)
        linear = self.edge_angle_linear1 if feat == "edge" else self.angle_self_linear
        assert linear is not None
        return self.act(linear(xp.concat([angles, center, edge_k, edge_j], axis=-1)))

    def _reduce_angles(
        self,
        message: Array,
        edges: Array,
        a_sw: Array,
        angular: Array,
        angle_index: tuple[Array, Array, Array] | None,
    ) -> Array:
        """Sum over k and restore the edge domain before the second projection."""
        xp = array_api_compat.array_namespace(edges)
        assert self.edge_angle_linear2 is not None
        if angle_index is None:
            weight = a_sw[:, :, :, None] * a_sw[:, :, None, :]
            reduced = xp.sum(weight[..., None] * message, axis=-2) / self.angle_norm
            suffix = edges[:, :, self.a_sel :, :]
            reduced = xp.concat([reduced, xp.zeros_like(suffix)], axis=2)
            if not self.smooth_edge_update:
                angular = xp.concat(
                    [angular, xp.zeros_like(suffix[..., 0], dtype=xp.bool)], axis=-1
                )
        else:
            reduced = (
                segment_sum(message * a_sw[:, None], angle_index[1], edges.shape[0])
                / self.angle_norm
            )

        # Edges outside the angular neighborhood receive the projected zero
        # row (including its bias) or the projected edge embedding.
        if not self.smooth_edge_update:
            reduced = xp.where(angular[..., None], reduced, edges)
        return self.act(self.edge_angle_linear2(reduced))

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
        self, update_list: list[Array], update_name: str = "node"
    ) -> Array:
        nitem = len(update_list)
        uu = update_list[0]
        if update_name == "node":
            for ii, vv in enumerate(self.n_residual):
                uu = uu + vv * update_list[ii + 1]
        elif update_name == "edge":
            for ii, vv in enumerate(self.e_residual):
                uu = uu + vv * update_list[ii + 1]
        elif update_name == "angle":
            for ii, vv in enumerate(self.a_residual):
                uu = uu + vv * update_list[ii + 1]
        else:
            raise NotImplementedError
        return uu

    def list_update(self, update_list: list[Array], update_name: str = "node") -> Array:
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
            "@class": "RepFlowLayer",
            "@version": 2,
            "e_rcut": self.e_rcut,
            "e_rcut_smth": self.e_rcut_smth,
            "e_sel": self.e_sel,
            "a_rcut": self.a_rcut,
            "a_rcut_smth": self.a_rcut_smth,
            "a_sel": self.a_sel,
            "ntypes": self.ntypes,
            "n_dim": self.n_dim,
            "e_dim": self.e_dim,
            "a_dim": self.a_dim,
            "a_compress_rate": self.a_compress_rate,
            "a_compress_e_rate": self.a_compress_e_rate,
            "a_compress_use_split": self.a_compress_use_split,
            "n_multi_edge_message": self.n_multi_edge_message,
            "axis_neuron": self.axis_neuron,
            "activation_function": self.activation_function,
            "update_angle": self.update_angle,
            "update_style": self.update_style,
            "update_residual": self.update_residual,
            "update_residual_init": self.update_residual_init,
            "precision": self.precision,
            "optim_update": self.optim_update,
            "smooth_edge_update": self.smooth_edge_update,
            "use_dynamic_sel": self.use_dynamic_sel,
            "sel_reduce_factor": self.sel_reduce_factor,
            "sequential_update": self.sequential_update,
            "node_self_mlp": self.node_self_mlp.serialize(),
            "node_sym_linear": self.node_sym_linear.serialize(),
            "node_edge_linear": self.node_edge_linear.serialize(),
            "edge_self_linear": self.edge_self_linear.serialize(),
        }
        if self.update_angle:
            data.update(
                {
                    "edge_angle_linear1": self.edge_angle_linear1.serialize(),
                    "edge_angle_linear2": self.edge_angle_linear2.serialize(),
                    "angle_self_linear": self.angle_self_linear.serialize(),
                }
            )
            if self.a_compress_rate != 0 and not self.a_compress_use_split:
                data.update(
                    {
                        "a_compress_n_linear": self.a_compress_n_linear.serialize(),
                        "a_compress_e_linear": self.a_compress_e_linear.serialize(),
                    }
                )
        if self.update_style == "res_residual":
            data.update(
                {
                    "@variables": {
                        "n_residual": [to_numpy_array(t) for t in self.n_residual],
                        "e_residual": [to_numpy_array(t) for t in self.e_residual],
                        "a_residual": [to_numpy_array(t) for t in self.a_residual],
                    }
                }
            )
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "RepFlowLayer":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        update_angle = data["update_angle"]
        a_compress_rate = data["a_compress_rate"]
        a_compress_use_split = data["a_compress_use_split"]
        node_self_mlp = data.pop("node_self_mlp")
        node_sym_linear = data.pop("node_sym_linear")
        node_edge_linear = data.pop("node_edge_linear")
        edge_self_linear = data.pop("edge_self_linear")
        edge_angle_linear1 = data.pop("edge_angle_linear1", None)
        edge_angle_linear2 = data.pop("edge_angle_linear2", None)
        angle_self_linear = data.pop("angle_self_linear", None)
        a_compress_n_linear = data.pop("a_compress_n_linear", None)
        a_compress_e_linear = data.pop("a_compress_e_linear", None)
        update_style = data["update_style"]
        variables = data.pop("@variables", {})
        n_residual = variables.get("n_residual", data.pop("n_residual", []))
        e_residual = variables.get("e_residual", data.pop("e_residual", []))
        a_residual = variables.get("a_residual", data.pop("a_residual", []))

        obj = cls(**data)
        obj.node_self_mlp = NativeLayer.deserialize(node_self_mlp)
        obj.node_sym_linear = NativeLayer.deserialize(node_sym_linear)
        obj.node_edge_linear = NativeLayer.deserialize(node_edge_linear)
        obj.edge_self_linear = NativeLayer.deserialize(edge_self_linear)

        if update_angle:
            assert isinstance(edge_angle_linear1, dict)
            assert isinstance(edge_angle_linear2, dict)
            assert isinstance(angle_self_linear, dict)
            obj.edge_angle_linear1 = NativeLayer.deserialize(edge_angle_linear1)
            obj.edge_angle_linear2 = NativeLayer.deserialize(edge_angle_linear2)
            obj.angle_self_linear = NativeLayer.deserialize(angle_self_linear)
            if a_compress_rate != 0 and not a_compress_use_split:
                assert isinstance(a_compress_n_linear, dict)
                assert isinstance(a_compress_e_linear, dict)
                obj.a_compress_n_linear = NativeLayer.deserialize(a_compress_n_linear)
                obj.a_compress_e_linear = NativeLayer.deserialize(a_compress_e_linear)

        if update_style == "res_residual":
            obj.n_residual = n_residual
            obj.e_residual = e_residual
            obj.a_residual = a_residual
        return obj
