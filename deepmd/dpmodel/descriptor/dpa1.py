# SPDX-License-Identifier: LGPL-3.0-or-later
import math
import warnings
from collections.abc import (
    Callable,
)
from functools import (
    partial,
)
from typing import (
    Any,
    NamedTuple,
    NoReturn,
    Optional,
    Union,
)

import array_api_compat
import numpy as np

from deepmd.config.type_map import (
    get_index_between_two_maps,
    map_pair_exclude_types,
)
from deepmd.data.system import (
    DeepmdDataSystem,
)
from deepmd.dpmodel import (
    DEFAULT_PRECISION,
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
    cast_precision,
    get_xp_precision,
    to_numpy_array,
)
from deepmd.dpmodel.compression.tables import (
    DPTabulate,
)
from deepmd.dpmodel.compression.tabulate import (
    tabulate_fusion,
    tabulate_points,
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
    attention_tiles,
)
from deepmd.dpmodel.neighbor.graph.env import (
    slot_env_mat,
)
from deepmd.dpmodel.neighbor.graph.selection import (
    TypeSlots,
    mixed_slots,
    vacant_neighbor_types,
    vacant_rows,
)
from deepmd.dpmodel.neighbor.update_sel import (
    UpdateSel,
)
from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    LayerNorm,
    NativeLayer,
    NetworkCollection,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.type_embed import (
    TypeEmbedNet,
    remap_atype_to_padding,
    remap_type_rows,
    take_type_embedding,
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

from .base_descriptor import (
    BaseDescriptor,
)
from .descriptor import (
    DescriptorBlock,
    extend_descrpt_stat,
    neighbor_capacity,
)
from .make_base_descriptor import (
    GraphFeatures,
)
from .se import (
    project_edges,
)

_ATTENTION_SHIFT = 20.0
_DEGREE_GAIN_INIT_STD = 0.1


class AttentionTables(NamedTuple):
    """Frozen type gates and optional radial lookup for a stripped embedding."""

    type_table: Array
    radial: Callable[[Array], Array] | None


def attention_tables(descriptor: Any) -> AttentionTables | None:
    """Bind the embedding tables shared by DPA1 and the DPA2 RepInit block."""
    if not descriptor.compress:
        return None
    radial = None
    if descriptor.geo_compress:
        radial = partial(
            descriptor._tabulate_points,
            descriptor.compress_data,
            descriptor.compress_info,
        )
    return AttentionTables(descriptor.type_embd_data, radial)


class _AttentionRows(NamedTuple):
    """Moment contributions and the subset that participates in attention."""

    nei_type: Array
    dst: Array
    env: Array
    sw: Array
    basis: Array
    active: Array
    multiplicity: Array | None

    def moments(self, embedding: Array, n_nodes: int, *, bounded: bool) -> Array:
        """Sum the embedding and basis outer products at each center."""
        xp = array_api_compat.array_namespace(embedding)
        dst, basis = self.dst, self.basis
        if self.multiplicity is not None:
            weight = xp.astype(self.multiplicity[:, None], embedding.dtype, copy=False)
            embedding = embedding * weight
        if not bounded:
            outer = embedding[:, :, None] * basis[:, None, :]
            return segment_sum(outer, dst, n_nodes)

        # Merge the vacant and occupied runs in center order. Each local
        # block contracts before the center reduction, avoiding an edge
        # tensor with both the embedding and moment axes.
        if self.multiplicity is not None:
            order = xp.argsort(dst, stable=True)
            dst = xp_take_rows(dst, order)
            basis = xp_take_rows(basis, order)
            embedding = xp_take_rows(embedding, order)
        count = segment_sum(xp.ones_like(dst, dtype=xp.int64), dst, n_nodes)
        return xp.matrix_transpose(project_edges(dst, count, basis, embedding))


class _AttentionPairs(NamedTuple):
    """Scalar pair operations over explicit query and key edge indices."""

    q: Array
    k: Array
    valid: Array
    n_edges: int

    def query(self, values: Array) -> Array:
        return xp_take_rows(values, self.q)

    def key(self, values: Array) -> Array:
        return xp_take_rows(values, self.k)

    def dot(self, query: Array, key: Array) -> Array:
        xp = array_api_compat.array_namespace(query)
        return xp.sum(self.query(query) * self.key(key), axis=-1)

    def softmax(
        self,
        logits: Array,
        *,
        vacant_count: Array | None = None,
        phantom_logit: float | None = None,
    ) -> Array:
        # In a static layout the padding pairs carry the vacant logit
        # explicitly. Smooth attention includes them in the denominator.
        mask = self.valid if phantom_logit is None else None
        return segment_softmax(
            logits,
            self.q,
            self.n_edges,
            mask=mask,
            vacant_count=vacant_count,
            phantom_logit=0.0 if phantom_logit is None else phantom_logit,
        )

    def combine(self, weight: Array, value: Array) -> Array:
        return segment_sum(weight[:, None] * self.key(value), self.q, self.n_edges)


def np_softmax(x: Array, axis: int = -1) -> Array:
    """Normalize attention logits, assigning zero weight to fully masked rows."""
    xp = array_api_compat.array_namespace(x)
    x = xp.where(xp.isnan(x), xp.zeros_like(x), x)
    maximum = xp.max(x, axis=axis, keepdims=True)
    # An isolated center has only -inf keys. A finite shift gives each key
    # zero mass, and a unit denominator keeps the backward pass finite.
    empty = maximum == -xp.inf
    shifted = x - xp.where(empty, xp.zeros_like(maximum), maximum)
    weight = xp.exp(shifted)
    total = xp.sum(weight, axis=axis, keepdims=True)
    return weight / xp.where(empty, xp.ones_like(total), total)


def np_normalize(x: Array, axis: int = -1) -> Array:
    """Normalize nonzero attention projections and preserve zero vectors."""
    xp = array_api_compat.array_namespace(x)
    # Small half-precision components can underflow when squared, even
    # though the vector length itself is representable.
    if x.dtype == getattr(xp, "float16", None):
        values = xp.astype(x, xp.float32)
        norm = safe_for_vector_norm(values, axis=axis, keepdims=True)
        norm = xp.astype(norm, x.dtype)
    else:
        norm = safe_for_vector_norm(x, axis=axis, keepdims=True)
    return x / xp.where(norm == 0, xp.ones_like(norm), norm)


def _attention_direction(env: Array) -> Array:
    """Normalize the three directional channels of each environment row."""
    xp = array_api_compat.array_namespace(env)
    direction = env[..., 1:4]
    # Every nonzero float16 direction is longer than the 1e-12 floor.
    if direction.dtype == getattr(xp, "float16", None):
        return np_normalize(direction)
    norm = safe_for_vector_norm(direction, axis=-1, keepdims=True)
    return direction / xp.maximum(norm, xp.full_like(norm, 1e-12))


def build_dpa1_moment_basis(
    rr: Array,
    diff: Array,
    switch: Array,
    radial_stddev: Array,
    valid_mask: Array,
    lmax: int,
    protection: float,
) -> Array:
    """Build the DPA1 Cartesian moment basis through angular degree ``lmax``.

    Parameters
    ----------
    rr
        Normalized environment matrix with shape ``(..., 4)``.
    diff
        Neighbor displacement vectors with shape ``(..., 3)``.
    switch
        Smooth cutoff values with shape ``(..., 1)``.
    radial_stddev
        Scalar environment standard deviation with shape ``(..., 1)``.
    valid_mask
        Valid non-excluded neighbor mask with shape ``(...)``.
    lmax
        Maximum angular degree. Supported values are 1 through 4.
    protection
        Distance protection added to the radial denominator.

    Returns
    -------
    Array
        Moment basis with shape ``(..., (lmax + 1) ** 2)``.
    """
    if lmax == 1:
        return rr

    xp = array_api_compat.array_namespace(rr, diff, switch, radial_stddev)
    distance_squared = xp.sum(diff * diff, axis=-1, keepdims=True)
    direction_mask = distance_squared > 0.0
    safe_distance = xp.sqrt(
        xp.where(direction_mask, distance_squared, xp.ones_like(distance_squared))
    )
    basis_mask = valid_mask[..., None] & direction_mask
    denominator = xp.where(
        basis_mask,
        safe_distance + protection,
        xp.ones_like(safe_distance),
    )
    direction = diff / denominator * xp.astype(basis_mask, diff.dtype)
    radial = switch / denominator / radial_stddev * xp.astype(basis_mask, switch.dtype)

    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    q = x * x + y * y + z * z
    sqrt_three = math.sqrt(3.0)
    degree_two = xp.stack(
        [
            sqrt_three * x * y,
            sqrt_three * y * z,
            0.5 * (3.0 * z * z - q),
            sqrt_three * x * z,
            0.5 * sqrt_three * (x * x - y * y),
        ],
        axis=-1,
    )
    blocks = [rr, radial * degree_two]
    if lmax >= 3:
        degree_three = xp.stack(
            [
                math.sqrt(5.0 / 8.0) * y * (3.0 * x * x - y * y),
                math.sqrt(15.0) * x * y * z,
                math.sqrt(3.0 / 8.0) * y * (5.0 * z * z - q),
                0.5 * z * (5.0 * z * z - 3.0 * q),
                math.sqrt(3.0 / 8.0) * x * (5.0 * z * z - q),
                0.5 * math.sqrt(15.0) * z * (x * x - y * y),
                math.sqrt(5.0 / 8.0) * x * (x * x - 3.0 * y * y),
            ],
            axis=-1,
        )
        blocks.append(radial * degree_three)
    if lmax >= 4:
        z2 = z * z
        x2_minus_y2 = x * x - y * y
        degree_four = xp.stack(
            [
                0.5 * math.sqrt(35.0) * x * y * x2_minus_y2,
                0.25 * math.sqrt(70.0) * y * z * (3.0 * x * x - y * y),
                0.5 * math.sqrt(5.0) * x * y * (7.0 * z2 - q),
                0.25 * math.sqrt(10.0) * y * z * (7.0 * z2 - 3.0 * q),
                0.125 * (35.0 * z2 * z2 - 30.0 * z2 * q + 3.0 * q * q),
                0.25 * math.sqrt(10.0) * x * z * (7.0 * z2 - 3.0 * q),
                0.25 * math.sqrt(5.0) * x2_minus_y2 * (7.0 * z2 - q),
                0.25 * math.sqrt(70.0) * x * z * (x * x - 3.0 * y * y),
                0.125 * math.sqrt(35.0) * (x**4 - 6.0 * x * x * y * y + y**4),
            ],
            axis=-1,
        )
        blocks.append(radial * degree_four)
    return xp.concat(blocks, axis=-1)


def build_dpa1_degree_weights(
    raw_gain: Array,
    lmax: int,
    reference: Array,
) -> Array:
    """Expand non-negative per-degree Gram weights to packed moment rows."""
    xp = array_api_compat.array_namespace(raw_gain, reference)
    device = array_api_compat.device(reference)
    blocks = [xp.ones((4,), dtype=reference.dtype, device=device)]
    for degree in range(2, lmax + 1):
        weight = raw_gain[degree - 2] * raw_gain[degree - 2]
        blocks.append(xp.broadcast_to(weight, (2 * degree + 1,)))
    return xp.concat(blocks)


@BaseDescriptor.register("se_atten")
@BaseDescriptor.register("dpa1")
class DescrptDPA1(NativeOP, BaseDescriptor):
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

    _update_sel_cls = UpdateSel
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
        # consistent with argcheck, not used though
        seed: int | list[int] | None = None,
        lmax: int = 1,
    ) -> None:
        ## seed, uniform_seed, not included.
        # Ensure compatibility with the deprecated stripped_type_embedding option.
        if stripped_type_embedding is not None:
            # Use the user-set stripped_type_embedding parameter first
            tebd_input_mode = "strip" if stripped_type_embedding else "concat"
        if spin is not None:
            raise NotImplementedError("old implementation of spin is not supported.")
        if attn_mask:
            raise NotImplementedError(
                "old implementation of attn_mask is not supported."
            )
        if ln_eps is None:
            ln_eps = 1e-5

        self.se_atten = DescrptBlockSeAtten(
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
        self.type_embedding = TypeEmbedNet(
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
        # tebd-compression slots: declared here so presence is a class
        # property, not a runtime accident (issue #5897); populated by
        # enable_compression()/deserialize().
        self.type_embd_data = None
        self.tebd_compress = False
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
        """Returns whether per-layer node embeddings need MPI ghost exchange.

        DPA1 (se_atten) is single-layer and does not exchange features
        across ranks; same as the base se_e2_a path.
        """
        return False

    def graph_edge_dtype(self) -> str:
        """float32 edges iff geometric compression runs float32 statistics.

        Compressed DPA1 evaluates both descriptor directions in the
        statistics dtype and accepts float32 geometry directly.
        """
        mean = getattr(self.se_atten, "mean", None)
        if (
            self.geo_compress
            and mean is not None
            and str(mean.dtype).endswith("float32")
        ):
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
        return self.type_embedding.call()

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
        """Use explicit neighbor lists and persist this choice on serialization."""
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
        self.se_atten.mean = mean
        self.se_atten.stddev = stddev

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
    ) -> Array:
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
        type_embedding = self.type_embedding.call()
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
        import dataclasses

        xp = array_api_compat.array_namespace(graph.edge_vec)
        dev = array_api_compat.device(graph.edge_vec)
        # The edge vectors are nested in the graph and bypass @cast_precision.
        # Evaluate them in the descriptor precision and restore the input dtype.
        in_dtype = graph.edge_vec.dtype
        prec = get_xp_precision(xp, self.precision)
        if in_dtype != prec:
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
        grrg, rot_mat = self.se_atten.call_graph(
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
        if in_dtype != prec:
            grrg = xp.astype(grrg, in_dtype)
            rot_mat = xp.astype(rot_mat, in_dtype)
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
        type embedding branch is always precomputed; the radial embedding table
        is enabled only when there is no attention layer.
        """
        if self.compress:
            raise ValueError("Compression is already enabled.")
        if self.se_atten.tebd_input_mode != "strip":
            raise RuntimeError("Type embedding compression only works in strip mode")
        if self.se_atten.resnet_dt:
            raise RuntimeError(
                "Model compression error: descriptor resnet_dt must be false!"
            )
        for tt in self.se_atten.exclude_types:
            if (tt[0] not in range(self.se_atten.ntypes)) or (
                tt[1] not in range(self.se_atten.ntypes)
            ):
                raise RuntimeError(
                    "exclude types"
                    + str(tt)
                    + " must within the number of atomic types "
                    + str(self.se_atten.ntypes)
                    + "!"
                )
        if (
            self.se_atten.ntypes * self.se_atten.ntypes
            - len(self.se_atten.exclude_types)
            == 0
        ):
            raise RuntimeError(
                "Empty embedding-nets are not supported in model compression!"
            )

        if self.compression_needs_min_nbor_dist():
            table = DPTabulate(
                self,
                self.se_atten.neuron,
                self.se_atten.type_one_side,
                self.se_atten.activation_function,
            )
            table_config = [
                table_extrapolate,
                table_stride_1,
                table_stride_2,
                check_frequency,
            ]
            lower, upper = table.build(
                min_nbor_dist, table_extrapolate, table_stride_1, table_stride_2
            )
            self.se_atten.enable_compression(
                table.data,
                table_config,
                lower,
                upper,
            )
            self.compress_data = self.se_atten.compress_data
            self.compress_info = self.se_atten.compress_info
            self.geo_compress = True
        else:
            warnings.warn(
                "Attention layer is not 0, only type embedding is compressed. "
                "Geometric part is not compressed.",
                UserWarning,
                stacklevel=2,
            )

        self.se_atten.type_embedding_compression(self.type_embedding)
        self.type_embd_data = self.se_atten.type_embd_data
        self.tebd_compress = True
        self.compress = True

    def get_geo_compress(self) -> bool:
        """Return whether geometric tabulated compression is active."""
        return self.geo_compress

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        obj = self.se_atten
        data = {
            "@class": "Descriptor",
            "type": "dpa1",
            "@version": 4 if obj.lmax != 1 else (3 if self.compress else 2),
            "rcut": obj.rcut,
            "rcut_smth": obj.rcut_smth,
            "sel": obj.sel,
            "ntypes": obj.ntypes,
            "neuron": obj.neuron,
            "axis_neuron": obj.axis_neuron,
            "tebd_dim": obj.tebd_dim,
            "tebd_input_mode": obj.tebd_input_mode,
            "set_davg_zero": obj.set_davg_zero,
            "attn": obj.attn,
            "attn_layer": obj.attn_layer,
            "attn_dotr": obj.attn_dotr,
            "attn_mask": False,
            "activation_function": obj.activation_function,
            "resnet_dt": obj.resnet_dt,
            "scaling_factor": obj.scaling_factor,
            "normalize": obj.normalize,
            "temperature": obj.temperature,
            "trainable_ln": obj.trainable_ln,
            "ln_eps": obj.ln_eps,
            "smooth_type_embedding": obj.smooth,
            "type_one_side": obj.type_one_side,
            "concat_output_tebd": self.concat_output_tebd,
            "use_econf_tebd": self.use_econf_tebd,
            "use_tebd_bias": self.use_tebd_bias,
            "type_map": self.type_map,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[obj.precision]).name,
            "embeddings": obj.embeddings.serialize(),
            "attention_layers": obj.dpa1_attention.serialize(),
            "env_mat": obj.env_mat.serialize(),
            "type_embedding": self.type_embedding.serialize(),
            "exclude_types": obj.exclude_types,
            "env_protection": obj.env_protection,
            "@variables": {
                "davg": to_numpy_array(obj["davg"]),
                "dstd": to_numpy_array(obj["dstd"]),
            },
            ## to be updated when the options are supported.
            "trainable": self.trainable,
            "spin": None,
        }
        if self._graph_lower_disabled:
            data["@variables"]["graph_lower_disabled"] = True
        if obj.lmax != 1:
            data["lmax"] = obj.lmax
            data["@variables"]["degree_gain_raw"] = to_numpy_array(
                obj.adam_degree_gain_raw
            )
        if obj.tebd_input_mode in ["strip"]:
            data.update({"embeddings_strip": obj.embeddings_strip.serialize()})
        if self.compress:
            type_embd_data = (
                self.type_embd_data
                if self.type_embd_data is not None
                else obj.type_embd_data
            )
            compress_dict: dict = {
                "@variables": {
                    "type_embd_data": to_numpy_array(type_embd_data),
                },
                "geo_compress": self.geo_compress,
            }
            if self.geo_compress:
                compress_data = (
                    self.compress_data
                    if hasattr(self, "compress_data")
                    else obj.compress_data
                )
                compress_info = (
                    self.compress_info
                    if hasattr(self, "compress_info")
                    else obj.compress_info
                )
                compress_dict["@variables"]["compress_data"] = [
                    to_numpy_array(d) for d in compress_data
                ]
                compress_dict["@variables"]["compress_info"] = [
                    to_numpy_array(i) for i in compress_info
                ]
            data["compress"] = compress_dict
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
        obj.se_atten["davg"] = variables["davg"]
        obj.se_atten["dstd"] = variables["dstd"]
        if obj.se_atten.lmax > 1:
            obj.se_atten.adam_degree_gain_raw = np.asarray(
                variables["degree_gain_raw"],
                dtype=PRECISION_DICT[obj.se_atten.precision],
            )
        obj.se_atten.embeddings = NetworkCollection.deserialize(embeddings)
        if obj.se_atten.tebd_input_mode == "strip":
            if embeddings_strip is None:
                raise ValueError("Missing type embedding network for strip mode.")
            obj.se_atten.embeddings_strip = NetworkCollection.deserialize(
                embeddings_strip
            )
        obj.type_embedding = TypeEmbedNet.deserialize(type_embedding)
        obj.se_atten.dpa1_attention = NeighborGatedAttention.deserialize(
            attention_layers
        )
        if compress is not None:
            obj._load_compress_data(compress)
        return obj

    def _load_compress_data(self, compress: dict) -> None:
        """Load compression state from serialized data."""
        variables = compress["@variables"]
        self.type_embd_data = variables["type_embd_data"]
        self.geo_compress = compress.get("geo_compress", False)
        self.tebd_compress = True
        self.se_atten.type_embd_data = self.type_embd_data
        self.se_atten.tebd_compress = True
        self.se_atten.geo_compress = self.geo_compress
        if self.geo_compress:
            self.compress_data = variables["compress_data"]
            self.compress_info = variables["compress_info"]
            self.se_atten.compress_data = self.compress_data
            self.se_atten.compress_info = self.compress_info
        self.compress = True

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[Array, Array]:
        """Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            data used to do neighbor statistics
        type_map : list[str], optional
            The name of each type of atoms
        local_jdata : dict
            The local data refer to the current class

        Returns
        -------
        dict
            The updated local data
        float
            The minimum distance between two atoms
        """
        local_jdata_cpy = local_jdata.copy()
        min_nbor_dist, sel = cls._update_sel_cls().update_one_sel(
            train_data, type_map, local_jdata_cpy["rcut"], local_jdata_cpy["sel"], True
        )
        local_jdata_cpy["sel"] = sel[0]
        return local_jdata_cpy, min_nbor_dist


@DescriptorBlock.register("se_atten")
class DescrptBlockSeAtten(NativeOP, DescriptorBlock):
    r"""The attention-based descriptor block.

    This block computes an embedding matrix using attention mechanism and type embedding.
    The descriptor is computed as:

    .. math::
        \mathcal{D}^i = \frac{1}{N_c^2}(\hat{\mathcal{G}}^i)^T \mathcal{R}^i (\mathcal{R}^i)^T \hat{\mathcal{G}}^i_<,

    where :math:`\hat{\mathcal{G}}^i` is the embedding matrix after self-attention layers,
    :math:`\mathcal{R}^i` is the coordinate matrix, and :math:`\hat{\mathcal{G}}^i_<` denotes
    the first `axis_neuron` columns of :math:`\hat{\mathcal{G}}^i`.

    The embedding matrix :math:`\mathcal{G}^i` is computed by:

    .. math::
        (\mathcal{G}^i)_j = \mathcal{N}(s(r_{ji}), \mathcal{T}_i, \mathcal{T}_j),

    where :math:`\mathcal{N}` is the embedding network, :math:`s(r_{ji})` is the smoothed
    radial distance, and :math:`\mathcal{T}` denotes type embedding.

    Parameters
    ----------
    rcut : float
        The cut-off radius.
    rcut_smth : float
        Where to start smoothing.
    sel : Union[list[int], int]
        Maximally possible number of selected neighbors.
    ntypes : int
        Number of element types.
    neuron : list[int], optional
        Number of neurons in each hidden layer of the embedding net.
    axis_neuron : int, optional
        Size of the submatrix of the embedding matrix.
    tebd_dim : int, optional
        Dimension of the type embedding.
    tebd_input_mode : str, optional
        The input mode of the type embedding. Supported modes are ["concat", "strip"].
    resnet_dt : bool, optional
        Time-step `dt` in the resnet construction.
    type_one_side : bool, optional
        If True, only type embeddings of neighbor atoms are considered.
    attn : int, optional
        Hidden dimension of the attention vectors.
    attn_layer : int, optional
        Number of attention layers.
    attn_dotr : bool, optional
        If True, dot the angular gate to the attention weights.
    attn_mask : bool, optional
        If True, mask the diagonal of attention weights.
    exclude_types : list[tuple[int, int]], optional
        The excluded pairs of types which have no interaction.
    env_protection : float, optional
        Protection parameter to prevent division by zero.
    set_davg_zero : bool, optional
        Set the shift of embedding net input to zero.
    activation_function : str, optional
        The activation function in the embedding net.
    precision : str, optional
        The precision of the embedding net parameters.
    scaling_factor : float, optional
        The scaling factor of normalization in attention weights calculation.
    normalize : bool, optional
        Whether to normalize the hidden vectors in attention weights calculation.
    temperature : float, optional
        If not None, the scaling of attention weights is `temperature` itself.
    trainable_ln : bool, optional
        Whether to use trainable shift and scale weights in layer normalization.
    ln_eps : float, optional
        The epsilon value for layer normalization.
    smooth : bool, optional
        Whether to use smoothness in attention weights calculation.
    seed : int, optional
        Random seed for parameter initialization.
    trainable : bool, optional
        If the parameters are trainable.
    lmax : int, optional
        Maximum angular degree of the Cartesian moment basis. Supported values
        are 1 through 4.
    """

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
        smooth: bool = True,
        seed: int | list[int] | None = None,
        trainable: bool = True,
        lmax: int = 1,
    ) -> None:
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        if isinstance(sel, int):
            sel = [sel]
        self.sel = sel
        self.nnei = neighbor_capacity(sel)
        self.ndescrpt = self.nnei * 4
        self.ntypes = ntypes
        self.neuron = neuron
        self.filter_neuron = self.neuron
        self.axis_neuron = axis_neuron
        if lmax not in (1, 2, 3, 4):
            raise ValueError(f"`lmax` must be between 1 and 4, got {lmax}")
        self.lmax = int(lmax)
        self.tebd_dim = tebd_dim
        self.tebd_input_mode = tebd_input_mode
        self.resnet_dt = resnet_dt
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.type_one_side = type_one_side
        self.attn = attn
        self.attn_layer = attn_layer
        self.attn_dotr = attn_dotr
        self.attn_mask = attn_mask
        self.exclude_types = exclude_types
        self.env_protection = env_protection
        self.set_davg_zero = set_davg_zero
        self.activation_function = activation_function
        self.precision = precision
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.smooth = smooth
        self.trainable = bool(trainable)
        if self.lmax > 1:
            gain_rng = np.random.default_rng(child_seed(seed, 3))
            self.adam_degree_gain_raw = gain_rng.normal(
                loc=0.0,
                scale=_DEGREE_GAIN_INIT_STD,
                size=(self.lmax - 1,),
            ).astype(PRECISION_DICT[self.precision])
        else:
            self.adam_degree_gain_raw = None
        # order matters, placed after the assignment of self.ntypes
        self.reinit_exclude(exclude_types)

        self.tebd_dim_input = self.tebd_dim if self.type_one_side else self.tebd_dim * 2
        if self.tebd_input_mode in ["concat"]:
            self.embd_input_dim = 1 + self.tebd_dim_input
        else:
            self.embd_input_dim = 1
        embeddings = NetworkCollection(
            ndim=0,
            ntypes=self.ntypes,
            network_type="embedding_network",
        )
        embeddings[0] = EmbeddingNet(
            self.embd_input_dim,
            self.neuron,
            self.activation_function,
            self.resnet_dt,
            self.precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.embeddings = embeddings
        if self.tebd_input_mode in ["strip"]:
            embeddings_strip = NetworkCollection(
                ndim=0,
                ntypes=self.ntypes,
                network_type="embedding_network",
            )
            embeddings_strip[0] = EmbeddingNet(
                self.tebd_dim_input,
                self.neuron,
                self.activation_function,
                self.resnet_dt,
                self.precision,
                seed=child_seed(seed, 1),
                trainable=trainable,
            )
            self.embeddings_strip = embeddings_strip
        else:
            self.embeddings_strip = None
        self.dpa1_attention = NeighborGatedAttention(
            self.attn_layer,
            self.nnei,
            self.filter_neuron[-1],
            self.attn,
            dotr=self.attn_dotr,
            scaling_factor=self.scaling_factor,
            normalize=self.normalize,
            temperature=self.temperature,
            trainable_ln=self.trainable_ln,
            ln_eps=self.ln_eps,
            smooth=self.smooth,
            precision=self.precision,
            seed=child_seed(seed, 2),
            trainable=trainable,
        )

        wanted_shape = (self.ntypes, self.nnei, 4)
        self.env_mat = EnvMat(self.rcut, self.rcut_smth, protection=self.env_protection)
        self.mean = np.zeros(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.stddev = np.ones(wanted_shape, dtype=PRECISION_DICT[self.precision])
        self.orig_sel = self.sel
        # tebd-compression slots: declared here so presence is a class
        # property, not a runtime accident (issue #5897); populated by
        # type_embedding_compression()/enable_compression().
        self.tebd_compress = False
        self.geo_compress = False
        self.compress_data = None
        self.compress_info = None
        self.type_embd_data = None

    def get_rcut(self) -> float:
        """Returns the cut-off radius."""
        return self.rcut

    def get_rcut_smth(self) -> float:
        """Returns the radius where the neighbor information starts to smoothly decay to 0."""
        return self.rcut_smth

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
        """Returns the output dimension of embedding."""
        return self.filter_neuron[-1]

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
        return self.filter_neuron[-1] * self.axis_neuron

    @property
    def dim_in(self) -> int:
        """Returns the atomic input dimension of this descriptor."""
        return self.tebd_dim

    @property
    def dim_emb(self) -> int:
        """Returns the output dimension of embedding."""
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
        # Statistics count vacant and excluded slots in each center's neighborhood.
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

    def cal_g(
        self,
        ss: Array,
        embedding_idx: int,
    ) -> Array:
        xp = array_api_compat.array_namespace(ss)
        nfnl, nnei = ss.shape[0:2]
        shape2 = math.prod(ss.shape[2:])
        ss = xp.reshape(ss, (nfnl, nnei, shape2))
        # nfnl x nnei x ng
        gg = self.embeddings[embedding_idx].call(ss)
        return gg

    def cal_g_strip(
        self,
        ss: Array,
        embedding_idx: int,
    ) -> Array:
        assert self.embeddings_strip is not None
        # nfnl x nnei x ng
        gg = self.embeddings_strip[embedding_idx].call(ss)
        return gg

    def enable_compression(
        self,
        table_data: dict[str, Array],
        table_config: list[int | float],
        lower: dict[str, int],
        upper: dict[str, int],
    ) -> None:
        """Store tabulated geometric embedding-net data."""
        net = "filter_net"
        dtype = self.mean.dtype
        self.compress_info = [
            np.asarray(
                [
                    lower[net],
                    upper[net],
                    upper[net] * table_config[0],
                    table_config[1],
                    table_config[2],
                    table_config[3],
                ],
                dtype=dtype,
            )
        ]
        self.compress_data = [np.asarray(table_data[net], dtype=dtype)]
        self.geo_compress = True

    def type_embedding_compression(self, type_embedding_net: TypeEmbedNet) -> None:
        """Precompute stripped type embedding network outputs."""
        if self.tebd_input_mode != "strip":
            raise RuntimeError("Type embedding compression only works in strip mode")
        if self.embeddings_strip is None:
            raise RuntimeError(
                "embeddings_strip must be initialized for type embedding compression"
            )

        self.type_embd_data = self.strip_type_table(type_embedding_net.call())
        self.tebd_compress = True

    def strip_type_table(self, type_embedding: Array) -> Array:
        """Evaluate the type gate with the neighbor type varying fastest."""
        if self.type_one_side:
            return self.cal_g_strip(type_embedding, 0)
        xp = array_api_compat.array_namespace(type_embedding)
        ntypes, dim = type_embedding.shape
        shape = (ntypes, ntypes, dim)
        neighbor = xp.broadcast_to(type_embedding[None, :, :], shape)
        center = xp.broadcast_to(type_embedding[:, None, :], shape)
        pairs = xp.reshape(xp.concat((neighbor, center), axis=-1), (-1, 2 * dim))
        return self.cal_g_strip(pairs, 0)

    def strip_type_index(
        self, center_type: Array, nei_type: Array, ntypes: int
    ) -> Array:
        """Index the padded type table with the neighbor type varying fastest.

        The center type broadcasts over the neighbor axis. The table width
        ``ntypes`` includes the padding row for virtual atoms.
        """
        xp = array_api_compat.array_namespace(nei_type)
        index = remap_atype_to_padding(nei_type, ntypes)
        if not self.type_one_side:
            center_type = remap_atype_to_padding(center_type, ntypes)
            index = center_type * ntypes + index
        return xp.astype(index, xp.int64, copy=False)

    def strip_type_gate(
        self,
        center_type: Array,
        nei_type: Array,
        type_embedding: Array,
        sw: Array,
        table: Array | None = None,
    ) -> Array:
        """Gather type gates on either neighbor slots or a flat edge axis."""
        xp = array_api_compat.array_namespace(nei_type)
        index = self.strip_type_index(center_type, nei_type, type_embedding.shape[0])
        if table is None:
            table = self.strip_type_table(type_embedding)
        gate = xp_take_rows(table, xp.reshape(index, (-1,)))
        gate = xp.reshape(gate, (*nei_type.shape, table.shape[-1]))
        return gate * sw if self.smooth else gate

    def _tabulate_fusion_se_atten(
        self,
        table: Array,
        table_info: Array,
        em_x: Array,
        em: Array,
        two_embed: Array,
        last_layer_size: int,
    ) -> Array:
        """Pure Array API implementation of tabulate_fusion_se_atten forward."""
        xp = array_api_compat.array_namespace(em_x, em, two_embed)
        values = tabulate_fusion(
            table,
            table_info,
            em_x,
            last_layer_size,
            reference=em,
        )
        values = values * two_embed + values
        return xp.sum(em[:, :, :, None] * values[:, :, None, :], axis=1)

    def call(
        self,
        nlist: Array,
        coord_ext: Array,
        atype_ext: Array,
        atype_embd_ext: Array | None = None,
        mapping: Array | None = None,
        type_embedding: Array | None = None,
        *,
        compression: AttentionTables | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        xp = array_api_compat.array_namespace(nlist, coord_ext, atype_ext)
        # nf x nloc x nnei x 4
        dmatrix, diff, sw = self.env_mat.call(
            coord_ext,
            atype_ext,
            nlist,
            self.mean[...],
            self.stddev[...],
        )
        nf, nloc, nnei, _ = dmatrix.shape
        atype = xp_take_first_n(atype_ext, 1, nloc)
        exclude_mask = self.emask.build_type_exclude_mask(nlist, atype_ext)
        # nfnl x nnei
        exclude_mask = xp.reshape(exclude_mask, (nf * nloc, nnei))
        exclude_mask = xp.astype(exclude_mask, xp.bool)
        # nfnl x nnei
        nlist = xp.reshape(nlist, (nf * nloc, nnei))
        nlist = xp.where(exclude_mask, nlist, xp.full_like(nlist, -1))
        # nfnl x nnei x 4
        dmatrix = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        # nfnl x nnei x 1
        sw = xp.reshape(sw, (nf * nloc, nnei, 1))
        # nfnl x nnei
        nlist_mask = nlist != -1
        # nfnl x nnei x 1
        sw = xp.where(nlist_mask[:, :, None], sw, xp.full_like(sw, 0.0))
        nlist_masked = xp.where(nlist_mask, nlist, xp.zeros_like(nlist))
        # Gather neighbor info using xp_take_along_axis along axis=1.
        # This avoids flat (nf*nall,) indexing that creates Ne(nall, nloc)
        # constraints in torch.export, breaking NoPbc (nall == nloc).
        nlist_2d = xp.reshape(nlist_masked, (nf, nloc * nnei))  # (nf, nloc*nnei)

        # nfnl x nnei x 4
        rr = xp.reshape(dmatrix, (nf * nloc, nnei, 4))
        rr = rr * xp.astype(exclude_mask[:, :, None], rr.dtype)
        # nfnl x nnei x 1
        ss = rr[..., 0:1]
        moment_basis = rr
        if self.lmax > 1:
            diff_flat = xp.reshape(diff, (nf * nloc, nnei, 3))
            # Virtual centers have no statistics row. Their empty neighbor
            # lists zero the higher moments independently of the scale.
            center = xp.where(atype >= 0, atype, xp.zeros_like(atype))
            radial_stddev = xp_take_rows(
                self.stddev[..., :1], xp.reshape(center, (-1,))
            )
            moment_basis = build_dpa1_moment_basis(
                rr,
                diff_flat,
                sw,
                radial_stddev,
                nlist_mask,
                self.lmax,
                self.env_protection,
            )
        geo_gr = None
        if self.tebd_input_mode == "concat":
            # Gather the neighbor features before flattening the frame axis.
            index = xp.broadcast_to(
                nlist_2d[:, :, None], (nf, nloc * nnei, self.tebd_dim)
            )
            neighbor = xp_take_along_axis(atype_embd_ext, index, axis=1)
            shape = (nf * nloc, nnei, self.tebd_dim)
            features = [ss, xp.reshape(neighbor, shape)]
            if not self.type_one_side:
                local = xp_take_first_n(atype_embd_ext, 1, nloc)
                center = xp.reshape(local, (nf * nloc, 1, self.tebd_dim))
                features.append(xp.broadcast_to(center, shape))
            gg = self.cal_g(xp.concat(features, axis=-1), 0)
        elif self.tebd_input_mode == "strip":
            assert type_embedding is not None
            nei_type = xp_take_along_axis(atype_ext, nlist_2d, axis=1)
            table = (
                self.type_embd_data if compression is None else compression.type_table
            )
            gate = self.strip_type_gate(
                xp.reshape(atype, (nf * nloc, 1)),
                xp.reshape(nei_type, (nf * nloc, nnei)),
                type_embedding,
                sw,
                table,
            )
            if self.geo_compress:
                geo_gr = self._tabulate_fusion_se_atten(
                    self.compress_data[0],
                    self.compress_info[0],
                    ss,
                    moment_basis,
                    gate,
                    self.filter_neuron[-1],
                )
            else:
                radial = self._radial_embedding(ss, compression)
                gg = radial * gate + radial
        else:
            raise NotImplementedError

        if geo_gr is None:
            gg = self.dpa1_attention(
                gg, nlist_mask, input_r=_attention_direction(rr), sw=sw
            )
            # nfnl x ng x moment_dim
            gr = xp.sum(gg[:, :, :, None] * moment_basis[:, :, None, :], axis=1)
            g2 = xp.reshape(gg, (nf, nloc, self.nnei, self.filter_neuron[-1]))
        else:
            gr = xp.permute_dims(geo_gr, (0, 2, 1))
            g2 = None
        invariant, rotation = self._contract_moments(gr, coord_ext.dtype)
        return (
            xp.reshape(invariant, (nf, nloc, invariant.shape[-1])),
            g2,
            xp.reshape(dmatrix, (nf, nloc, self.nnei, 4))[..., 1:],
            xp.reshape(rotation, (nf, nloc, self.filter_neuron[-1], 3)),
            xp.reshape(sw, (nf, nloc, nnei, 1)),
        )

    def _radial_embedding(
        self, ss: Array, compression: AttentionTables | None
    ) -> Array:
        """Evaluate the radial network on edges or explicit neighbor slots."""
        if compression is None or compression.radial is None:
            return self.embeddings[0].call(ss)
        xp = array_api_compat.array_namespace(ss)
        values = compression.radial(xp.reshape(ss, (-1, 1)))
        return xp.reshape(values, (*ss.shape[:-1], self.filter_neuron[-1]))

    def _contract_moments(self, moments: Array, dtype: Any) -> tuple[Array, Array]:
        """Normalize and contract the moments, retaining the degree-one rotation."""
        xp = array_api_compat.array_namespace(moments)
        gr = moments / self.nnei
        gr1 = gr[:, : self.axis_neuron, :]
        if self.lmax > 1:
            degree_weights = build_dpa1_degree_weights(
                self.adam_degree_gain_raw,
                self.lmax,
                gr,
            )
            gr1 = gr1 * degree_weights[None, None, :]
        invariant = xp.sum(gr[:, :, None, :] * gr1[:, None, :, :], axis=3)
        shape = (gr.shape[0], self.neuron[-1] * self.axis_neuron)
        return xp.astype(xp.reshape(invariant, shape), dtype), gr[:, :, 1:4]

    def _full_rows(
        self, graph: NeighborGraph, atype: Array, safe_atype: Array
    ) -> _AttentionRows:
        """Normalize full neighborhoods with the center's first statistics row."""
        graph = apply_pair_exclusion(graph, safe_atype, self.emask)
        nei_type = xp_take_rows(atype, graph.edge_index[0, :])
        dst = graph.edge_index[1, :]
        center = xp_take_rows(safe_atype, dst)
        env, sw = edge_env_mat(
            graph.edge_vec,
            center,
            self.mean[:, 0, :],
            self.stddev[:, 0, :],
            self.rcut,
            self.rcut_smth,
            protection=self.env_protection,
            edge_mask=graph.edge_mask,
            return_sw=True,
        )
        basis = env
        if self.lmax > 1:
            basis = build_dpa1_moment_basis(
                env,
                graph.edge_vec,
                sw,
                xp_take_rows(self.stddev[:, 0, 0:1], center),
                graph.edge_mask,
                self.lmax,
                self.env_protection,
            )
        return _AttentionRows(
            nei_type, dst, env, sw, basis, graph.edge_mask, graph.edge_mask
        )

    def _selected_rows(
        self,
        graph: NeighborGraph,
        atype: Array,
        safe_atype: Array,
        slots: TypeSlots,
    ) -> _AttentionRows:
        """Gather occupied rows and group equal vacancies within each center.

        Missing neighbors have zero geometry before normalization. A descriptor
        exclusion instead erases the normalized row, so its slot stays occupied
        when finding vacancies but contributes neither a key nor a moment.
        """
        xp = array_api_compat.array_namespace(atype)
        edges, slot, count = slots
        if self.exclude_types:
            keep = self.emask.build_edge_exclude_mask(graph.edge_index, safe_atype)
            (retained,) = xp.nonzero(xp_take_rows(keep, edges))
            edges = xp_take_rows(edges, retained)
            slot = xp_take_rows(slot, retained)
        geometry = slot_env_mat(
            graph,
            safe_atype,
            edges,
            slot,
            self.mean,
            self.stddev,
            self.rcut,
            self.rcut_smth,
            self.env_protection,
            precision=self.precision,
        )
        src = xp_take_rows(graph.edge_index[0, :], edges)
        nei_type = xp_take_rows(atype, src)
        dst, env, sw = geometry.dst, geometry.env, geometry.sw
        active = xp.ones_like(dst, dtype=xp.bool)
        basis = env
        if self.lmax > 1:
            index = xp_take_rows(safe_atype, dst) * self.nnei + slot
            radial_std = xp_take_rows(xp.reshape(self.stddev, (-1, 4)), index)[:, :1]
            basis = build_dpa1_moment_basis(
                env,
                geometry.vec,
                sw,
                radial_std,
                active,
                self.lmax,
                self.env_protection,
            )

        extra = vacant_rows(
            count,
            slots.slot,
            safe_atype,
            geometry.vacant(),
        )
        if extra is None:
            return _AttentionRows(nei_type, dst, env, sw, basis, active, None)

        # Vacant slots have zero switch and higher moments, but their four
        # normalized channels can contribute through the type embedding.
        owner, empty, multiplicity, _ = extra
        nei_type = xp.concat((vacant_neighbor_types(graph, atype, owner), nei_type))
        weight = xp.concat((multiplicity, xp.ones_like(dst)))
        dst = xp.concat((owner, dst))
        env = xp.concat((empty, env), axis=0)
        sw = xp.concat((xp.zeros_like(empty[:, :1]), sw), axis=0)
        active = xp.concat((xp.zeros_like(owner, dtype=xp.bool), active))
        if self.lmax > 1:
            higher = xp.zeros(
                (owner.shape[0], basis.shape[1] - 4),
                dtype=basis.dtype,
                device=array_api_compat.device(basis),
            )
            basis = xp.concat((xp.concat((empty, higher), axis=1), basis), axis=0)
        else:
            basis = env
        return _AttentionRows(nei_type, dst, env, sw, basis, active, weight)

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        static_nnei: int | None = None,
        *,
        slots: TypeSlots | None = None,
        compression: AttentionTables | None = None,
    ) -> tuple[Array, Array]:
        """Evaluate the neighbor attention block on a flat node axis.

        Parameters
        ----------
        graph
            Edge geometry with shape (E, 3) and local neighbor and center IDs.
        atype
            Node types with shape (N,).
        type_embedding
            Type table including the padding row.
        static_nnei
            Width of an explicitly padded, center-major graph when present.
        slots
            Ranked neighbors before descriptor exclusions, required for a
            selected graph. RepInit supplies its own cutoff and prefix selection.
        compression
            Precomputed type table and optional radial point evaluator.

        Returns
        -------
        grrg : Array
            Invariants with shape (N, ng * axis_neuron).
        rot_mat : Array
            Equivariant moments with shape (N, ng, 3).
        """
        if self.tebd_input_mode not in ("concat", "strip"):
            raise NotImplementedError(
                f"graph path does not support tebd_input_mode={self.tebd_input_mode!r}"
            )
        if type_embedding is None:
            raise ValueError("type_embedding is required for the graph path")
        xp = array_api_compat.array_namespace(graph.edge_vec)
        n_total = atype.shape[0]
        atype = xp.asarray(atype, device=array_api_compat.device(graph.edge_vec))
        # Statistics and exclusions only contain real types. The embedding
        # table reserves a distinct final row for virtual atoms.
        safe_atype = xp.where(atype >= 0, atype, xp.zeros_like(atype))
        if graph.selection is None:
            rows = self._full_rows(graph, atype, safe_atype)
        else:
            assert slots is not None
            rows = self._selected_rows(graph, atype, safe_atype, slots)

        center_type = xp_take_rows(atype, rows.dst)
        nei_type = rows.nei_type
        ss = rows.env[:, :1]
        if self.tebd_input_mode == "concat":
            # A periodic image and its local owner have the same embedding.
            features = [ss, take_type_embedding(type_embedding, nei_type)]
            if not self.type_one_side:
                features.append(take_type_embedding(type_embedding, center_type))
            gg = self.embeddings[0].call(xp.concat(features, axis=-1))
        else:
            table = compression.type_table if compression is not None else None
            gate = self.strip_type_gate(
                center_type, nei_type, type_embedding, rows.sw, table
            )
            radial = self._radial_embedding(ss, compression)
            gg = radial * gate + radial
        if self.attn_layer > 0:
            gg = self._graph_attention(
                gg,
                rows,
                n_total,
                static_nnei,
                bounded=graph.selection is not None,
            )
        moments = rows.moments(gg, n_total, bounded=graph.selection is not None)
        return self._contract_moments(moments, graph.edge_vec.dtype)

    def _graph_attention(
        self,
        gg: Array,
        rows: _AttentionRows,
        n_total: int,
        static_nnei: int | None,
        *,
        bounded: bool,
    ) -> Array:
        """Apply all layers to a shared set of ordered query-key pairs.

        A masked query has no pairs, hence zero input to the output projection.
        Its bias, residual and layer normalization still act on the row.
        """
        xp = array_api_compat.array_namespace(gg)
        if bounded:
            pairs = attention_tiles(rows.dst, rows.active, n_total, presorted=True)
        else:
            query, key, valid = center_edge_pairs(
                rows.dst,
                rows.active,
                n_total,
                include_self=True,
                ordered=True,
                static_nnei=static_nnei,
            )
            pairs = _AttentionPairs(query, key, valid, gg.shape[0])

        # Angular factors and switches are shared across attention layers.
        layers = self.dpa1_attention.attention_layers
        angular = None
        if any(layer.attention_layer.dotr for layer in layers):
            direction = _attention_direction(rows.env)
            angular = pairs.dot(direction, direction)

        vacant_count = None
        if any(layer.attention_layer.smooth for layer in layers):
            sw_q = pairs.query(rows.sw[:, 0])
            sw_k = pairs.key(rows.sw[:, 0])
            if bounded:
                vacant_count = self.nnei - xp_take_rows(pairs.degree, rows.dst)

        for layer in layers:
            attention = layer.attention_layer
            if attention.num_heads != 1:
                raise NotImplementedError("DPA1 graph attention requires a single head")
            q, k, v = attention._split_qkv(attention.in_proj.call(gg))
            logits = pairs.dot(q, k)
            if attention.smooth:
                logits = (logits + _ATTENTION_SHIFT) * sw_q * sw_k - _ATTENTION_SHIFT
                weights = pairs.softmax(
                    logits, vacant_count=vacant_count, phantom_logit=-_ATTENTION_SHIFT
                )
                weights = weights * sw_q * sw_k
            else:
                weights = pairs.softmax(logits)
            if attention.dotr:
                weights = weights * angular
            output = attention.out_proj.call(pairs.combine(weights, v))
            gg = layer.attn_layer_norm.call(gg + output)
        return gg

    def has_message_passing(self) -> bool:
        """Returns whether the descriptor block has message passing."""
        return False

    def need_sorted_nlist_for_lower(self) -> bool:
        """Whether the block requires neighbors sorted by distance."""
        return False

    def serialize(self) -> dict:
        """Serialize the descriptor to dict."""
        obj = self
        data = {
            "@class": "DescriptorBlock",
            "type": "dpa1",
            "@version": 2 if obj.lmax != 1 else 1,
            "rcut": obj.rcut,
            "rcut_smth": obj.rcut_smth,
            "sel": obj.sel,
            "ntypes": obj.ntypes,
            "neuron": obj.neuron,
            "axis_neuron": obj.axis_neuron,
            "tebd_dim": obj.tebd_dim,
            "tebd_input_mode": obj.tebd_input_mode,
            "set_davg_zero": obj.set_davg_zero,
            "attn": obj.attn,
            "attn_layer": obj.attn_layer,
            "attn_dotr": obj.attn_dotr,
            "attn_mask": obj.attn_mask,
            "activation_function": obj.activation_function,
            "resnet_dt": obj.resnet_dt,
            "scaling_factor": obj.scaling_factor,
            "normalize": obj.normalize,
            "temperature": obj.temperature,
            "trainable_ln": obj.trainable_ln,
            "ln_eps": obj.ln_eps,
            "smooth": obj.smooth,
            "trainable": obj.trainable,
            "type_one_side": obj.type_one_side,
            # make deterministic
            "precision": np.dtype(PRECISION_DICT[obj.precision]).name,
            "embeddings": obj.embeddings.serialize(),
            "attention_layers": obj.dpa1_attention.serialize(),
            "env_mat": obj.env_mat.serialize(),
            "exclude_types": obj.exclude_types,
            "env_protection": obj.env_protection,
            "@variables": {
                "davg": to_numpy_array(obj["davg"]),
                "dstd": to_numpy_array(obj["dstd"]),
            },
        }
        if obj.lmax != 1:
            data["lmax"] = obj.lmax
            data["@variables"]["degree_gain_raw"] = to_numpy_array(
                obj.adam_degree_gain_raw
            )
        if obj.tebd_input_mode in ["strip"]:
            data.update({"embeddings_strip": obj.embeddings_strip.serialize()})
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "DescrptDPA1":
        """Deserialize from dict."""
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 2, 1)
        data.pop("@class")
        data.pop("type")
        variables = data.pop("@variables")
        embeddings = data.pop("embeddings")
        attention_layers = data.pop("attention_layers")
        env_mat = data.pop("env_mat")
        tebd_input_mode = data["tebd_input_mode"]
        if tebd_input_mode in ["strip"]:
            embeddings_strip = data.pop("embeddings_strip")
        else:
            embeddings_strip = None
        data.setdefault("lmax", 1)
        obj = cls(**data)

        obj["davg"] = variables["davg"]
        obj["dstd"] = variables["dstd"]
        if obj.lmax > 1:
            obj.adam_degree_gain_raw = np.asarray(
                variables["degree_gain_raw"],
                dtype=PRECISION_DICT[obj.precision],
            )
        obj.embeddings = NetworkCollection.deserialize(embeddings)
        if tebd_input_mode in ["strip"]:
            obj.embeddings_strip = NetworkCollection.deserialize(embeddings_strip)
        obj.dpa1_attention = NeighborGatedAttention.deserialize(attention_layers)
        return obj


class NeighborGatedAttention(NativeOP):
    r"""Gated neighbor aggregation :math:`h_i'=h_i+\sum_j a_{ij}v_{ij}`."""

    def __init__(
        self,
        layer_num: int,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float = 1e-5,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a neighbor-wise attention net."""
        super().__init__()
        self.layer_num = layer_num
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dotr = dotr
        self.do_mask = do_mask
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.smooth = smooth
        self.precision = precision
        self.network_type = NeighborGatedAttentionLayer

        self.attention_layers = [
            NeighborGatedAttentionLayer(
                nnei,
                embed_dim,
                hidden_dim,
                dotr=dotr,
                do_mask=do_mask,
                scaling_factor=scaling_factor,
                normalize=normalize,
                temperature=temperature,
                trainable_ln=trainable_ln,
                ln_eps=ln_eps,
                smooth=smooth,
                precision=precision,
                seed=child_seed(seed, ii),
                trainable=trainable,
            )
            for ii in range(layer_num)
        ]

    def call(
        self,
        input_G: Array,
        nei_mask: Array,
        input_r: Array | None = None,
        sw: Array | None = None,
    ) -> Array:
        out = input_G
        for layer in self.attention_layers:
            out = layer(out, nei_mask, input_r=input_r, sw=sw)
        return out

    def __getitem__(self, key: int) -> "NeighborGatedAttentionLayer":
        if isinstance(key, int):
            return self.attention_layers[key]
        else:
            raise TypeError(key)

    def __setitem__(
        self, key: int, value: Union["NeighborGatedAttentionLayer", dict]
    ) -> None:
        if not isinstance(key, int):
            raise TypeError(key)
        if isinstance(value, self.network_type):
            pass
        elif isinstance(value, dict):
            value = self.network_type.deserialize(value)
        else:
            raise TypeError(value)
        self.attention_layers[key] = value

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "@class": "NeighborGatedAttention",
            "@version": 1,
            "layer_num": self.layer_num,
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "precision": self.precision,
            "attention_layers": [layer.serialize() for layer in self.attention_layers],
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttention":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 1, 1)
        data.pop("@class")
        attention_layers = data.pop("attention_layers")
        obj = cls(**data)
        obj.attention_layers = [
            NeighborGatedAttentionLayer.deserialize(layer) for layer in attention_layers
        ]
        return obj


class NeighborGatedAttentionLayer(NativeOP):
    r"""Single gated neighbor-attention residual layer.

    For neighbor features :math:`\mathbf X`, the layer applies gated attention,
    adds a residual connection, and normalizes the result:

    .. math::
        \mathbf X' = \operatorname{LayerNorm}\!\left(
        \mathbf X + \operatorname{GatedAttention}
        (\mathbf X, \mathbf M, \mathbf R, \mathbf S)\right),

    where :math:`\mathbf M` is the neighbor mask and the optional
    :math:`\mathbf R` and :math:`\mathbf S` supply directional and switching
    information.
    """

    def __init__(
        self,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        trainable_ln: bool = True,
        ln_eps: float = 1e-5,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a neighbor-wise attention layer."""
        super().__init__()
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.dotr = dotr
        self.do_mask = do_mask
        self.scaling_factor = scaling_factor
        self.normalize = normalize
        self.temperature = temperature
        self.trainable_ln = trainable_ln
        self.ln_eps = ln_eps
        self.precision = precision
        self.attention_layer = GatedAttentionLayer(
            nnei,
            embed_dim,
            hidden_dim,
            dotr=dotr,
            do_mask=do_mask,
            scaling_factor=scaling_factor,
            normalize=normalize,
            temperature=temperature,
            smooth=smooth,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.attn_layer_norm = LayerNorm(
            self.embed_dim,
            eps=ln_eps,
            trainable=self.trainable_ln,
            precision=precision,
            seed=child_seed(seed, 1),
        )

    def call(
        self,
        x: Array,
        nei_mask: Array,
        input_r: Array | None = None,
        sw: Array | None = None,
    ) -> Array:
        r"""Apply attention, its residual connection, and layer normalization.

        .. math::
            H_{\mathrm{out}}=\operatorname{LayerNorm}
            \left(H+\operatorname{GatedAttention}(H,M,R,S)\right).
        """
        residual = x
        x, _ = self.attention_layer(x, nei_mask, input_r=input_r, sw=sw)
        x = residual + x
        x = self.attn_layer_norm(x)
        return x

    def serialize(self) -> dict:
        """Serialize the networks to a dict.

        Returns
        -------
        dict
            The serialized networks.
        """
        return {
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "trainable_ln": self.trainable_ln,
            "ln_eps": self.ln_eps,
            "precision": self.precision,
            "attention_layer": self.attention_layer.serialize(),
            "attn_layer_norm": self.attn_layer_norm.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "NeighborGatedAttentionLayer":
        """Deserialize the networks from a dict.

        Parameters
        ----------
        data : dict
            The dict to deserialize from.
        """
        data = data.copy()
        attention_layer = data.pop("attention_layer")
        attn_layer_norm = data.pop("attn_layer_norm")
        obj = cls(**data)
        obj.attention_layer = GatedAttentionLayer.deserialize(attention_layer)
        obj.attn_layer_norm = LayerNorm.deserialize(attn_layer_norm)
        return obj


class GatedAttentionLayer(NativeOP):
    r"""Projected gated self-attention output.

    With projected queries, keys, and values, the layer returns only the
    attention output (the residual connection is applied by
    :class:`NeighborGatedAttentionLayer`):

    .. math::
        Q,K,V=\operatorname{split}(H W_{\mathrm{in}}),\qquad
        L=\alpha\,\widetilde Q\widetilde K^T,\qquad
        S_{ij}=s_i s_j,

    .. math::

        \overline L_{ij}=(L_{ij}+c)S_{ij}-c,\qquad
        \overline A_{ij}=\operatorname{softmax}_{j}(\overline L_{ij}),
        \qquad A_{ij}=S_{ij}\overline A_{ij},

        O=\operatorname{reshape}((A\odot R)V)W_{\mathrm{out}}.

    Here the tildes denote optional per-vector normalization of :math:`Q`,
    :math:`K`, and :math:`V`.  The implementation uses
    :math:`\alpha=(d\,s)^{-1/2}` for ``scaling_factor`` :math:`s`, or the
    configured ``temperature`` value when it is provided.  Neighbor masks and
    cutoff smoothing modifies both the logits before softmax and, through
    :math:`S`, the attention amplitude afterward.  Without smoothing, invalid
    keys are masked before softmax and invalid query rows are zeroed.  The
    optional angular matrix :math:`R` is applied after these operations.
    """

    def __init__(
        self,
        nnei: int,
        embed_dim: int,
        hidden_dim: int,
        num_heads: int = 1,
        dotr: bool = False,
        do_mask: bool = False,
        scaling_factor: float = 1.0,
        normalize: bool = True,
        temperature: float | None = None,
        bias: bool = True,
        smooth: bool = True,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        """Construct a multi-head neighbor-wise attention net."""
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.nnei = nnei
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.dotr = dotr
        self.do_mask = do_mask
        self.bias = bias
        self.smooth = smooth
        self.scaling_factor = scaling_factor
        self.temperature = temperature
        self.precision = precision
        self.scaling = (
            (self.head_dim * scaling_factor) ** -0.5
            if temperature is None
            else temperature
        )
        self.normalize = normalize
        self.in_proj = NativeLayer(
            embed_dim,
            hidden_dim * 3,
            bias=bias,
            use_timestep=False,
            precision=precision,
            seed=child_seed(seed, 0),
            trainable=trainable,
        )
        self.out_proj = NativeLayer(
            hidden_dim,
            embed_dim,
            bias=bias,
            use_timestep=False,
            precision=precision,
            seed=child_seed(seed, 1),
            trainable=trainable,
        )

    def _split_qkv(self, projected: Array) -> tuple[Array, Array, Array]:
        """Split, normalize and scale the projected attention vectors."""
        width = self.head_dim
        q = projected[..., :width]
        k = projected[..., width : 2 * width]
        v = projected[..., 2 * width : 3 * width]
        if self.normalize:
            q = np_normalize(q)
            k = np_normalize(k)
            v = np_normalize(v)
        return q * self.scaling, k, v

    def call(
        self,
        query: Array,
        nei_mask: Array,
        input_r: Array | None = None,
        sw: Array | None = None,
        attnw_shift: float = _ATTENTION_SHIFT,
    ) -> tuple[Array, Array]:
        xp = array_api_compat.array_namespace(query, nei_mask)
        q, k, v = self._split_qkv(self.in_proj(query))
        # (nf * nloc, num_heads, nnei, head_dim)
        shape = (-1, self.nnei, self.num_heads, self.head_dim)
        q = xp.permute_dims(xp.reshape(q, shape), (0, 2, 1, 3))
        k = xp.permute_dims(xp.reshape(k, shape), (0, 2, 1, 3))
        v = xp.permute_dims(xp.reshape(v, shape), (0, 2, 1, 3))
        # Attention weights
        # (nf x nloc) x num_heads x nnei x nnei
        attn_weights = q @ xp.permute_dims(k, (0, 1, 3, 2))
        nei_mask = xp.reshape(nei_mask, (-1, self.nnei))
        if self.smooth:
            sw = xp.reshape(sw, (-1, 1, self.nnei))
            attn_weights = (attn_weights + attnw_shift) * sw[:, :, :, None] * sw[
                :, :, None, :
            ] - attnw_shift
        else:
            attn_weights = xp.where(
                nei_mask[:, None, None, :],
                attn_weights,
                xp.full_like(attn_weights, -xp.inf),
            )
        attn_weights = np_softmax(attn_weights, axis=-1)
        attn_weights = xp.where(
            nei_mask[:, None, :, None], attn_weights, xp.zeros_like(attn_weights)
        )
        if self.smooth:
            attn_weights = attn_weights * sw[:, :, :, None] * sw[:, :, None, :]
        if self.dotr:
            angular_weight = xp.reshape(
                input_r @ xp.permute_dims(input_r, (0, 2, 1)),
                (-1, 1, self.nnei, self.nnei),
            )
            attn_weights = attn_weights * angular_weight
        # Output projection
        # (nf x nloc) x num_heads x nnei x head_dim
        o = attn_weights @ v
        # (nf x nloc) x nnei x (num_heads x head_dim)
        o = xp.reshape(
            xp.permute_dims(o, (0, 2, 1, 3)), (-1, self.nnei, self.hidden_dim)
        )
        output = self.out_proj(o)
        return output, attn_weights

    def serialize(self) -> dict:
        return {
            "nnei": self.nnei,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "dotr": self.dotr,
            "do_mask": self.do_mask,
            "scaling_factor": self.scaling_factor,
            "normalize": self.normalize,
            "temperature": self.temperature,
            "bias": self.bias,
            "smooth": self.smooth,
            "precision": self.precision,
            "in_proj": self.in_proj.serialize(),
            "out_proj": self.out_proj.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "GatedAttentionLayer":
        data = data.copy()
        in_proj = data.pop("in_proj")
        out_proj = data.pop("out_proj")
        obj = cls(**data)
        obj.in_proj = NativeLayer.deserialize(in_proj)
        obj.out_proj = NativeLayer.deserialize(out_proj)
        return obj
