# SPDX-License-Identifier: LGPL-3.0-or-later
"""Geometric, environmental, frame and spin embeddings for DPA4."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.components import (
    check_version_compatibility,
)
from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
    xp_add_at,
    xp_asarray_nodetach,
    xp_matmul,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.nn import (
    layers,
)
from deepmd.dpmodel.nn.seed import (
    child_seed,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    PRECISION_DICT,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.spin import (
    validate_spin_mode,
)

from ..type_tables import (
    ElementPrior,
    SeZMTypeEmbedding,
    TypeSelection,
    frame_embedding_features,
    frame_embedding_tables,
    zero_projection,
)
from .indexing import (
    build_gie_zonal_index,
    get_so3_dim_of_lmax,
)
from .variables import (
    variables_with_prefix,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.nn.network import (
        NativeLayer,
    )

    from .edge_cache import (
        EdgeCache,
    )


class GeometricInitialEmbedding(NativeOP):
    """
    Geometric initial embedding that adds zonal (m=0) rotated features.

    This module rotates pre-computed radial features for each degree l >= 1 using the
    zonal (m=0) column of the cached inverse Wigner-D blocks (local->global).
    The l=0 component is not computed here since it comes from type embedding.

    Parameters
    ----------
    lmax
        Maximum node degree for the initial embedding.
    channels
        Number of channels per (l, m) coefficient.
    precision
        Parameter precision.
    """

    def __init__(
        self,
        *,
        lmax: int,
        channels: int,
        precision: str = DEFAULT_PRECISION,
    ) -> None:
        self.lmax = int(lmax)
        self.channels = int(channels)
        self.ebed_dim = get_so3_dim_of_lmax(self.lmax)
        self.precision = precision
        (
            node_row_index,
            node_zonal_m0_col_index,
            node_radial_l_index,
        ) = build_gie_zonal_index(self.lmax)
        # One aligned entry per non-scalar node row: output row, local m=0
        # column, and the matching radial degree slot.
        set_buffer(self, "non_scalar_row_index", node_row_index)
        set_buffer(self, "zonal_m0_col_index_for_row", node_zonal_m0_col_index)
        set_buffer(self, "radial_slot_index_for_row", node_radial_l_index)

    def call(
        self,
        *,
        n_nodes: int,
        edge_cache: EdgeCache,
        radial_feat: Any,
        zonal_coupling: Any = None,
    ) -> Any:
        """
        Parameters
        ----------
        n_nodes
            Number of nodes (nf*nloc).
        edge_cache
            Per-edge cache containing geometry, weights, and Wigner-D blocks.
        radial_feat
            Per-edge radial features with shape (E, lmax, C) for l=1..lmax.
        zonal_coupling
            Optional precomputed zonal coupling with shape (E, D-1). If None,
            it is gathered from ``edge_cache.Dt_full``.

        Returns
        -------
        Array
            Initial features to add with shape (N, D, C). l=0 is guaranteed zero.
        """
        if self.lmax == 0:
            xp = array_api_compat.array_namespace(edge_cache.edge_vec)
            return xp.zeros(
                (n_nodes, self.ebed_dim, self.channels),
                dtype=edge_cache.edge_vec.dtype,
                device=array_api_compat.device(edge_cache.edge_vec),
            )
        if zonal_coupling is None:
            zonal_coupling = self.zonal_rows(edge_cache.Dt_full, self.ebed_dim - 1)
        return self._scatter(n_nodes, edge_cache, radial_feat, zonal_coupling)

    def zonal_rows(self, matrix: Array, count: int) -> Array:
        """Gather the matching m=0 column of the first count nonscalar rows."""
        xp = array_api_compat.array_namespace(matrix)
        size = matrix.shape[-1]
        index = xp_asarray_nodetach(
            xp,
            self.non_scalar_row_index[:count] * size
            + self.zonal_m0_col_index_for_row[:count],
            device=array_api_compat.device(matrix),
        )
        return xp.take(
            xp.reshape(matrix, (matrix.shape[0], size * size)), index, axis=1
        )

    def _scatter(
        self,
        n_nodes: int,
        edge_cache: EdgeCache,
        radial_feat: Array,
        zonal_coupling: Array,
    ) -> Array:
        """Reduce the rotated radial messages into normalized node features."""
        xp = array_api_compat.array_namespace(edge_cache.edge_vec)
        device = array_api_compat.device(edge_cache.edge_vec)
        dtype = edge_cache.edge_vec.dtype
        n_edge = edge_cache.dst.shape[0]
        # Each non-scalar packed row reuses the radial feature of its degree.
        radial_slot_index = xp_asarray_nodetach(
            xp, self.radial_slot_index_for_row, device=device
        )
        radial_value_for_row = xp.take(
            radial_feat, radial_slot_index, axis=1
        )  # (E, D-1, C)
        non_scalar_message = (
            zonal_coupling[:, :, None] * radial_value_for_row
        )  # (E, D-1, C)

        # The scalar channel is supplied by the type embedding.
        edge_mask = edge_cache.edge_mask
        if edge_mask is not None:
            non_scalar_message = non_scalar_message * xp.astype(
                xp.reshape(edge_mask, (n_edge, 1, 1)),
                non_scalar_message.dtype,
                copy=False,
            )
        non_scalar_out = xp_add_at(
            xp.zeros(
                (n_nodes, self.ebed_dim - 1, self.channels),
                dtype=non_scalar_message.dtype,
                device=device,
            ),
            edge_cache.dst,
            non_scalar_message,
        )  # (N, D-1, C)
        out = xp.concat(
            [
                xp.zeros(
                    (n_nodes, 1, self.channels),
                    dtype=non_scalar_out.dtype,
                    device=device,
                ),
                non_scalar_out,
            ],
            axis=1,
        )  # (N, D, C)
        out = out * xp.astype(edge_cache.inv_sqrt_deg, out.dtype, copy=False)
        return xp.astype(out, dtype, copy=False)

    def serialize(self) -> dict[str, Any]:
        return {
            "@class": "GeometricInitialEmbedding",
            "@version": 1,
            "lmax": self.lmax,
            "channels": self.channels,
            "precision": precision_name(self.precision),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> GeometricInitialEmbedding:
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "GeometricInitialEmbedding":
            raise ValueError(f"Invalid class for GeometricInitialEmbedding: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        return cls(**data)


def spin_environment_coordinates(moment: Any) -> Any:
    r"""Build homogeneous spin coordinates before applying the edge envelope.

    The output contains the vector, squared magnitude, and five normalized
    degree-two harmonics, with shape (..., 9). The harmonic normalization gives
    Q(s) . Q(t) = 3/2 (s . t)^2 - 1/2 |s|^2 |t|^2. All coordinates are
    polynomial at zero moment. The input moment already carries its type mask.
    """
    xp = array_api_compat.array_namespace(moment)
    x, y, z = moment[..., 0], moment[..., 1], moment[..., 2]
    magnitude = xp.sum(moment * moment, axis=-1, keepdims=True)
    root_three = math.sqrt(3.0)
    quadrupole = xp.stack(
        [
            root_three * x * y,
            root_three * y * z,
            0.5 * (2.0 * z * z - x * x - y * y),
            root_three * x * z,
            0.5 * root_three * (x * x - y * y),
        ],
        axis=-1,
    )
    return xp.concat([moment, magnitude, quadrupole], axis=-1)


def _gram_features(density: Array, axis_dim: int) -> Array:
    """Contract one family of densities and flatten the retained Gram columns."""
    xp = array_api_compat.array_namespace(density)
    gram = xp_matmul(xp.permute_dims(density, (0, 2, 1)), density[:, :, :axis_dim])
    return xp.reshape(gram, (density.shape[0], density.shape[2] * axis_dim))


def spin_environment_invariants(moments: Any, axis_dim: int) -> Any:
    """Contract normalized spin densities into independent invariant blocks.

    Parameters
    ----------
    moments
        Vector, magnitude and quadrupole densities with shape (N, 9, K).
    axis_dim
        Number of leading radial channels retained on the second Gram axis.

    Returns
    -------
    Array
        Concatenated magnitude density, vector Gram and quadrupole Gram with
        shape (N, K + 2 * K * axis_dim). No cross-family contractions occur.
    """
    xp = array_api_compat.array_namespace(moments)
    return xp.concat(
        [
            moments[:, 3, :],
            _gram_features(moments[:, :3, :], axis_dim),
            _gram_features(moments[:, 4:, :], axis_dim),
        ],
        axis=-1,
    )


def _radial_width(embed_dim: int, type_dim: int) -> int:
    """Reserve two type embeddings in the edge network input."""
    return max(32, embed_dim - 2 * type_dim)


def environment_widths(embed_dim: int) -> tuple[int, int, int]:
    """Return the retained Gram width, type width and hidden width."""
    axis_dim = min(4 if embed_dim < 64 else 8, max(1, embed_dim - 1))
    type_dim = min(32, max(8, embed_dim // 4))
    input_dim = _radial_width(embed_dim, type_dim) + 2 * type_dim
    return axis_dim, type_dim, min(256, max(2 * embed_dim, input_dim))


class _MagneticEmbedding(NativeOP):
    """Type-dependent spin masks stay local to each task sharing the weights."""

    ntypes: int
    precision: str
    spin_mask: Array

    def _init_spin_mask(self, flags: list[bool] | None) -> None:
        self.spin_flags = None if flags is None else [bool(flag) for flag in flags]
        if self.spin_flags is None:
            return
        if len(self.spin_flags) != self.ntypes:
            raise ValueError("`use_spin` length must equal `ntypes`")
        mask = np.asarray(
            [*self.spin_flags, False], dtype=PRECISION_DICT[self.precision.lower()]
        )
        set_buffer(self, "spin_mask", mask, persistent=False)

    def remap_types(self, selection: TypeSelection) -> None:
        """Reorder the branch-local flags and preserve the inactive padding row."""
        self.ntypes = len(selection.indices)
        if self.spin_flags is not None:
            self.spin_flags = [self.spin_flags[i] for i in selection.indices]
            set_buffer(
                self, "spin_mask", selection.rows(self.spin_mask), persistent=False
            )

    def conditioned_spin(self, spin: Array, atype: Array) -> Array:
        """Mask inactive and padded types before forming moment contractions."""
        xp = array_api_compat.array_namespace(spin)
        mask = xp_asarray_nodetach(
            xp, self.spin_mask, device=array_api_compat.device(spin)
        )
        index = xp.astype(atype, xp.int64, copy=False)
        rows = xp.where((index >= 0) & (index < self.ntypes), index, self.ntypes)
        return (
            xp.astype(spin, get_xp_precision(xp, self.precision), copy=False)
            * xp.take(mask, rows, axis=0)[:, None]
        )


class EnvironmentInitialEmbedding(_MagneticEmbedding):
    """
    Environment matrix initial embedding for l=0 features.

    For the regularized distance r, each edge contributes four coordinates
    ``[s, s * r_hat]`` with ``s = edge_env / r`` and ``r_hat = edge_vec / r``.
    Each coordinate multiplies a learned edge feature obtained from radial
    and independent type embeddings. Summing by destination gives a density
    with shape (N, 4, embed_dim). Its first ``axis_dim`` Gram columns feed
    the projection to scalar FiLM logits.

    Native spin adds masked vector, squared-magnitude and homogeneous
    quadrupole densities to the same reduction. Their magnitude density and
    separate vector/quadrupole Grams feed an independent output projection;
    the geometric projection retains its own weights and contraction.

    Parameters
    ----------
    ntypes : int
        Number of atom types.
    n_radial : int
        Number of radial basis functions.
    channels : int
        Output channel dimension per FiLM branch (final output is 2*channels).
    embed_dim : int
        G network output dimension (filter width).
    axis_dim : int
        D matrix axis dimension (must be < embed_dim).
    type_dim : int
        Dimension for independent type embeddings in env_seed.
    hidden_dim : int
        Hidden layer size for G network.
    mlp_bias : bool
        Whether to enable bias terms in env-seed MLP layers
        (`rbf_proj_layer1/2` and `g_layer1/2`).
    activation_function : str
        Activation function for G network hidden layer.
    use_spin : list[bool] | None
        Per-type spin flags. Masked neighbor vector, magnitude and quadrupole
        densities share the geometric radial/type weights and have independent
        invariant output weights. Non-magnetic moments contribute zero at every
        derivative order.
    precision : str
        Parameter precision.
    trainable : bool
        Whether parameters are trainable.
    seed : int | list[int] | None
        Random seed for reproducibility.
    element_prior : ElementPrior, optional
        Residual prior of the independent edge type embedding, by default None.
    """

    _type_embedding_cls = SeZMTypeEmbedding
    _element_prior_cls = ElementPrior
    _RADIAL_LAYERS = ("rbf_proj_layer1", "rbf_proj_layer2")
    _FILTER_LAYERS = ("g_layer1", "g_layer2")
    LEARNED_LAYERS = (
        *_RADIAL_LAYERS,
        "env_type_embed",
        *_FILTER_LAYERS,
        "output_proj",
        "spin_output_proj",
    )

    def __init__(
        self,
        *,
        ntypes: int,
        n_radial: int,
        channels: int,
        embed_dim: int = 64,
        axis_dim: int = 8,
        type_dim: int = 16,
        hidden_dim: int = 64,
        mlp_bias: bool = False,
        activation_function: str = "silu",
        use_spin: list[bool] | None = None,
        precision: str = DEFAULT_PRECISION,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        element_prior: ElementPrior | None = None,
    ) -> None:
        # === Validate parameters ===
        if not 1 <= axis_dim <= embed_dim:
            raise ValueError(
                f"`axis_dim` must be between 1 and `embed_dim` ({embed_dim}), got {axis_dim}"
            )

        self.ntypes = int(ntypes)
        self.n_radial = int(n_radial)
        self.channels = int(channels)
        self.embed_dim = int(embed_dim)
        self.axis_dim = int(axis_dim)
        self.type_dim = int(type_dim)
        self.hidden_dim = int(hidden_dim)
        self.mlp_bias = bool(mlp_bias)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        self._init_spin_mask(use_spin)
        # Geometry and spin families share the radial/type weights and the
        # destination reduction. Independent contractions retain their distinct
        # spatial and time-reversal transformation laws.
        self.geometry_coord_dim = 4
        self.coord_dim = self.geometry_coord_dim + (
            9 if self.spin_flags is not None else 0
        )

        # === RBF projection: n_radial -> rbf_out_dim (two-layer MLP) ===
        self.rbf_out_dim = _radial_width(self.embed_dim, self.type_dim)
        seed_rbf_proj = child_seed(seed, 0)
        linear_cls = layers(self).NativeLayer
        self.rbf_proj_layer1 = linear_cls(
            self.n_radial,
            self.rbf_out_dim,
            bias=self.mlp_bias,
            activation_function=self.activation_function,
            precision=self.precision,
            seed=child_seed(seed_rbf_proj, 0),
            trainable=self.trainable,
        )
        self.rbf_proj_layer2 = linear_cls(
            self.rbf_out_dim,
            self.rbf_out_dim,
            bias=self.mlp_bias,
            activation_function=None,
            precision=self.precision,
            seed=child_seed(seed_rbf_proj, 1),
            trainable=self.trainable,
        )

        # === Independent type embedding: ntypes -> type_dim ===
        # Individual type embedding
        seed_type_embed = child_seed(seed, 1)
        self.env_type_embed = self._type_embedding_cls(
            ntypes=self.ntypes,
            embed_dim=self.type_dim,
            precision=self.precision,
            seed=seed_type_embed,
            trainable=self.trainable,
            element_prior=element_prior,
        )

        # === G network: (rbf_out_dim + 2*type_dim) -> hidden_dim -> embed_dim ===
        seed_g_net = child_seed(seed, 2)
        g_in_dim = self.rbf_out_dim + 2 * self.type_dim
        self.g_layer1 = linear_cls(
            g_in_dim,
            self.hidden_dim,
            bias=self.mlp_bias,
            activation_function=self.activation_function,
            precision=self.precision,
            seed=child_seed(seed_g_net, 0),
            trainable=self.trainable,
        )
        self.g_layer2 = linear_cls(
            self.hidden_dim,
            self.embed_dim,
            bias=self.mlp_bias,
            activation_function=None,
            precision=self.precision,
            seed=child_seed(seed_g_net, 1),
            trainable=self.trainable,
        )

        # === Output projection: embed_dim * axis_dim -> 2*channels ===
        # Zero init so FiLM logits start at zero; strengths control magnitude.
        seed_out = child_seed(seed, 3)
        self.output_proj = linear_cls(
            self.embed_dim * self.axis_dim,
            2 * self.channels,
            bias=False,
            activation_function=None,
            precision=self.precision,
            seed=seed_out,
            trainable=self.trainable,
        )
        zero_projection(self.output_proj)

        # === Native spin: masked densities and independent invariant readout ===
        if self.spin_flags is not None:
            spin_width = self.embed_dim * (1 + 2 * self.axis_dim)
            self.spin_output_proj = linear_cls(
                spin_width,
                2 * self.channels,
                bias=False,
                activation_function=None,
                precision=self.precision,
                seed=child_seed(seed, 4),
                trainable=self.trainable,
            )
            zero_projection(self.spin_output_proj)

    def remap_types(self, selection: TypeSelection) -> None:
        """Reorder the environment type table and its optional spin mask."""
        super().remap_types(selection)
        self.env_type_embed.remap_types(selection)

    def call(
        self,
        *,
        edge_cache: EdgeCache,
        atype_flat: Any,
        n_nodes: int,
        spin: Any = None,
    ) -> Any:
        """
        Compute environment FiLM logits for l=0 conditioning.

        Parameters
        ----------
        edge_cache : EdgeCache
            Edge cache containing src, dst, edge_vec, edge_rbf, edge_env.
        atype_flat : Array
            Flattened atom types with shape (N,), where N = nf * nloc.
        n_nodes : int
            Number of nodes (N = nf * nloc).
        spin : Array | None
            Per-node spin vectors with shape (N, 3) for the native spin scheme.
            Used only when ``use_spin`` is set. The masked source moment forms
            vector, magnitude and quadrupole coordinates before envelope gating.
            When ``None`` these coordinates are zero-padded.

        Returns
        -------
        Array
            FiLM logits with shape (N, 2*channels).
        """
        xp = array_api_compat.array_namespace(edge_cache.edge_vec)
        src, dst = edge_cache.src, edge_cache.dst
        edge_vec = edge_cache.edge_vec  # (E, 3)
        edge_rbf = edge_cache.edge_rbf  # (E, n_radial)
        edge_env = edge_cache.edge_env  # (E, 1)
        n_edge = dst.shape[0]

        # === Step 1. Construct r_tilde = [s, s*r_hat] ===
        # s = edge_env * (1/r), r_hat = edge_vec / r
        inv_r = 1.0 / edge_cache.edge_len
        s = edge_env * inv_r  # (E, 1)
        r_hat = edge_vec * inv_r  # (E, 3)
        r_tilde = xp.concat([s, s * r_hat], axis=-1)  # (E, 4)

        atype_src = xp.take(atype_flat, src, axis=0)

        # Vector, magnitude and quadrupole coordinates are homogeneous in the
        # moment. The common C3 envelope multiplies each family once, retaining
        # smooth coordinate and spin derivatives at zero and at the cutoff.
        if self.spin_flags is not None:
            device = array_api_compat.device(edge_vec)
            if spin is not None:
                # Mask the source moment so a nonmagnetic atom has zero magnetic force.
                spin_src = xp.take(self.conditioned_spin(spin, atype_flat), src, axis=0)
                spin_chan = edge_env * spin_environment_coordinates(spin_src)
            else:
                spin_chan = xp.zeros(
                    (r_tilde.shape[0], 9), dtype=r_tilde.dtype, device=device
                )
            r_tilde = xp.concat([r_tilde, spin_chan], axis=-1)  # (E, coord_dim)

        # === Step 2. Compute G network input and output ===
        atype_dst = xp.take(atype_flat, dst, axis=0)
        type_src = self.env_type_embed(atype_src)  # (E, type_dim)
        type_dst = self.env_type_embed(atype_dst)  # (E, type_dim)

        # Project edge_rbf to rbf_out_dim (two-layer MLP)
        rbf_proj = self.rbf_proj_layer2(
            self.rbf_proj_layer1(edge_rbf)
        )  # (E, rbf_out_dim)

        # G network input: concat projected RBF and type embeddings
        g_input = xp.concat([rbf_proj, type_src, type_dst], axis=-1)  # (E, g_in_dim)
        g = self.g_layer2(self.g_layer1(g_input))  # (E, embed_dim)

        # === Step 3. Aggregate outer product by destination node ===
        # outer = r_tilde[:, :, None] * g[:, None, :], einsum "ei,ej->eij".
        outer = r_tilde[:, :, None] * g[:, None, :]  # (E, coord_dim, embed_dim)
        outer_flat = xp.reshape(
            outer, (n_edge, self.coord_dim * self.embed_dim)
        )  # (E, coord_dim*embed_dim)
        edge_mask = edge_cache.edge_mask
        if edge_mask is not None:
            outer_flat = outer_flat * xp.astype(
                xp.reshape(edge_mask, (n_edge, 1)), outer_flat.dtype, copy=False
            )
        env_agg = xp_add_at(
            xp.zeros(
                (n_nodes, self.coord_dim * self.embed_dim),
                dtype=outer_flat.dtype,
                device=array_api_compat.device(outer_flat),
            ),
            dst,
            outer_flat,
        )  # (N, coord_dim*embed_dim)
        env_agg = xp.reshape(
            env_agg, (n_nodes, self.coord_dim, self.embed_dim)
        )  # (N, coord_dim, embed_dim)

        # === Step 4. Smooth normalization by envelope-squared degree ===
        # Reuse the cache's inverse-sqrt degree so the version-aware
        # ``deg_norm_floor`` is applied consistently with GIE.
        env_agg = env_agg * xp.astype(
            edge_cache.inv_sqrt_deg, env_agg.dtype, copy=False
        )

        # === Step 5. D matrix construction: D = env_agg^T @ env_agg[:,:,:axis_dim] ===
        # Each family contracts independently: geometric invariants retain
        # their projection, while spin invariants receive separate output
        # weights without spin/geometry or odd-time-reversal cross terms.
        geometry = env_agg[:, : self.geometry_coord_dim, :]
        logits = self.output_proj(_gram_features(geometry, self.axis_dim))
        if self.spin_flags is not None:
            spin_features = spin_environment_invariants(
                env_agg[:, self.geometry_coord_dim :, :], self.axis_dim
            )
            logits = logits + self.spin_output_proj(spin_features)
        return logits

    def _parameter_slots(
        self,
    ) -> Iterator[tuple[str, NativeLayer | SeZMTypeEmbedding, str | None]]:
        """Yield linear weights and the nested type table in checkpoint order."""
        for name in self._RADIAL_LAYERS:
            yield f"{name}.matrix", getattr(self, name), "w"
        yield "env_type_embed.", self.env_type_embed, None
        for name in (*self._FILTER_LAYERS, "output_proj"):
            yield f"{name}.matrix", getattr(self, name), "w"
        if self.mlp_bias:
            for name in (*self._RADIAL_LAYERS, *self._FILTER_LAYERS):
                yield f"{name}.bias", getattr(self, name), "b"
        if self.spin_flags is not None:
            yield "spin_output_proj.matrix", self.spin_output_proj, "w"

    def _variables(self) -> dict[str, np.ndarray]:
        """Map layer weights to the portable checkpoint keys."""
        variables = {}
        for key, layer, attr in self._parameter_slots():
            if attr is None:
                for name, value in layer._variables().items():
                    variables[key + name] = value
            else:
                variables[key] = to_numpy_array(getattr(layer, attr))
        return variables

    def _load_variables(self, variables: dict[str, Any]) -> None:
        prec = PRECISION_DICT[self.precision.lower()]
        for key, layer, attr in self._parameter_slots():
            if attr is None:
                layer._load_variables(variables_with_prefix(variables, key))
            else:
                layer.set_weight(attr, np.asarray(variables[key], dtype=prec))

    def serialize(self) -> dict[str, Any]:
        return {
            "@class": "EnvironmentInitialEmbedding",
            "@version": 1,
            "config": {
                "ntypes": self.ntypes,
                "n_radial": self.n_radial,
                "channels": self.channels,
                "embed_dim": self.embed_dim,
                "axis_dim": self.axis_dim,
                "type_dim": self.type_dim,
                "hidden_dim": self.hidden_dim,
                "mlp_bias": self.mlp_bias,
                "activation_function": self.activation_function,
                "use_spin": self.spin_flags,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
                "element_prior": (
                    None
                    if self.env_type_embed.element_prior is None
                    else self.env_type_embed.element_prior._config()
                ),
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> EnvironmentInitialEmbedding:
        """Deserialize from dictionary."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "EnvironmentInitialEmbedding":
            raise ValueError(f"Invalid class: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = dict(data.pop("config"))
        variables = data.pop("@variables")
        config.pop("eps", None)  # Distances are regularized in the edge cache.
        prior_config = config.get("element_prior")
        if prior_config is not None:
            # The record carries the constructor arguments of the prior; the
            # stored arrays replace its rebuilt standard tables below.
            config["element_prior"] = cls._element_prior_cls(**prior_config)
        obj = cls(**config)
        obj._load_variables(variables)
        return obj


class ChargeSpinEmbedding(NativeOP):
    """
    Frame-level charge and spin embedding for scalar type features.

    Parameters
    ----------
    embed_dim
        Embedding dimension.
    activation_function
        Activation function used by the mixing layer.
    precision
        Parameter precision.
    seed
        Random seed for initialization.
    trainable
        Whether parameters are trainable.
    """

    _type_embedding_cls = SeZMTypeEmbedding

    def __init__(
        self,
        *,
        embed_dim: int,
        activation_function: str,
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        if self.embed_dim <= 0:
            raise ValueError("`embed_dim` must be positive")

        self.charge_embedding, self.spin_embedding = frame_embedding_tables(
            self._type_embedding_cls,
            self.embed_dim,
            precision=self.precision,
            trainable=self.trainable,
            seed=seed,
        )
        self.mix_layer = layers(self).NativeLayer(
            2 * self.embed_dim,
            self.embed_dim,
            activation_function=self.activation_function,
            precision=self.precision,
            seed=child_seed(seed, 2),
            trainable=self.trainable,
        )

    def call(self, charge_spin: Any) -> Any:
        """
        Embed frame-level charge and spin.

        Parameters
        ----------
        charge_spin
            Frame conditions with shape (nf, 2). Each row contains the total
            charge and spin multiplicity of one frame.

        Returns
        -------
        Array
            Mixed condition embedding with shape (nf, embed_dim).
        """
        features = frame_embedding_features(
            charge_spin, self.charge_embedding, self.spin_embedding
        )
        return self.mix_layer(features)

    def _variables(self) -> dict[str, np.ndarray]:
        """Map layer weights to the portable checkpoint keys."""
        return {
            "charge_embedding.adam_type_embedding": to_numpy_array(
                self.charge_embedding.adam_type_embedding
            ),
            "spin_embedding.adam_type_embedding": to_numpy_array(
                self.spin_embedding.adam_type_embedding
            ),
            "mix_layer.matrix": to_numpy_array(self.mix_layer.w),
            "mix_layer.bias": to_numpy_array(self.mix_layer.b),
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Restore the layer weights from the portable checkpoint."""
        prec = PRECISION_DICT[self.precision.lower()]
        self.charge_embedding._load_variables(
            variables_with_prefix(variables, "charge_embedding.")
        )
        self.spin_embedding._load_variables(
            variables_with_prefix(variables, "spin_embedding.")
        )
        self.mix_layer._load_variables(
            {
                "w": np.asarray(variables["mix_layer.matrix"], dtype=prec),
                "b": np.asarray(variables["mix_layer.bias"], dtype=prec),
            }
        )

    def serialize(self) -> dict[str, Any]:
        """Serialize the ChargeSpinEmbedding to a dict."""
        return {
            "@class": "ChargeSpinEmbedding",
            "@version": 1,
            "config": {
                "embed_dim": self.embed_dim,
                "activation_function": self.activation_function,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> ChargeSpinEmbedding:
        """Deserialize a ChargeSpinEmbedding from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "ChargeSpinEmbedding":
            raise ValueError(f"Invalid class for ChargeSpinEmbedding: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = data.pop("config")
        variables = data.pop("@variables")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj


def spin_pair_invariants(
    moment: Any, src: Any, dst: Any, edge_vec: Any, spin_mode: str
) -> Any:
    r"""Form time-even pair scalars from masked moments and bond vectors.

    The exchange block is (|s_i|², |s_j|², s_i·s_j). The orbit block appends
    ((s_i·u)², (s_j·u)², (s_i·u)(s_j·u)), with u = r / sqrt(r² + 1e-20).
    The regularized direction is smooth at coincident positions and transforms
    as a polar vector. Only the simultaneous reversal of all moments is imposed;
    the signed exchange correlation distinguishes parallel and antiparallel spins.
    """
    xp = array_api_compat.array_namespace(moment)
    si = xp.take(moment, xp.astype(dst, xp.int64, copy=False), axis=0)
    sj = xp.take(moment, xp.astype(src, xp.int64, copy=False), axis=0)
    features = [
        xp.sum(si * si, axis=-1),
        xp.sum(sj * sj, axis=-1),
        xp.sum(si * sj, axis=-1),
    ]
    if spin_mode == "orbit":
        u = edge_vec / xp.sqrt(
            xp.sum(edge_vec * edge_vec, axis=-1, keepdims=True) + 1e-20
        )
        pi = xp.sum(si * u, axis=-1)
        pj = xp.sum(sj * u, axis=-1)
        features.extend([pi * pi, pj * pj, pi * pj])
    return xp.stack(features, axis=-1)


class SpinEmbedding(_MagneticEmbedding):
    r"""Embed time-even on-site and pair spin invariants.

    ``exchange`` uses the two squared moments and their signed dot product.
    ``orbit`` also uses the two squared bond projections and their product.
    For an orthogonal spatial map R, a moment transforms as det(R) R s:
    each bond projection gains det(R), so every emitted product is invariant.
    All inputs have even total spin order; arbitrary subsequent nonlinearities
    therefore preserve global time reversal. A single-site flip is not a
    symmetry because the signed pair dot product changes sign.

    The on-site map conditions scalar type features. The pair map conditions
    the shared radial basis and hence every interaction block. Its output is
    multiplied by the edge envelope, including the exclusion mask.
    Both output maps start at zero to preserve spin-free initialization.
    """

    LEARNED_LAYERS = ("mag_layer1", "mag_layer2", "pair_layer")

    def __init__(
        self,
        *,
        ntypes: int,
        channels: int,
        n_radial: int,
        spin_mode: str = "orbit",
        use_spin: list[bool],
        activation_function: str = "silu",
        precision: str = DEFAULT_PRECISION,
        seed: int | list[int] | None = None,
        trainable: bool = True,
    ) -> None:
        self.ntypes = int(ntypes)
        self.channels = int(channels)
        self.n_radial = int(n_radial)
        self.spin_mode = validate_spin_mode(spin_mode)
        self.activation_function = str(activation_function)
        self.precision = precision
        self.trainable = bool(trainable)
        if self.ntypes <= 0:
            raise ValueError("`ntypes` must be positive")
        if self.channels <= 0:
            raise ValueError("`channels` must be positive")
        self._init_spin_mask(use_spin)

        # === l=0 magnitude network: |s|^2 -> channels ===
        seed_scalar = child_seed(seed, 0)
        linear_cls = layers(self).NativeLayer
        self.mag_layer1 = linear_cls(
            1,
            self.channels,
            bias=False,
            activation_function=self.activation_function,
            precision=self.precision,
            seed=child_seed(seed_scalar, 0),
            trainable=self.trainable,
        )
        self.mag_layer2 = linear_cls(
            self.channels,
            self.channels,
            bias=False,
            activation_function=None,
            precision=self.precision,
            seed=child_seed(seed_scalar, 1),
            trainable=self.trainable,
        )
        zero_projection(self.mag_layer2)

        self.pair_layer = linear_cls(
            3 if spin_mode == "exchange" else 6,
            self.n_radial,
            bias=False,
            activation_function=None,
            precision=self.precision,
            seed=child_seed(seed, 1),
            trainable=self.trainable,
        )
        zero_projection(self.pair_layer)

    def call(self, spin: Any, atype: Any) -> Any:
        """Return scalar type conditioning with shape (N, channels)."""
        xp = array_api_compat.array_namespace(spin)
        moment = self.conditioned_spin(spin, atype)
        magnitude = xp.sum(moment * moment, axis=-1, keepdims=True)
        # Subtract the activation at zero, including for sigmoid-like choices.
        hidden = self.mag_layer1(magnitude) - self.mag_layer1(
            xp.zeros((1, 1), dtype=moment.dtype, device=array_api_compat.device(moment))
        )
        return self.mag_layer2(hidden)

    def edge_features(self, spin: Any, atype: Any, edge_cache: EdgeCache) -> Any:
        """Return enveloped pair conditioning with shape (E, n_radial)."""
        moment = self.conditioned_spin(spin, atype)
        features = spin_pair_invariants(
            moment, edge_cache.src, edge_cache.dst, edge_cache.edge_vec, self.spin_mode
        )
        return self.pair_layer(features) * edge_cache.edge_env

    def _variables(self) -> dict[str, np.ndarray]:
        """Map layer weights to the portable checkpoint keys."""
        return {
            f"{name}.matrix": to_numpy_array(getattr(self, name).w)
            for name in self.LEARNED_LAYERS
        }

    def _load_variables(self, variables: dict[str, Any]) -> None:
        """Load the scalar and pair projections."""
        prec = PRECISION_DICT[self.precision.lower()]
        for name in self.LEARNED_LAYERS:
            layer = getattr(self, name)
            layer.set_weight("w", np.asarray(variables[f"{name}.matrix"], dtype=prec))

    def serialize(self) -> dict[str, Any]:
        """Serialize the SpinEmbedding to a dict."""
        return {
            "@class": "SpinEmbedding",
            "@version": 1,
            "config": {
                "ntypes": self.ntypes,
                "channels": self.channels,
                "n_radial": self.n_radial,
                "spin_mode": self.spin_mode,
                "use_spin": self.spin_flags,
                "activation_function": self.activation_function,
                "precision": precision_name(self.precision),
                "trainable": self.trainable,
                "seed": None,
            },
            "@variables": self._variables(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> SpinEmbedding:
        """Deserialize a SpinEmbedding from a dict."""
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "SpinEmbedding":
            raise ValueError(f"Invalid class for SpinEmbedding: {data_cls}")
        version = int(data.pop("@version"))
        check_version_compatibility(version, 1, 1)
        config = data.pop("config")
        variables = data.pop("@variables")
        obj = cls(**config)
        obj._load_variables(variables)
        return obj
