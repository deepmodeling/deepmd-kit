# SPDX-License-Identifier: LGPL-3.0-or-later
"""
DPA4/SeZM descriptor: Smooth Equivariant Zone-bridging Model.

dpmodel (array-API) backend

This implementation is designed around two goals:

1) Conservative forces: the descriptor is computed from differentiable energy.
2) Efficient inference: edge geometry is shared, and blocks with the same
   cutoff reuse their radial features and geometric caches.

Shared descriptor building blocks live in the `dpa4_nn` subpackage.

Runtime flow at a glance:
1) Build shared geometry and an edge cache for every distinct cutoff.
2) Run interaction blocks on their compact edge sets.
3) Return scalar (`l=0`) descriptor channels for fitting.

Layout notes
------------
- Node-level backbone features use contiguous `(N, D_node, 1, C)` where
  `D_node=(l_schedule[i]+extra_node_l+1)^2` and `C=channels`.
- The singleton focus axis is kept only to reuse the existing equivariant
  operators; real multi-focus structure lives strictly inside `SO2Convolution`.
- Edge-level SO(2) internal operators keep m-major reduced layout
  `(E, F, D_m_trunc, Cf)` with `F=n_focus` and `Cf=focus_dim` inside the
  SO(2) branch only.

This module is the dpmodel (array-API) port of
``deepmd.pt.model.descriptor.sezm``.
"""

from __future__ import (
    annotations,
)

import functools
import math
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel import (
    NativeOP,
)
from deepmd.dpmodel.array_api import (
    xp_asarray_nodetach,
)
from deepmd.dpmodel.common import (
    PRECISION_DICT,
    get_xp_precision,
    to_numpy_array,
)
from deepmd.dpmodel.utils import (
    EnvMat,
)
from deepmd.dpmodel.utils.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.utils.exclude_mask import (
    PairExcludeMask,
)
from deepmd.dpmodel.utils.expert_route import (
    ExpertComponent,
    UnitRoute,
)
from deepmd.dpmodel.utils.neighbor_graph import (
    apply_pair_exclusion,
    frame_id_from_n_node,
    graph_from_dense_quartet,
)
from deepmd.dpmodel.utils.seed import (
    child_seed,
)
from deepmd.dpmodel.utils.update_sel import (
    UpdateSel,
)
from deepmd.utils.block_cutoff import (
    resolve_block_cutoffs,
)
from deepmd.utils.bridging import (
    DEFAULT_SUPPORT,
    drop_retired_descriptor_options,
)
from deepmd.utils.charge_state import (
    validate_charge_state,
)
from deepmd.utils.version import (
    check_version_compatibility,
)

from .base_descriptor import (
    BaseDescriptor,
)
from .dpa4_nn.attention import (
    inverse_softplus,
)
from .dpa4_nn.attn_res import (
    DepthAttnRes,
)
from .dpa4_nn.block import (
    SeZMInteractionBlock,
)
from .dpa4_nn.edge_cache import (
    EdgeCache,
    _edge_cache_from_arrays,
    edge_cache_to_dtype,
    load_or_measure_envelope_mass,
    merge_envelope_mass,
    restrict_edge_cache,
    store_envelope_mass,
)
from .dpa4_nn.embedding import (
    ChargeSpinEmbedding,
    ElementPrior,
    EnvironmentInitialEmbedding,
    GeometricInitialEmbedding,
    SeZMTypeEmbedding,
    SpinEmbedding,
)
from .dpa4_nn.ffn import (
    EquivariantFFN,
)
from .dpa4_nn.indexing import (
    get_so3_dim_of_lmax,
)
from .dpa4_nn.norm import (
    EquivariantRMSNorm,
    ScalarRMSNorm,
)
from .dpa4_nn.radial import (
    C3CutoffEnvelope,
    RadialBasis,
    RadialMLP,
)
from .dpa4_nn.utils import (
    ATTN_RES_MODES,
    get_promoted_dtype,
    kernels_enabled,
)
from .dpa4_nn.wignerd import (
    WignerDCalculator,
    build_edge_quaternion,
)
from .make_base_descriptor import (
    GraphFeatures,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.utils.expert_route import (
        ExpertCondition,
        ExpertScenario,
    )
    from deepmd.dpmodel.utils.neighbor_graph import (
        NeighborGraph,
    )
    from deepmd.utils.data_system import (
        DeepmdDataSystem,
    )
    from deepmd.utils.path import (
        DPPath,
    )


def _graph_from_padded_nlist(
    coord_ext: Array,
    atype_ext: Array,
    nlist: Array,
    mapping: Array | None,
) -> tuple[NeighborGraph, Array]:
    """Dense-topology extraction for DPA4: ``src_ok``-sanitized nlist -> graph.

    This is the ONE owner of DPA4's dense-nlist topology contract. It
    reproduces the pt SeZM ``edge_keep`` semantics (pt's ``src_ok`` filter,
    see ``deepmd.pt.model.descriptor.sezm_nn.edge_cache.build_edge_cache``):
    beyond the native ``nlist == -1`` padding, a neighbor slot is also
    invalid when its LOCAL source index falls outside ``[0, nloc)`` --

    - ``mapping`` given: the mapped owner ``mapping[nlist]`` is out of range
      (covers broken ghosts with ``mapping == -1``, which pt drops and the
      retired dp dense builder masked);
    - ``mapping is None`` (neighbor indices already local): the entry itself
      is out of ``[0, nloc)``.

    Invalid slots are rewritten to ``-1`` BEFORE conversion, so
    :func:`graph_from_dense_quartet` treats them as native padding (masked
    edge, in-range placeholder indices, zero geometry) -- semantically
    identical to the retired dense builder's masked slots. The gather that
    tests the mapped source uses ``where(nlist >= 0, nlist, 0)`` clamping,
    so no negative index is ever gathered. The ``mapping is None`` identity
    case itself is owned by :func:`graph_from_dense_quartet` (applied after
    this sanitization). This contract is pinned by
    ``source/tests/pt/model/test_dpa4_dpmodel_parity.py``
    (``TestEdgeCacheParity`` and the descriptor-parity fixtures with a
    broken ghost mapping).

    Parameters
    ----------
    coord_ext
        Extended coordinates with shape (nf, nall, 3), already in the
        caller's compute precision (edge vectors are subtracted inside the
        converter in this dtype).
    atype_ext
        Extended atom types with shape (nf, nall).
    nlist
        Padded neighbor list with shape (nf, nloc, nnei); ``-1`` is padding.
    mapping
        Extended -> local-owner index with shape (nf, nall), or ``None``
        when neighbor indices are already local.

    Returns
    -------
    tuple[NeighborGraph, Array]
        The shape-static row-major graph over the local atoms and the flat
        local atom types with shape (nf * nloc,).
    """
    xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
    device = array_api_compat.device(nlist)
    nf, nloc, _ = nlist.shape
    nlist = xp.astype(nlist, xp.int64)
    valid = nlist >= 0
    nl_safe = xp.where(valid, nlist, xp.zeros_like(nlist))
    if mapping is None:
        # Neighbor indices are already local owners.
        src_local = nl_safe
    else:
        nall = atype_ext.shape[1]
        mapping_flat = xp.astype(xp.reshape(mapping, (-1,)), xp.int64)
        frame_idx = xp.reshape(xp.arange(nf, dtype=xp.int64, device=device), (nf, 1, 1))
        src_local = xp.reshape(
            xp.take(
                mapping_flat,
                xp.reshape(frame_idx * nall + nl_safe, (-1,)),
                axis=0,
            ),
            nlist.shape,
        )
    valid = valid & (src_local >= 0) & (src_local < nloc)
    nlist_sane = xp.where(
        valid, nl_safe, xp.full(nlist.shape, -1, dtype=xp.int64, device=device)
    )
    return graph_from_dense_quartet(coord_ext, atype_ext, nlist_sane, mapping)


PT_EXPT_ONLY_DPA4_DEFAULTS: dict[str, Any] = {
    "env_seed_embed_dim": 0,
    "use_element_prior": False,
}


def unsupported_pt_expt_only_dpa4_options(options: Mapping[str, Any]) -> list[str]:
    """Return ``pt_expt``-only DPA4 option names enabled in ``options``."""
    refused = [
        name
        for name, default in PT_EXPT_ONLY_DPA4_DEFAULTS.items()
        if name in options and options[name] != default
    ]
    return refused


def reject_pt_expt_only_dpa4_options(options: Mapping[str, Any]) -> None:
    """Raise ``NotImplementedError`` if any ``pt_expt``-only DPA4 option is enabled."""
    refused = unsupported_pt_expt_only_dpa4_options(options)
    if refused:
        raise NotImplementedError(
            f"The DPA4 options {refused} are implemented by the pt_expt backend "
            "only; train with `dp --pt-expt`"
        )


@BaseDescriptor.register("SeZM")
@BaseDescriptor.register("sezm")
@BaseDescriptor.register("DPA4")
@BaseDescriptor.register("dpa4")
class DescrptDPA4(ExpertComponent, NativeOP, BaseDescriptor):
    r"""
    SeZM descriptor.

    DPA4 stores the state of atom :math:`i` at layer :math:`l` as SO(3)
    coefficients :math:`\mathbf h_i^{(l,\ell,m)}`.  For an edge :math:`j\to i`,
    the source state is rotated into an edge-aligned frame, processed by an
    SO(2)-equivariant convolution, and rotated back:

    .. math::
        \mathbf q_{ji}^{(l)} =
        \mathbf D(\hat{\mathbf r}_{ji})^{-1}\mathbf h_j^{(l)},
        \qquad
        \mathbf m_{ji}^{(l)} =
        \mathbf D(\hat{\mathbf r}_{ji})
        \operatorname{SO2Conv}\!\left(
        \mathbf q_{ji}^{(l)},\boldsymbol\rho(r_{ji})\right),

    where :math:`\mathbf D` contains Wigner-D rotation blocks and
    :math:`\boldsymbol\rho` is the radial embedding multiplied by a smooth
    cutoff envelope.  In the baseline residual path, the aggregated message is
    first added directly to the node state, after which every equivariant FFN
    subblock applies its own residual update:

    .. math::

        \mathbf M_i^{(l)}=\sum_{j\in\mathcal N(i)}
        w_{ji}\mathbf m_{ji}^{(l)},\qquad
        \mathbf u_i^{(l,0)}=\mathbf h_i^{(l)}+\mathbf M_i^{(l)},

    .. math::

        \mathbf u_i^{(l,r)}=\mathbf u_i^{(l,r-1)}+
        \operatorname{FFN}_{\mathrm{eq},r}
        \!\left(\mathbf u_i^{(l,r-1)}\right),\qquad
        \mathbf h_i^{(l+1)}=\mathbf u_i^{(l,B)}.

    Consequently, one FFN subblock gives
    :math:`\mathbf h_i^{(l+1)}=\mathbf h_i^{(l)}+\mathbf M_i^{(l)}+
    \operatorname{FFN}_{\mathrm{eq}}(\mathbf h_i^{(l)}+\mathbf M_i^{(l)})`.
    The AttnRes modes replace these baseline shortcuts with selective
    depth-wise aggregation before the SO(2) and/or FFN units.

    The final read-out applies the configured scalar/equivariant read-out to
    the last interaction state and then keeps its invariant scalar output:

    .. math::
        \mathcal D_i = \operatorname{ScalarReadout}_{\mathrm{mode}}
        \left(\mathbf h_i^{(L)}\right).

    In ``so3_readout="none"`` mode, coefficients with :math:`\ell>0` are
    discarded and the :math:`\ell=0` slice is processed by the configured
    learned scalar residual FFN stack.  In ``"glu"`` and ``"mlp"`` modes,
    equivariant residual read-out blocks first fold higher-degree coefficients
    into the scalar channel before extraction.

    The weights :math:`w_{ji}` are either cutoff-envelope weights or normalized
    attention weights, depending on ``n_atten_head``.

    Execution outline
    -----------------
    1. Build a per-forward `EdgeCache` (geometry, envelope, Wigner-D).
    2. Build radial/type edge features per cutoff and reuse across matching blocks.
    3. Run `SeZMInteractionBlock` stack with optional l/m schedules.
    4. Extract scalar channels and apply the final scalar FFN.

    Parameters
    ----------
    ntypes
        Number of element types.
    sel
        Maximum number of neighbors per type within `rcut`.
        - int: broadcast to all types, e.g. sel=100 with ntypes=2 → [100, 100]
        - list[int]: sel[i] is the maximum number of type i atoms within `rcut`
    rcut
        Cutoff radius in Å, or one radius per block in any order. The graph
        uses the largest radius; initial environment and geometric features
        use the first block's radius. Each smaller radius has a compact edge
        cache and its own envelopes and density floor.
    env_exp
        C^3 cutoff envelope exponents. A list `[rbf_env_exp, edge_env_exp]`
        specifies the radial-basis and message-passing envelopes separately.
        A zero radial-basis exponent disables that envelope.
        An integer specifies only the message-passing envelope exponent and
        disables the radial-basis envelope.
        Larger values give weaker suppression (values stay near 1.0 longer).
    channels
        Total channels per (l,m) coefficient.
    basis_type
        Radial basis type. Supported values are ``"bessel"``, ``"gaussian"``,
        ``"bessel/fix"`` and ``"gaussian/fix"``; the ``/fix`` forms keep the
        frequencies or centres fixed during training.
    n_radial
        Number of radial basis functions.
    radial_mlp
        Hidden layer sizes for radial networks. An output layer of size
        `(max(l_schedule)+extra_node_l+1)*channels` will be automatically appended.
    edge_norm
        Channel RMSNorm on the descriptor's cutoff-vanishing branches: the
        radial network hidden layers, the environment-seed FiLM scale/shift
        logits, and the cross-focus competition scalars. A bool switches all
        three together; a list of three bools ``[radial, film, focus]``
        switches them individually. Disabled norms are identity
        pass-throughs. The post-SO(2) residual scaling follows the ``radial``
        entry: with it disabled the norm uses the unit floor
        ``sqrt(1 + variance)``, so small messages retain their cutoff
        envelope instead of receiving the standard ``1/sqrt(eps)``
        small-signal gain.
    density_floor
        Floor ``f`` of every neighborhood normalization in units of the mean
        envelope mass of the training neighborhoods, or ``None`` for the
        absolute defaults (``f = 1/4`` and an attention null mass of about
        one). The neighborhood sums of the initial embedding are scaled by
        ``(m + f)^(-1/2)``, with ``m`` the sum of the squared cutoff envelopes
        of the atom's neighbors, and the attention denominators start with the
        null mass ``f``. :meth:`compute_input_stats` measures the mean mass
        ``m_bar`` at every block cutoff, so a block reads ``f = density_floor *
        m_bar``. A floor of the order of the training mass keeps a sparse
        neighborhood a small perturbation of the isolated atom, where a small
        floor hands a lone neighbor the weight of several bulk neighbors.
    use_env_seed
        If True, seed the initial node state with local-environment information:
        apply environment matrix FiLM conditioning on l=0 features using 4D
        `[s, s*r_hat]` representation, and enable the non-scalar geometric
        initial embedding when `max(l_schedule) + extra_node_l > 0`. If False, the initial state
        contains only atom-local scalar features before message passing.
        Native spin requires True to retain neighbor spin correlations. FiLM
        deltas are normalized and scaled with learnable strengths initialized
        to small values. Internal dimensions are derived from `channels`:
        `embed_dim=min(channels, 128)`,
        `axis_dim=min(4 if embed_dim < 64 else 8, embed_dim-1)`,
        `type_dim=clamp(channels//4, 8, 32)`,
        `rbf_out_dim=max(32, embed_dim-2*type_dim)`,
        `hidden_dim=min(256, max(2*embed_dim, rbf_out_dim+2*type_dim))`.
    random_gamma
        If True, apply a random roll about the edge-aligned local ``+Z`` axis
        before building the Wigner-D blocks. The roll is sampled independently
        per edge and per forward call.
    edge_cartesian
        If True, every block whose message-passing degree is ``1`` or ``2``
        replaces its per-edge SO(2) rotation-frame tensor product with the
        equivalent global-frame Cartesian rank-2 tensor product, removing the two
        per-edge Wigner-D rotations. Blocks with degree ``0`` or ``>= 3`` keep
        the SO(2) path. When every block takes the Cartesian path the full
        Wigner-D construction is skipped automatically, and the geometric initial
        embedding falls back to the zonal coupling.
    node_cartesian
        Per-node global-frame Cartesian rank-2 tensor product on the aggregated
        message, applied in every block whose message-passing degree is ``1`` or
        ``2``. Configured by a ``"<mode>:<layers>"`` string where ``mode`` is
        ``"default"`` (one-sided product) or ``"parity"`` (symmetrized product)
        and ``layers`` is the stack depth; a bare integer ``N`` is shorthand for
        ``"default:N"``, and ``"none"`` disables it. Orthogonal to
        ``edge_cartesian``: either, both, or neither may be set. Unlike
        ``edge_cartesian`` it does not affect the Wigner-D construction, since the
        per-edge message path is left unchanged.
    lmax
        Maximum degree, only used when `l_schedule` is None.
    l_schedule
        Degree of each block, e.g. [3, 3, 2] or [1, 2]. If set, lmax and
        n_blocks will be ignored. The node features, the radial features and
        the edge rotations cover the largest degree of the schedule; a block of
        lower degree updates the coefficients up to its own degree, and the
        higher coefficients pass on unchanged to the blocks and the read-out
        that read them. A decreasing schedule narrows the features towards the
        read-out; an increasing one lets cheap early blocks lead to a full last
        block. An increasing schedule requires the descriptor-level attention
        residuals to be off.
    mmax
        Maximum SO(2) order (|m|), only used when `m_schedule` is None.
        If None, defaults to the per-block `lmax` (i.e. `m_schedule = l_schedule`).
    kmax
        Maximum Wigner-D frame order (|k|) used by SO(3) grid nets. The frame set
        is built as ``[0, -1, 1, ..., -kmax, kmax]``. ``kmax=0`` recovers the
        S2-like k=0 slice, while ``kmax=1`` is the default low-cost setting that
        opens odd/antisymmetric coupling paths.
    m_schedule
        Schedule of mmax per block, e.g. [2, 2, 1, 0]. Must satisfy
        `m_schedule[i] <= l_schedule[i]` for every block. A non-increasing schedule is
        recommended but not required. If set, `mmax` will be ignored.
    extra_node_l
        Extra node representation degree above each message-passing degree.
        The node degree of block `i` is `l_schedule[i] + extra_node_l`, while
        SO(2) message passing still uses `l_schedule[i]`.
    n_blocks
        Number of blocks (only used when `l_schedule` is None). ``0`` disables
        the interaction blocks and builds the zero-block descriptor: type
        embedding, optional env FiLM and geometric initial embedding, then the
        final SO(3) read-out. The backbone degree is taken from `lmax`
        (plus `extra_node_l`). Geometry then enters only through the GIE, which
        is active when `use_env_seed=True` and `lmax + extra_node_l > 0`.
    so2_norm
        If True, apply intermediate ReducedEquivariantRMSNorm between SO(2) mixing layers.
        When False (default), no normalization is applied between layers.
    mixing_layers
        Number of learnable mixing layers in the per-edge message core of each
        block (legacy alias: ``so2_layers``). An integer applies to every block;
        a list gives the count of each block, so that cheap early blocks can
        lead to a full last block (e.g. ``[1, 3]``). ``0`` applies only the
        edge-condition modulation: the rotation-free per-degree radial scaling on
        the SO(2) path, or a single ``x @ T_e`` when ``edge_cartesian`` applies.
        The per-node ``node_cartesian`` stack carries its own independent depth.
    so2_attn_res
        SO(2)-internal depth-wise attention residual mode inside each interaction
        block. Must be one of ``"none"``, ``"independent"``, or ``"dependent"``.
    radial_so2_mode
        Dynamic radial degree mixer mode inside SO(2) convolution. ``"none"``
        applies elementwise radial modulation, ``"degree"`` uses a
        channel-shared edge-conditioned cross-degree kernel, and
        ``"degree_channel"`` uses a per-channel cross-degree kernel. Has no
        effect on blocks taking the Cartesian path (``edge_cartesian`` with
        degree 1 or 2), where the dynamic radial degree mixer is bypassed.
    radial_so2_rank
        Low-rank channel factorization rank for
        ``radial_so2_mode="degree_channel"``. ``0`` uses the full
        per-channel dynamic degree kernel.
    n_focus
        Number of parallel focus streams used only inside the SO(2) convolution.
        Node-level backbone tensors still keep a singleton focus axis.
    focus_dim
        Hidden width per focus stream inside the SO(2) convolution.
        ``focus_dim=0`` means using ``channels``.
    n_atten_head
        Number of attention heads when aggregating messages in SO(2) convolution.
        0 applies a plain envelope-weighted scatter-sum; >0 enables
        envelope-gated grouped softmax attention with output-side head gate.
        Attention uses ``w**2 * exp(logit)`` in the numerator and
        ``zeta + sum(w**2 * exp(logit))`` in the denominator.
    atten_f_mix
        If True, merge all SO(2) focus streams into one attention stream after
        rotate-back. Attention heads split ``n_focus * focus_dim`` instead of
        each focus stream independently.
    atten_v_proj
        If True, apply an explicit degree-aware value projection inside SO(2)
        attention.
    atten_o_proj
        If True, apply an explicit degree-aware output projection inside SO(2)
        attention.
    ffn_neurons
        Hidden width for block FFNs and the final scalar output FFN.
        If ``>0``, both paths use this width.
        If ``=0``, each path resolves its own width from ``channels`` and its
        effective GLU setting: ``4 * channels`` without GLU, ``(8 / 3) * channels``
        with GLU, then round up to a multiple of 32. One width applies to every
        block and every FFN subblock, independently of the per-block depth set
        by ``ffn_blocks``.
    grid_mlp
        Either one boolean applied to every grid path, or three booleans
        ``[node_wise, message_node, ffn]`` selecting the polynomial point-wise
        grid MLP operation per grid path. On any path whose ``grid_branch``
        entry is positive it is overridden by branch mixing, and it has no
        effect on the final ``l=0`` output head.
    grid_branch
        Either one non-negative integer applied to every grid path, or three
        integers ``[node_wise, message_node, ffn]`` setting the number of
        scalar-routed polynomial product branches per grid path. ``0`` disables
        branch mixing on that path; positive values select branch mixing and
        take precedence over ``grid_mlp``. Branch weights are computed from
        ``l=0`` scalar features only, while each branch is a quadratic product
        of channel-mixed grid fields. The ``node_wise`` and ``message_node``
        entries control the SO(2) convolution cross-grid paths, and the ``ffn``
        entry controls the block-internal FFN grid path.
    env_seed_embed_dim
        Internal width of the initial environment embedding. Zero resolves to
        the node width capped at 128. The FiLM output still has two channels per
        node channel when this edge embedding width is set independently.
    use_element_prior
        Add the zero-initialized projection of the standardized periodic-table
        descriptors of each type to the node and environment type embeddings. The projection
        starts at zero, so the initial model is unchanged; ``freeze`` folds
        the prior into the static type tables.
    ffn_blocks
        Number of FFN subblocks per interaction block. Either one integer
        applied to every block or one integer per block, e.g. ``[1, 1, 2, 2]``
        with ``l_schedule=[2, 3, 4, 4]`` to deepen the higher-degree blocks.
        Every resolved entry must be at least one. Independent of
        ``ffn_neurons``, which sets the hidden width of every subblock.
    sandwich_norm
        Pre/post-norm switches for [SO(2), FFN] residual branches in order:
        [so2_pre, so2_post, ffn_pre, ffn_post], shared across all blocks.
    mlp_bias
        Whether to use bias in equivariant layers. When False, removes bias from:
        - SO3Linear: l=0 bias
        - SO2Linear: l=0 bias
        - GatedActivation: gate linear bias
        - DepthAttnRes: input-dependent query projection
        - EnvironmentInitialEmbedding:
          rbf_proj_layer1/2 and g_layer1/2
        Attention logit and output-gate parameters in SO(2) convolution are
        always bias-free.
    layer_scale
        If True, apply learnable LayerScale (init 1e-3) on residual branches:
        - SO(2) branch: per-focus-channel scales `(n_focus, focus_dim)`
          on each SO(2) mixing layer.
        - FFN branch: per-channel scales `(channels,)` on each FFN subblock.
    full_attn_res
        Descriptor-level full attention residual mode over the unit history
        `[x0, so2_0, ffn_0_0, ffn_0_1, ..., so2_1, ffn_1_0, ffn_1_1, ...]`,
        where each FFN subblock contributes its own completed unit
        representation. `independent` uses learned query vectors, while
        `dependent` derives queries from the current SeZM state before the
        SO(2) unit, before each FFN unit, and before the final aggregation.
        Must be one of ``"none"``, ``"independent"``, or ``"dependent"``.
    block_attn_res
        Descriptor-level block attention residual mode over the block history
        `[x0, b1, b2, ...]`, where each `b_i` is the sum of all unit outputs
        inside one `SeZMInteractionBlock`. `independent` uses learned query
        vectors, while `dependent` derives queries from the current SeZM state
        before the SO(2) unit, before each FFN unit, and before the final block
        aggregation. Must be one of ``"none"``, ``"independent"``, or
        ``"dependent"``. Cannot be enabled together with `full_attn_res`.
    s2_activation
        Two booleans ``[so2_enabled, ffn_enabled]``.
        ``so2_enabled=True`` makes the SO(2) gated activation path use
        ``activation_function="silu"``.
        ``ffn_enabled=True`` makes the block-internal FFN path use
        ``activation_function="silu"`` and ``glu_activation=True``.
        S2-grid resolutions are resolved automatically per block. The
        tensor-product grid uses ``[2 * mmax + 4, ceil_even(3 * lmax + 2)]``
        in the SO(2) branch, and the FFN branch lifts it to a square
        ``[max(R_phi, R_theta), max(R_phi, R_theta)]`` grid. Lebedev branches
        use the smallest packaged rule with precision at least ``3 * lmax``.
        The final ``l=0`` output FFN is unchanged.
    ffn_so3_grid
        If True, use the SO(3) Wigner-D grid in the block-internal FFN. This
        option takes precedence over the FFN grid path and ignores
        ``s2_activation[1]``. The final ``l=0`` output FFN is unchanged.
    node_wise_s2
        If True, add an edge-local S2 product branch between source and
        destination node features inside the SO(2) convolution.
    node_wise_so3
        If True, use the corresponding edge-local SO(3) Wigner-D grid-net branch.
        The source side is the query and the destination side is the context.
    message_node_s2
        If True, add a post-aggregation S2 product branch between hidden messages
        and destination node features before the SO(2) output projection.
    message_node_so3
        If True, use the corresponding post-aggregation SO(3) Wigner-D grid-net
        branch. The message is the query and the node state is the context.
    so3_readout
        Read-out FFN mode for the final ``l=0`` descriptor. ``"none"`` applies a
        degree-0 scalar FFN to the ``l=0`` slice only; ``l>0`` coefficients are
        discarded before the read-out. ``"glu"`` and ``"mlp"`` apply a full
        equivariant FFN whose degree equals the node degree of the last
        interaction block, driven by the SO(3) Wigner-D grid, so ``l>0`` geometry
        is folded into ``l=0`` before the scalar is extracted. The value selects
        the quadratic grid product (``"glu"``) or the polynomial point-wise grid
        MLP (``"mlp"``). The Wigner-D frame order is ``readout_kmax``.
    readout_kmax
        Wigner-D frame order (|k|) of the SO(3) read-out grid, or ``None`` for
        the ``kmax`` of the blocks. A read-out of order 1 keeps the odd
        coupling paths of the SO(3) grid where the energy is extracted, while
        blocks of order 0 run on the cheaper S2-like slice.
    readout_layers
        Number of stacked equivariant residual read-out FFNs (default ``1``).
        Every layer is an ``x + FFN(x)`` residual block sharing the read-out
        degree; intermediate layers keep the full SO(3) tensor so high-degree
        geometry is folded into ``l=0`` repeatedly, and only the final layer
        slices the ``l=0`` channel from its residual sum. With ``so3_readout`` of
        ``"none"`` the stack is a degree-0 scalar residual MLP on the ``l=0``
        slice.
    readout_norm
        Whether the read-out reads the node features through an equivariant RMS
        normalization, the final normalization of a pre-norm network. Every
        block branch already reads its input normalized, but the residual
        stream itself is not, and the quadratic grid product of the read-out
        would square any growth of it where the geometry leaves the training
        data, such as the sparse neighborhood of an isolated pair.
    lebedev_quadrature
        Either one boolean applied to both S2 branches, or two booleans
        ``[so2_enabled, ffn_enabled]`` aligned with ``s2_activation``. If
        enabled for a branch, that branch uses packaged Lebedev quadrature
        instead of the tensor-product sphere grid in its S2 projector.
    activation_function
        Base activation function for helper MLPs, the SO(2) gated activation
        path, and the final ``l=0`` output FFN.
        It is overridden to ``"silu"`` only on paths whose ``s2_activation``
        switch is enabled.
    glu_activation
        Base GLU switch for FFN. The block-internal FFN path overrides it to
        ``True`` only when ``s2_activation[1]=True``. The final ``l=0`` output
        FFN always keeps this user-provided value.
    use_amp
        If True, use automatic mixed precision (AMP) with bfloat16 on CUDA
        during training. This can improve speed and reduce memory usage.
        Enabling this option is recommended on GPUs with native bfloat16 support.
        Disable it on GPUs without native bfloat16 support to avoid runtime
        errors or additional conversion overhead.
    exclude_types
        List of excluded type pairs.
    precision
        Precision for neural network parameters and computations. Geometry computations
        (edge distances, Wigner-D matrices, rotations, and enabled env seeds) always
        run in fp32+ to provide accurate geometric information for better convergence.
        Only the interaction blocks use this precision.
    eps
        Small epsilon for numerical stability in division and normalization.
    trainable
        Whether parameters are trainable.
    seed
        Random seed(s).
    type_map
        Type names.
    contact_clamp
        Fraction of each pair's data edge at and below which the separation the
        descriptor reads is frozen; ``None`` reads every separation unchanged.
        The bridging composition sets it beside its analytical potential (see
        :class:`~deepmd.dpmodel.utils.contact_clamp.ContactClamp`), and it needs
        a ``type_map`` of element symbols.
    contact_support
        Rank, counted from the smallest, of the distinct per-frame shortest
        separation of a pair that becomes its data edge (see
        :class:`~deepmd.dpmodel.utils.contact_clamp.ContactClamp`).
    add_chg_spin_ebd
        If True, add frame-level charge/spin condition embedding to scalar type
        features before edge features are built.
    default_chg_spin
        Default frame-level charge/spin condition `[charge, spin]`. This value is
        used when `add_chg_spin_ebd=True` and no explicit `charge_spin` tensor is
        provided at the descriptor or SeZM model boundary.
    moe
        Mixture of experts (MoE) of the feed-forward networks of the
        interaction blocks and of the read-out (see
        :class:`~deepmd.dpmodel.utils.expert_linear.ExpertWeights`), as
        ``{"n_experts": K, "element": ..., "mat_prob": p, "router":
        {...}}`` with the defaults of
        :func:`~deepmd.dpmodel.utils.expert_route.normalize_moe`. Every map of
        these networks computes the atom ``i`` with the weight
        ``W + V_task + U_element(i) + sum_k c_k A_k``: the shared weight, the
        increment of the task of the model, the increment of the element of
        the atom and ``K`` experts mixed by a router. The router reads the
        charge and spin multiplicity of the frame (with ``add_chg_spin_ebd``),
        the task and the element of the atom, and every network has
        coefficients of its own. The increments of the task and the task
        embedding of the router belong to the descriptor of a model, so that
        models sharing the networks are tasks of them. None builds plain
        networks.
    parity : bool, optional
        Preserve spatial inversion with natural parity ``(-1)**l`` for degree
        ``l``. The default is False. Native spin always enables parity.

    Notes
    -----
    SeZM does not use the traditional environment matrix (r, a_x, a_y, a_z).
    Instead, it uses radial basis functions and spherical harmonics directly.
    The mean/stddev statistics are kept for interface compatibility but are not
    actively used in the forward pass.
    """

    _ENV_DIM: int = 1  # Use se_r style (radial only) for EnvMatStatSe compatibility
    LATEST_VERSION: float = 1.5

    def __init__(
        self,
        ntypes: int,
        sel: list[int] | int,
        rcut: float | list[float] = 6.0,
        env_exp: int | list[int] | None = None,
        channels: int = 64,
        basis_type: str = "bessel",
        n_radial: int = 16,
        radial_mlp: list[int] | None = None,
        edge_norm: bool | list[bool] = True,
        density_floor: float | None = None,
        use_env_seed: bool = True,
        random_gamma: bool = True,
        edge_cartesian: bool = False,
        node_cartesian: str | int = "none",
        lmax: int = 3,
        l_schedule: list[int] | None = None,
        mmax: int | None = 1,
        kmax: int = 1,
        m_schedule: list[int] | None = None,
        extra_node_l: int = 0,
        n_blocks: int = 3,
        so2_norm: bool = False,
        mixing_layers: int | list[int] = 4,
        so2_layers: int | None = None,
        so2_attn_res: str = "none",
        radial_so2_mode: str = "degree_channel",
        radial_so2_rank: int = 1,
        n_focus: int = 1,
        focus_dim: int = 0,
        n_atten_head: int = 1,
        atten_f_mix: bool = False,
        atten_v_proj: bool = False,
        atten_o_proj: bool = False,
        ffn_neurons: int = 0,
        grid_mlp: bool | list[bool] = False,
        grid_branch: int | list[int] = 0,
        use_element_prior: bool = False,
        env_seed_embed_dim: int = 0,
        ffn_blocks: int | list[int] = 1,
        sandwich_norm: list[bool] | None = None,
        mlp_bias: bool = False,
        layer_scale: bool = False,
        full_attn_res: str = "none",
        block_attn_res: str = "none",
        s2_activation: list[bool] | None = None,
        ffn_so3_grid: bool = False,
        node_wise_s2: bool = False,
        node_wise_so3: bool = False,
        message_node_s2: bool = False,
        message_node_so3: bool = False,
        so3_readout: str = "none",
        readout_kmax: int | None = None,
        readout_layers: int = 1,
        readout_norm: bool = False,
        lebedev_quadrature: bool | list[bool] | None = True,
        activation_function: str = "silu",
        glu_activation: bool = True,
        use_amp: bool = True,
        exclude_types: list[tuple[int, int]] | None = None,
        precision: str = "float32",
        eps: float = 1e-7,
        trainable: bool = True,
        seed: int | list[int] | None = None,
        type_map: list[str] | None = None,
        contact_clamp: float | None = None,
        contact_support: int = DEFAULT_SUPPORT,
        add_chg_spin_ebd: bool = False,
        default_chg_spin: list[float] | None = None,
        use_spin: list[bool] | None = None,
        spin_mode: str = "orbit",
        parity: bool = False,
        moe: dict[str, Any] | None = None,
    ) -> None:
        self.version = float(self.LATEST_VERSION)
        self._graph_lower_disabled = False
        if env_exp is None:
            env_exp = [7, 5]
        if isinstance(env_exp, int):
            self.env_exp = env_exp
            edge_env_exp = env_exp
        else:
            if len(env_exp) != 2:
                raise ValueError(
                    "`env_exp` must be an integer or a list of two integers: "
                    "[rbf_env_exp, edge_env_exp]"
                )
            self.env_exp = [int(x) for x in env_exp]
            edge_env_exp = self.env_exp[1]
        self.eps = float(eps)
        # Ratio of the neighborhood-normalization floor to the measured mean
        # envelope mass of the training data (``_density_floor``).
        if density_floor is not None and not 0.0 < density_floor < math.inf:
            raise ValueError(
                f"`density_floor` must be positive and finite, got {density_floor}"
            )
        self.density_floor = None if density_floor is None else float(density_floor)

        if isinstance(sel, int):
            sel = [sel]
        self.ntypes = int(ntypes)
        self.sel = [int(x) for x in sel]
        self.type_map = type_map
        self.nnei = int(sum(self.sel))
        self.ndescrpt = int(self.nnei * self._ENV_DIM)

        self.channels = int(channels)
        self.n_focus = int(n_focus)
        if self.n_focus < 1:
            raise ValueError("`n_focus` must be >= 1")
        self.focus_dim = int(focus_dim)
        if self.focus_dim < 0:
            raise ValueError("`focus_dim` must be >= 0")
        self.basis_type = str(basis_type).lower()
        self.n_radial = int(n_radial)
        if radial_mlp is None:
            radial_mlp = [0]
        self.radial_mlp = [self.channels if x == 0 else int(x) for x in radial_mlp]
        if isinstance(edge_norm, bool):
            self.radial_norm = edge_norm
            self.film_norm = edge_norm
            self.focus_norm = edge_norm
        elif (
            isinstance(edge_norm, (list, tuple))
            and len(edge_norm) == 3
            and all(isinstance(v, bool) for v in edge_norm)
        ):
            self.radial_norm = bool(edge_norm[0])
            self.film_norm = bool(edge_norm[1])
            self.focus_norm = bool(edge_norm[2])
        else:
            raise ValueError(
                "edge_norm must be a bool or a list[bool] of length 3: [radial, film, focus]"
            )
        if sandwich_norm is None:
            sandwich_norm = [False, True, True, False]
        if not isinstance(sandwich_norm, (list, tuple)) or len(sandwich_norm) != 4:
            raise ValueError(
                "sandwich_norm must be a list[bool] of length 4: [so2_pre, so2_post, ffn_pre, ffn_post]"
            )
        self.sandwich_norm = [bool(x) for x in sandwich_norm]
        self.so2_pre_norm = self.sandwich_norm[0]
        self.so2_post_norm = self.sandwich_norm[1]
        self.ffn_pre_norm = self.sandwich_norm[2]
        self.ffn_post_norm = self.sandwich_norm[3]
        if s2_activation is None:
            s2_activation = [False, True]
        if not isinstance(s2_activation, list) or len(s2_activation) != 2:
            raise ValueError(
                "`s2_activation` must be a list[bool] of length 2: [so2_activation, ffn_activation]"
            )
        if any(not isinstance(flag, bool) for flag in s2_activation):
            raise ValueError(
                "`s2_activation` must be a list[bool] of length 2: [so2_activation, ffn_activation]"
            )
        self.s2_activation = list(s2_activation)
        self.ffn_so3_grid = bool(ffn_so3_grid)
        self.node_wise_s2 = bool(node_wise_s2)
        self.node_wise_so3 = bool(node_wise_so3)
        self.message_node_s2 = bool(message_node_s2)
        self.message_node_so3 = bool(message_node_so3)
        self.so3_readout = str(so3_readout).lower()
        if self.so3_readout not in {"none", "glu", "mlp"}:
            raise ValueError("`so3_readout` must be one of 'none', 'glu', or 'mlp'")
        self.readout_layers = int(readout_layers)
        self.use_readout_norm = bool(readout_norm)
        if self.readout_layers < 1:
            raise ValueError("`readout_layers` must be >= 1")
        if readout_kmax is not None and int(readout_kmax) < 0:
            raise ValueError(f"`readout_kmax` must be non-negative, got {readout_kmax}")
        self.readout_kmax = None if readout_kmax is None else int(readout_kmax)
        if lebedev_quadrature is None:
            lebedev_quadrature = [True, True]
        elif isinstance(lebedev_quadrature, bool):
            lebedev_quadrature = [lebedev_quadrature, lebedev_quadrature]
        if not isinstance(lebedev_quadrature, list) or len(lebedev_quadrature) != 2:
            raise ValueError(
                "`lebedev_quadrature` must be a bool or a list[bool] of length 2: [so2_quadrature, ffn_quadrature]"
            )
        if any(not isinstance(flag, bool) for flag in lebedev_quadrature):
            raise ValueError(
                "`lebedev_quadrature` must be a bool or a list[bool] of length 2: [so2_quadrature, ffn_quadrature]"
            )
        self.lebedev_quadrature = list(lebedev_quadrature)
        self.activation_function = str(activation_function)
        self.glu_activation = bool(glu_activation)

        # === Split effective activation config by branch ===
        self.so2_s2_activation = self.s2_activation[0]
        self.ffn_s2_activation = False if self.ffn_so3_grid else self.s2_activation[1]
        self.so2_lebedev_quadrature = self.lebedev_quadrature[0]
        self.ffn_lebedev_quadrature = self.lebedev_quadrature[1]
        self.so2_activation_function = (
            "silu" if self.so2_s2_activation else self.activation_function
        )
        self.ffn_activation_function = (
            "silu" if self.ffn_s2_activation else self.activation_function
        )
        self.ffn_glu_activation = (
            True
            if (self.ffn_s2_activation or self.ffn_so3_grid)
            else self.glu_activation
        )
        self.out_activation_function = self.activation_function
        self.out_glu_activation = self.glu_activation
        self.precision = np.dtype(PRECISION_DICT[str(precision).lower()]).name
        self.compute_precision = str(
            np.dtype(get_promoted_dtype(PRECISION_DICT[self.precision])).name
        )
        self.mlp_bias = bool(mlp_bias)
        self.layer_scale = bool(layer_scale)
        self.use_amp = bool(use_amp)
        self.trainable = bool(trainable)
        self.seed = seed
        self.random_gamma = bool(random_gamma)
        self.edge_cartesian = bool(edge_cartesian)
        self.node_cartesian = str(node_cartesian)
        self.add_chg_spin_ebd = bool(add_chg_spin_ebd)
        self.default_chg_spin = (
            None
            if default_chg_spin is None
            else validate_charge_state(default_chg_spin)
        )

        # === Mixture of experts of the feed-forward networks ===
        self._init_moe(moe, charge_spin=self.add_chg_spin_ebd)
        experts = self._expert_counts()

        # === Native per-atom spin embedding ===
        # Moments enter through time-even on-site and pair scalars. Per-type
        # ``use_spin`` flags enable the native spin embedding.
        self.use_spin = None if use_spin is None else [bool(x) for x in use_spin]
        self.parity = bool(parity) or self.use_spin is not None
        self.spin_mode = spin_mode
        if spin_mode not in {"exchange", "orbit"}:
            raise ValueError("`spin_mode` must be exchange or orbit")

        # === Contact clamp of a bridged descriptor ===
        # Below the data edge of a pair the separation every geometric read
        # sees is frozen, so the analytical potential of the bridging
        # composition alone carries the repulsion there.
        if contact_clamp is not None and type_map is None:
            raise ValueError(
                "A contact clamp starts every pair at its covalent bond length, "
                "so it needs a `type_map` of element symbols."
            )
        self.contact_clamp = (
            None
            if contact_clamp is None
            else ContactClamp(
                list(type_map), inner=contact_clamp, support=contact_support
            )
        )

        # === Env seed parameters ===
        self.use_env_seed = bool(use_env_seed)
        if self.use_spin is not None and not self.use_env_seed:
            raise ValueError(
                "Native spin requires use_env_seed=True for neighbor spin correlations."
            )
        if env_seed_embed_dim < 0:
            raise ValueError("env_seed_embed_dim must be non-negative")
        self.env_seed_embed_dim = int(env_seed_embed_dim) or min(self.channels, 128)
        self.env_seed_type_dim = min(32, max(8, self.env_seed_embed_dim // 4))
        axis_dim = 4 if self.env_seed_embed_dim < 64 else 8
        self.env_seed_axis_dim = min(axis_dim, max(1, self.env_seed_embed_dim - 1))
        rbf_out_dim = max(32, self.env_seed_embed_dim - 2 * self.env_seed_type_dim)
        g_in_dim = rbf_out_dim + 2 * self.env_seed_type_dim
        self.env_seed_hidden_dim = min(256, max(2 * self.env_seed_embed_dim, g_in_dim))

        # === Split deterministic seeds at the descriptor top-level ===
        seed_type_embedding = child_seed(self.seed, 0)
        seed_blocks = child_seed(self.seed, 1)
        seed_out = child_seed(self.seed, 2)
        seed_radial_embedding = child_seed(self.seed, 3)
        seed_env_seed = child_seed(self.seed, 4)
        seed_full_attn = child_seed(self.seed, 5)
        seed_block_attn = child_seed(self.seed, 6)
        seed_charge_spin = child_seed(self.seed, 7)
        seed_spin_embedding = child_seed(self.seed, 8)
        seed_router = child_seed(self.seed, 9)

        # === L/M schedules ===
        self._init_lm_schedules(lmax, n_blocks, l_schedule, mmax, m_schedule)
        if self.n_blocks == 0 and isinstance(rcut, (list, tuple)):
            raise ValueError("`rcut` must be a scalar for a zero-block descriptor")
        self.block_rcut = resolve_block_cutoffs(rcut, max(1, self.n_blocks))
        self.rcut = max(self.block_rcut)
        self._variable_cutoffs = min(self.block_rcut) != self.rcut
        if self.contact_clamp is not None:
            self.contact_clamp.check_cutoff(min(self.block_rcut))
        if self.density_floor is not None:
            # Mean envelope mass of the training neighborhoods at every block
            # cutoff, set by ``compute_input_stats``; one neighbor until then.
            self.envelope_mass = np.ones(
                len(self.block_rcut), dtype=PRECISION_DICT[self.precision]
            )
            # Number of atoms the measured mass averages; it weights the masses
            # of replicas merged by ``share_params``.
            self.envelope_count = 0.0
        self.kmax = int(kmax)
        if self.kmax < 0:
            raise ValueError("`kmax` must be non-negative")
        if self.kmax > self.lmax:
            raise ValueError("`kmax` must be <= `lmax`")
        self._init_node_l_schedules(extra_node_l)
        self.rad_sizes_per_block = [l + 1 for l in self.l_schedule]

        self.so2_norm = bool(so2_norm)
        # ``so2_layers`` is the legacy alias for ``mixing_layers``; when supplied
        # it takes precedence so existing configs keep working.
        mixing_layers = mixing_layers if so2_layers is None else so2_layers
        self.mixing_layers = (
            int(mixing_layers)
            if isinstance(mixing_layers, int)
            else [int(x) for x in mixing_layers]
        )
        self.mixing_schedule = (
            [self.mixing_layers] * self.n_blocks
            if isinstance(self.mixing_layers, int)
            else self.mixing_layers
        )
        if len(self.mixing_schedule) != self.n_blocks:
            raise ValueError(
                "`mixing_layers` must be an integer or hold one entry per block, "
                f"got {len(self.mixing_schedule)} entries for {self.n_blocks} blocks"
            )
        self.so2_attn_res_mode = str(so2_attn_res).lower()
        if self.so2_attn_res_mode not in ATTN_RES_MODES:
            raise ValueError(
                "`so2_attn_res` must be one of 'none', 'independent', or 'dependent'"
            )
        self.radial_so2_mode = str(radial_so2_mode).lower()
        if self.radial_so2_mode not in {"none", "degree", "degree_channel"}:
            raise ValueError(
                "`radial_so2_mode` must be one of 'none', 'degree', or 'degree_channel'"
            )
        self.radial_so2_rank = int(radial_so2_rank)
        if self.radial_so2_rank < 0:
            raise ValueError("`radial_so2_rank` must be non-negative")
        self.ffn_neurons = int(ffn_neurons)
        self.block_ffn_neurons = self._resolve_ffn_neurons(
            self.ffn_neurons,
            glu_activation=self.ffn_glu_activation,
        )
        self.out_ffn_neurons = self._resolve_ffn_neurons(
            self.ffn_neurons,
            glu_activation=self.out_glu_activation,
        )
        self.grid_mlp = self._broadcast_grid_setting(
            grid_mlp,
            name="grid_mlp",
            cast=bool,
        )
        self.grid_branch = self._broadcast_grid_setting(
            grid_branch,
            name="grid_branch",
            cast=int,
            non_negative=True,
        )
        (
            self.node_wise_grid_mlp,
            self.message_node_grid_mlp,
            self.ffn_grid_mlp,
        ) = self.grid_mlp
        (
            self.node_wise_grid_branch,
            self.message_node_grid_branch,
            self.ffn_grid_branch,
        ) = self.grid_branch
        self.use_element_prior = bool(use_element_prior)
        if self.use_element_prior:
            if not self.type_map:
                raise ValueError(
                    "`use_element_prior` reads the periodic table of the types, "
                    "so it needs a `type_map` of element symbols"
                )
            if len(self.type_map) != self.ntypes:
                raise ValueError(
                    "`use_element_prior` needs one element per type, but the "
                    f"`type_map` holds {len(self.type_map)} for {self.ntypes} types"
                )
        self.ffn_blocks = (
            int(ffn_blocks)
            if isinstance(ffn_blocks, int)
            else [int(depth) for depth in ffn_blocks]
        )
        self.ffn_block_schedule = self._resolve_ffn_blocks(self.ffn_blocks)
        self.full_attn_res_mode = str(full_attn_res).lower()
        if self.full_attn_res_mode not in ATTN_RES_MODES:
            raise ValueError(
                "`full_attn_res` must be one of 'none', 'independent', or 'dependent'"
            )
        self.block_attn_res_mode = str(block_attn_res).lower()
        if self.block_attn_res_mode not in ATTN_RES_MODES:
            raise ValueError(
                "`block_attn_res` must be one of 'none', 'independent', or 'dependent'"
            )
        self.use_full_attn_res = self.full_attn_res_mode != "none"
        self.use_block_attn_res = self.block_attn_res_mode != "none"
        if self.use_full_attn_res and self.use_block_attn_res:
            raise ValueError(
                "`full_attn_res` and `block_attn_res` cannot both be enabled"
            )
        if (self.use_full_attn_res or self.use_block_attn_res) and any(
            self.node_pass_dims[i] > self.node_ebed_dims[i]
            for i in range(self.n_blocks)
        ):
            raise ValueError(
                "An `l_schedule` whose degree rises after a block requires "
                "`full_attn_res` and `block_attn_res` to be 'none'; got "
                f"l_schedule={self.l_schedule}"
            )
        self.n_atten_head = int(n_atten_head)
        self.atten_f_mix = bool(atten_f_mix)
        self.use_atten_v_proj = bool(atten_v_proj)
        self.use_atten_o_proj = bool(atten_o_proj)
        so2_focus_dim = self.channels if self.focus_dim == 0 else self.focus_dim
        attn_focus_dim = (
            self.n_focus * so2_focus_dim if self.atten_f_mix else so2_focus_dim
        )
        if self.n_atten_head > 0 and attn_focus_dim % self.n_atten_head != 0:
            raise ValueError(
                "`n_atten_head` must divide the attention width "
                "(`focus_dim` or `n_focus * focus_dim` when `atten_f_mix=True`)"
            )

        # === Excluded type pairs ===
        self.reinit_exclude(exclude_types)

        # === Type embedding ===
        self.type_embedding = SeZMTypeEmbedding(
            ntypes=self.ntypes,
            embed_dim=self.channels,
            precision=self.compute_precision,  # force fp32+
            seed=seed_type_embedding,
            trainable=self.trainable,
            element_prior=self._make_element_prior(self.channels),
        )
        if self.add_chg_spin_ebd:
            self.charge_spin_embedding: ChargeSpinEmbedding | None = (
                ChargeSpinEmbedding(
                    embed_dim=self.channels,
                    activation_function=self.activation_function,
                    precision=self.compute_precision,
                    seed=seed_charge_spin,
                    trainable=self.trainable,
                )
            )
        else:
            self.charge_spin_embedding = None

        if self.use_spin is not None:
            self.spin_embedding: SpinEmbedding | None = SpinEmbedding(
                ntypes=self.ntypes,
                channels=self.channels,
                n_radial=self.n_radial,
                spin_mode=self.spin_mode,
                use_spin=self.use_spin,
                activation_function=self.activation_function,
                precision=self.compute_precision,  # force fp32+
                seed=seed_spin_embedding,
                trainable=self.trainable,
            )
        else:
            self.spin_embedding = None

        # === Env FiLM embedding (optional) ===
        if self.use_env_seed:
            self.env_seed_embedding: EnvironmentInitialEmbedding | None = (
                EnvironmentInitialEmbedding(
                    ntypes=self.ntypes,
                    n_radial=self.n_radial,
                    channels=self.channels,
                    embed_dim=self.env_seed_embed_dim,
                    axis_dim=self.env_seed_axis_dim,
                    type_dim=self.env_seed_type_dim,
                    hidden_dim=self.env_seed_hidden_dim,
                    mlp_bias=self.mlp_bias,
                    activation_function=self.activation_function,
                    eps=self.eps,
                    use_spin=self.use_spin,
                    precision=self.compute_precision,  # force fp32+
                    trainable=self.trainable,
                    seed=seed_env_seed,
                    element_prior=self._make_element_prior(self.env_seed_type_dim),
                )
            )
            # The FiLM logits derive from the env-seed matrix D = envᵀenv, which
            # vanishes at rcut; normalizing them shares the radial network's
            # cutoff-smoothness issue, so ``edge_norm=False`` also drops these
            # norms (identity pass-through) to keep the FiLM scale/shift smooth.
            if self.film_norm:
                self.film_scale_norm = ScalarRMSNorm(
                    channels=self.channels,
                    n_focus=1,
                    eps=self.eps,
                    precision=self.compute_precision,
                    trainable=self.trainable,
                )
                self.film_shift_norm = ScalarRMSNorm(
                    channels=self.channels,
                    n_focus=1,
                    eps=self.eps,
                    precision=self.compute_precision,
                    trainable=self.trainable,
                )
            else:
                self.film_scale_norm = None
                self.film_shift_norm = None
            film_strength_init = 0.01
            # Use 1D tensor (not scalar) for FSDP2 compatibility
            self.film_scale_strength_log = np.full(
                (1,),
                math.log(film_strength_init),
                dtype=PRECISION_DICT[self.compute_precision],
            )
            self.film_shift_strength_log = np.full(
                (1,),
                math.log(film_strength_init),
                dtype=PRECISION_DICT[self.compute_precision],
            )
        else:
            self.env_seed_embedding = None
            self.film_scale_norm = None
            self.film_shift_norm = None
            self.film_scale_strength_log = None
            self.film_shift_strength_log = None

        self.radial_basis = RadialBasis(
            rcut=self.rcut,
            basis_type=self.basis_type,
            n_radial=self.n_radial,
            precision=self.compute_precision,  # force fp32+
            exponent=0 if isinstance(self.env_exp, int) else self.env_exp[0],
        )

        # === Shared radial embedding: RBF -> per-l radial features ===
        # Output dimension follows the first node degree, directly usable by
        # GIE and truncated for each SO2Conv block.
        # radial_mlp specifies hidden layer sizes; input/output layers are prepended/appended.
        # Use fp32+ precision (same as RBF output) for numerical stability.
        radial_out_dim = (self.node_init_lmax + 1) * self.channels
        radial_mlp_layers = [self.n_radial, *self.radial_mlp, radial_out_dim]
        self.radial_embedding = RadialMLP(
            radial_mlp_layers,
            activation_function=self.activation_function,
            precision=self.compute_precision,  # force fp32+
            trainable=self.trainable,
            radial_norm=self.radial_norm,
            seed=seed_radial_embedding,
        )

        # === C^3 cutoff envelope for edge weight ===
        self.edge_envelope = C3CutoffEnvelope(rcut=self.rcut, exponent=edge_env_exp)

        # === Edge-aligned Wigner-D calculator ===
        # Cartesian blocks (degree 1 or 2) skip the SO(2) rotations, so the full
        # per-edge Wigner-D blocks are built only when a block keeps the SO(2)
        # path (tracked by ``_need_full_wigner``).
        block_edge_cartesian = [
            self.edge_cartesian and l_b in (1, 2) for l_b in self.l_schedule
        ]
        block_node_cartesian = [
            self.node_cartesian if l_b in (1, 2) else "none" for l_b in self.l_schedule
        ]
        self._need_full_wigner = not all(block_edge_cartesian)
        self.wigner_calc = WignerDCalculator(
            lmax=self.mp_init_lmax,
            eps=self.eps,
            precision=self.compute_precision,  # force fp32+
        )

        self.use_gie = self.use_env_seed and self.node_init_lmax > 0
        if self.use_gie:
            self.gie = GeometricInitialEmbedding(
                lmax=self.node_init_lmax,
                channels=self.channels,
                precision=self.compute_precision,  # force fp32+
            )
            if self.extra_node_l > 0:
                self.gie_zonal_wigner_calc: WignerDCalculator | None = (
                    WignerDCalculator(
                        lmax=self.node_init_lmax,
                        eps=self.eps,
                        precision=self.compute_precision,
                    )
                )
            else:
                self.gie_zonal_wigner_calc = None
        else:
            self.gie = None
            self.gie_zonal_wigner_calc = None

        blocks: list[SeZMInteractionBlock] = []
        for block_idx, (l_b, node_l_b, m_b) in enumerate(
            zip(
                self.l_schedule,
                self.node_l_schedule,
                self.m_schedule,
                strict=True,
            )
        ):
            k_b = min(self.kmax, l_b)
            blocks.append(
                SeZMInteractionBlock(
                    parity=self.parity,
                    lmax=l_b,
                    node_lmax=node_l_b,
                    mmax=m_b,
                    channels=self.channels,
                    n_focus=self.n_focus,
                    focus_dim=self.focus_dim,
                    focus_norm=self.focus_norm,
                    so2_norm=self.so2_norm,
                    mixing_layers=self.mixing_schedule[block_idx],
                    so2_attn_res=self.so2_attn_res_mode,
                    radial_so2_mode=self.radial_so2_mode,
                    radial_so2_rank=self.radial_so2_rank,
                    edge_cartesian=block_edge_cartesian[block_idx],
                    node_cartesian=block_node_cartesian[block_idx],
                    ffn_neurons=self.block_ffn_neurons,
                    node_wise_grid_mlp=self.node_wise_grid_mlp,
                    node_wise_grid_branch=self.node_wise_grid_branch,
                    message_node_grid_mlp=self.message_node_grid_mlp,
                    message_node_grid_branch=self.message_node_grid_branch,
                    ffn_grid_mlp=self.ffn_grid_mlp,
                    ffn_grid_branch=self.ffn_grid_branch,
                    ffn_blocks=self.ffn_block_schedule[block_idx],
                    layer_scale=self.layer_scale,
                    full_attn_res=self.full_attn_res_mode,
                    block_attn_res=self.block_attn_res_mode,
                    so2_s2_activation=self.so2_s2_activation,
                    node_wise_s2=self.node_wise_s2,
                    node_wise_so3=self.node_wise_so3,
                    message_node_s2=self.message_node_s2,
                    message_node_so3=self.message_node_so3,
                    ffn_s2_activation=self.ffn_s2_activation,
                    ffn_so3_grid=self.ffn_so3_grid,
                    kmax=k_b,
                    so2_lebedev_quadrature=self.so2_lebedev_quadrature,
                    ffn_lebedev_quadrature=self.ffn_lebedev_quadrature,
                    n_atten_head=self.n_atten_head,
                    atten_null_mass=self._initial_null_mass(block_idx),
                    atten_f_mix=self.atten_f_mix,
                    atten_v_proj=self.use_atten_v_proj,
                    atten_o_proj=self.use_atten_o_proj,
                    so2_pre_norm=self.so2_pre_norm,
                    so2_post_norm=self.so2_post_norm,
                    so2_post_norm_eps=1.0e-5 if self.radial_norm else 1.0,
                    so2_activation_function=self.so2_activation_function,
                    ffn_pre_norm=self.ffn_pre_norm,
                    ffn_post_norm=self.ffn_post_norm,
                    ffn_activation_function=self.ffn_activation_function,
                    ffn_glu_activation=self.ffn_glu_activation,
                    mlp_bias=self.mlp_bias,
                    eps=self.eps,
                    precision=self.precision,
                    experts=experts,
                    seed=child_seed(seed_blocks, block_idx),
                    trainable=self.trainable,
                )
            )
        self.blocks = blocks
        # The first block of the largest degree builds the packed Wigner runs
        # that the initial embedding of an accelerated backend reads at that
        # degree.
        self._widest_block_index = (
            self.l_schedule.index(self.lmax) if self.l_schedule else 0
        )

        # Accelerated backends may replace the distance-to-radial chain and the
        # packed Wigner-D construction. The array-API reference leaves these
        # hooks unbound and always retains the dense Wigner matrices.
        self._cuda_radial_fn = None
        self._cuda_wigner_fn = None
        self._wigner_free_conv = False

        # === Optional descriptor-level attention residuals ===
        self.final_block_attn_res = None
        if self.use_full_attn_res:
            self.final_full_attn_res: DepthAttnRes | None = DepthAttnRes(
                channels=self.channels,
                input_dependent=self.full_attn_res_mode == "dependent",
                eps=self.eps,
                bias=self.mlp_bias,
                precision=self.compute_precision,
                trainable=self.trainable,
                seed=child_seed(seed_full_attn, 2000),
            )
        else:
            self.final_full_attn_res = None
        if self.use_block_attn_res:
            self.final_block_attn_res: DepthAttnRes | None = DepthAttnRes(
                channels=self.channels,
                input_dependent=self.block_attn_res_mode == "dependent",
                eps=self.eps,
                bias=self.mlp_bias,
                precision=self.compute_precision,
                trainable=self.trainable,
                seed=child_seed(seed_block_attn, 2000),
            )

        # === Final FFN stack for l=0 output mixing ===
        # ``readout_layers`` residual blocks run in sequence (see
        # ``_apply_readout``): ``readout_pre_layers`` keep the full SO(3) tensor
        # and only the final ``output_ffn`` slices l=0. The final layer keeps the
        # ``output_ffn`` name and ``seed_out`` so a single-layer read-out matches
        # the single-module checkpoint layout.
        readout_lmax = self.node_readout_lmax
        readout_ffn_kwargs = {
            "lmax": 0 if self.so3_readout == "none" else readout_lmax,
            "channels": self.channels,
            "hidden_channels": self.out_ffn_neurons,
            "kmax": min(
                self.kmax if self.readout_kmax is None else self.readout_kmax,
                readout_lmax,
            ),
            "grid_mlp": self.so3_readout == "mlp",
            "grid_branch": 0,
            "precision": self.compute_precision,
            "s2_activation": False,
            "ffn_so3_grid": self.so3_readout != "none",
            "activation_function": self.out_activation_function,
            "glu_activation": self.out_glu_activation,
            "mlp_bias": self.mlp_bias,
            "experts": experts,
            "trainable": self.trainable,
        }
        # Intermediate tensors preserve natural parity. The final quadratic
        # Haar scalar pairs equal degrees and is intrinsically inversion-even,
        # so its fused evaluation needs no full-tensor parity projection.
        self.readout_pre_layers = [
            EquivariantFFN(
                **readout_ffn_kwargs,
                parity=self.parity,
                seed=child_seed(seed_out, layer_index),
            )
            for layer_index in range(self.readout_layers - 1)
        ]
        self.output_ffn = EquivariantFFN(**readout_ffn_kwargs, seed=seed_out)
        self.readout_norm = (
            EquivariantRMSNorm(
                lmax=readout_ffn_kwargs["lmax"],
                channels=self.channels,
                eps=1e-5,
                precision=self.compute_precision,
                trainable=self.trainable,
            )
            if self.use_readout_norm
            else None
        )

        # === Task increments and router of the MoE ===
        # Replicas sharing the networks keep their own task (see
        # :meth:`share_params`).
        self._init_task_and_router(
            chg_spin_dim=self.channels if self.add_chg_spin_ebd else 0,
            precision=self.compute_precision,
            seed=seed_router,
            trainable=self.trainable,
        )

        # === Statistics buffers (interface compatibility) ===
        self.stats: dict[str, Any] | None = None
        self.mean = np.zeros(0, dtype=PRECISION_DICT[self.precision])
        self.stddev = np.ones(0, dtype=PRECISION_DICT[self.precision])

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        comm_dict: dict[str, Array] | None = None,
        fparam: Array | None = None,
        force_embedding: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
    ]:
        """
        Compute the descriptor.

        Parameters
        ----------
        coord_ext
            Extended coordinates of atoms with shape (nf, nall*3) or (nf, nall, 3) in Å.
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor list with shape (nf, nloc, nnei).
        mapping
            Extended-to-local mapping with shape (nf, nall), or None.
        comm_dict
            Communication dictionary for parallel inference. The dense
            (nlist) lower does not implement multi-rank exchange; a non-None
            value raises ``NotImplementedError`` here, before the graph
            build.
        fparam
            Frame parameters with shape (nf, nfp). Not used by SeZM, kept for
            interface compatibility.
        force_embedding
            Optional precomputed equivariant force embedding with shape
            ``(nf * nloc, D, 1, channels)``, where
            ``D = (node_init_lmax + 1) ** 2``. This tensor is added to the
            initial SO(3) backbone state before the interaction blocks.
        charge_spin
            Frame-level charge and spin conditions with shape (nf, 2).

        Returns
        -------
        descriptor
            Descriptor with shape (nf, nloc, channels). Only l=0 is returned.
        rot_mat
            None (not used).
        g2
            None (not used).
        h2
            None (not used).
        sw
            None (not used).

        Raises
        ------
        NotImplementedError
            When ``comm_dict`` is provided.
        """
        xp = array_api_compat.array_namespace(coord_ext, atype_ext)
        device = array_api_compat.device(coord_ext)
        if coord_ext.ndim == 2:
            coord_ext = xp.reshape(coord_ext, (coord_ext.shape[0], -1, 3))
        elif coord_ext.ndim != 3:
            raise ValueError("coord_ext must have shape (nf, nall*3) or (nf, nall, 3)")

        # === Dense-nlist adapter over the graph-native core ===
        # ``graph_from_dense_quartet`` enumerates edges row-major over
        # (frame, center, slot) -- the exact accumulation order of the old
        # padded builder -- so the destination scatters reassociate identically
        # and existing parity tolerances hold. The dense body is no longer a
        # second copy of the edge math: ``call`` and ``call_graph`` share the
        # one graph-native owner via ``_run_graph``.
        nf, nloc, _ = nlist.shape
        # Geometry enters in compute precision, as the old dense Step 1 did:
        # edge vectors must be SUBTRACTED in compute precision (inside the
        # converter), not computed in fp64 and cast after -- the two round
        # differently for fp32 models.
        coord_ext = xp.astype(coord_ext, get_xp_precision(xp, self.compute_precision))
        charge_spin = self._canonicalize_charge_spin(
            charge_spin,
            nf=nf,
            ref=coord_ext,
        )
        # The dense (nlist) lower has no comm implementation of its own and
        # never will: it is the one owner of that rejection, so it raises
        # here, before the graph build, instead of forwarding ``comm_dict``
        # into the shared trunk (which now threads comm through to the
        # graph-native leaf for the graph route).
        if comm_dict is not None:
            raise NotImplementedError(
                "the DPA4 dense (nlist) lower does not implement comm_dict "
                "multi-rank exchange; freeze with the graph lower for "
                "multi-rank inference"
            )
        # ``_graph_from_padded_nlist`` owns the dense-topology contract: the
        # pt-mirroring ``src_ok`` sanitization (out-of-range / broken-mapping
        # sources masked) and, via ``graph_from_dense_quartet``, the
        # ``mapping is None`` identity case (neighbor indices already local).
        graph, atype_flat = _graph_from_padded_nlist(
            coord_ext, atype_ext, nlist, mapping
        )
        x_scalar, _ = self._run_graph(
            graph,
            atype_flat,
            n_out_nodes=nf * nloc,
            force_embedding=force_embedding,
            charge_spin=charge_spin,
            spin=spin,
        )
        # ``_run_graph`` returns (nf*nloc, 1, 1, channels) already in
        # global precision; flatten the SO(3) singleton axes to (nf, nloc, C).
        descriptor = xp.reshape(x_scalar, (nf, nloc, self.channels))
        return descriptor, None, None, None, None

    def get_l1_channels(self) -> int:
        """Number of Cartesian vector channels on each output node."""
        return self.channels if self.node_readout_lmax >= 1 else 0

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: dict[str, Array] | None = None,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        condition: ExpertCondition | None = None,
        return_l1: bool = False,
    ) -> GraphFeatures:
        """Graph-native descriptor forward on the flat node axis.

        Parameters
        ----------
        graph
            Neighbor graph for the local atoms (ghost-free). ``edge_vec`` is
            the geometry/autograd leaf; ``edge_mask`` flags valid edges.
        atype
            Flat node types with shape (N,).
        type_embedding
            Accepted for graph-seam interface stability and ignored: DPA4
            embeds types internally (``SeZMTypeEmbedding``) from ``atype``.
        comm_dict
            Border-exchange tensors for parallel inference, threaded down to
            the interaction blocks. The dpmodel backend implements no
            cross-rank exchange on any lower path: a block that actually
            needs it raises from the ``exchange_ghost_features`` leaf (see
            ``_run_graph``), not here.
        spin
            Per-node spin vectors with shape (N, 3) on the flat node axis, or
            None. Consumed by ``spin_embedding`` (l=0 magnitude into the type
            embedding, l=1 into the backbone and per-edge source features).
            Ghost-free graphs need only per-local-atom spin.
        charge_spin
            Frame-level charge/spin conditioning with shape ``(nf, 2)`` (or a
            shape ``_canonicalize_charge_spin`` can broadcast to it), or
            ``None``. This is the SAME per-descriptor canonicalization the
            dense ``call`` adapter applies (default-fill from
            ``default_chg_spin`` when configured, shape validation,
            broadcast to ``nf``). The graph route applies this normalization
            in ``call_graph``. ``nf`` is recovered from
            ``graph.n_node.shape[0]`` (a static shape, safe under
            ``torch.export``); each frame's node block must therefore hold
            exactly ``N // nf`` nodes, which single-rank carry-all graphs
            built from a rectangular ``(nf, nloc)`` input always satisfy.
        condition
            Conditions of the frames of the nodes, which an MoE descriptor
            reads (see :meth:`has_experts`); required with a router and
            unused without MoE.
        return_l1
            Include the Cartesian degree-one channels of the final node state.

        Returns
        -------
        GraphFeatures
            Invariant node features, optional site energies and requested
            Cartesian vectors. The fitting rotation matrix is absent.

        Raises
        ------
        NotImplementedError
            When ``comm_dict`` is provided and a block needs the cross-rank
            exchange (raised by the per-block leaf).
        """
        n_nodes = atype.shape[0]
        nf = graph.n_node.shape[0]
        charge_spin = self._canonicalize_charge_spin(
            charge_spin,
            nf=nf,
            ref=graph.edge_vec,
        )
        x_scalar, latent = self._run_graph(
            graph,
            atype,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            condition=condition,
        )
        xp = array_api_compat.array_namespace(x_scalar)
        x_scalar = xp.reshape(x_scalar, (n_nodes, self.get_dim_out()))
        vectors = None
        if return_l1:
            if not self.get_l1_channels():
                raise ValueError("The final node state has no degree-one channels")
            # Real harmonics in m order represent (-y, -z, x) / sqrt(4 pi / 3).
            block = latent[:, 1:4, 0, :]
            vectors = math.sqrt(4 * math.pi / 3) * xp.stack(
                [block[:, 2], -block[:, 0], -block[:, 1]], axis=1
            )
        return GraphFeatures(x_scalar, l1=vectors)

    def _run_graph(
        self,
        graph: NeighborGraph,
        atype_flat: Array,
        *,
        n_out_nodes: int | None = None,
        force_embedding: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: dict[str, Array] | None = None,
        condition: ExpertCondition | None = None,
    ) -> tuple[Array, Array]:
        """Graph-native descriptor forward shared by both descriptor entries.

        Both public entries -- the dense-nlist ``call`` adapter and the
        graph-native ``call_graph`` -- funnel through here, so the descriptor's
        graph-level pre-math work (its own ``exclude_types`` masking and
        ``comm_dict`` threading) lives in exactly one place instead of being
        duplicated per entry, then runs the edge-native core.

        The exclusion applied here is the DESCRIPTOR's own ``exclude_types``
        (via ``self.emask``), masked once onto the graph's ``edge_mask``; the
        edge-cache core below has no exclusion parameter and never re-applies
        it. This is a DIFFERENT knob from the MODEL-level ``pair_exclude_types``,
        which is a graph-BUILD transform already folded into the incoming
        graph/nlist (``make_model._call_common_graph`` / the NeighborList
        builders / C++ ``applyPairExclusion``) and is never re-applied here.

        ``comm_dict`` is threaded unchanged to the interaction blocks; the
        dpmodel backend implements no cross-rank exchange, so a block that
        actually needs it raises from its per-block ``exchange_ghost_features``
        leaf (pt_expt overrides that leaf with a real ``border_op``). The dense
        ``call`` adapter rejects ``comm_dict`` before it ever reaches here.

        Parameters
        ----------
        graph
            Neighbor graph for the local atoms; ``edge_vec`` is the
            geometry/autograd leaf, ``edge_mask`` flags valid edges.
        atype_flat
            Flat node types with shape (N,).
        n_out_nodes
            Leading node count kept for the read-out (owned atoms). ``None``
            keeps all nodes (``atype_flat.shape[0]``).
        force_embedding
            Optional per-node force conditioning, shape (N, D, 1, C).
        charge_spin
            Optional charge/spin conditioning.
        spin
            Optional per-node spin vectors, shape (N, 3).
        comm_dict
            MPI communication metadata forwarded to the interaction blocks;
            ``None`` for single-rank inference.
        condition
            Conditions of the frames of the nodes, which an MoE descriptor
            reads; required with a router.

        Returns
        -------
        tuple[Array, Array]
            Read-out with the SO(3) singleton axes still attached, shape
            ``(n_out_nodes, 1, 1, channels)``, in global precision, and the
            full multipole feature tensor ``x``. The public entries flatten
            the singleton axes.

        Raises
        ------
        NotImplementedError
            When ``comm_dict`` is provided and a block actually needs the
            cross-rank exchange (raised by the per-block leaf, not here).
        """
        # Descriptor-owned exclusion: the descriptor's ``exclude_types`` masks
        # the graph's ``edge_mask`` exactly once here; the edge-cache core has
        # no exclusion parameter. (Model-level ``pair_exclude_types`` is a
        # graph-BUILD transform already folded into the incoming graph.)
        if self.exclude_types:
            graph = apply_pair_exclusion(graph, atype_flat, self.emask)
        owned_rows_only = n_out_nodes is not None
        if n_out_nodes is None:
            n_out_nodes = atype_flat.shape[0]
        edge_index = graph.edge_index
        edge_vec = graph.edge_vec
        edge_mask = graph.edge_mask

        xp = array_api_compat.array_namespace(edge_vec)
        device = array_api_compat.device(edge_vec)

        # === Step 2. Type embedding (l=0) ===
        type_ebed = xp.reshape(
            self.type_embedding(atype_flat), (-1, self.channels)
        )  # (N, C)
        if self.charge_spin_embedding is not None:
            type_ebed = self._apply_charge_spin_embedding(
                type_ebed, charge_spin, graph.n_node
            )
        n_nodes = type_ebed.shape[0]

        # Native spin conditions the scalar type features on moment magnitude.
        if self.spin_embedding is not None and spin is not None:
            type_ebed = self._apply_spin_embedding(
                type_ebed, spin, atype_flat, n_nodes=n_nodes
            )

        # === Step 3. Build edge cache once (sparse edges) ===
        training = self._in_training_mode()
        compute_dtype = get_xp_precision(xp, self.compute_precision)
        # The contact clamp reads the types at both ends of every edge.
        read_distance = (
            None
            if self.contact_clamp is None
            else functools.partial(
                self.contact_clamp.read_with_identity_mask,
                center_type=xp.take(atype_flat, edge_index[1, ...]),
                neighbor_type=xp.take(atype_flat, edge_index[0, ...]),
            )
        )
        inference = not training and kernels_enabled(self)
        use_fused_geometry = inference and self._use_fused_edge_geometry(edge_vec)
        edge_cache = _edge_cache_from_arrays(
            type_ebed=type_ebed,
            edge_index=edge_index,
            edge_vec=edge_vec,
            edge_mask=edge_mask,
            compute_dtype=compute_dtype,
            eps=self.eps,
            deg_norm_floor=self._density_floor(self.rcut),
            read_distance=read_distance,
            edge_envelope=self.edge_envelope,
            radial_basis=self.radial_basis,
            fused_radial=self._cuda_radial_fn if use_fused_geometry else None,
            fused_wigner=self._cuda_wigner_fn if use_fused_geometry else None,
            # Random local-Z roll is a training-only augmentation; the model
            # is roll-equivariant, so inference fixes gamma.
            random_gamma=self.random_gamma and training,
            gamma=(
                self._rotation_angles(edge_vec)
                if self.random_gamma and training
                else None
            ),
            wigner_calc=self.wigner_calc,
            build_wigner=self._build_full_wigner(),
        )

        edge_caches = self._prepare_block_edge_caches(edge_cache, atype_flat, spin)
        edge_cache = edge_caches[0]

        ebed_dim_0 = self.node_init_dim  # (node_init_lmax+1)^2
        x0 = type_ebed  # (N, C)
        x0_out = x0  # (N, C)

        # === Step 4. Compute radial features for the initial seed (fp32+) ===
        radial_feat_flat = self.radial_embedding(edge_cache.edge_rbf)
        radial_feat = xp.reshape(
            radial_feat_flat,
            (
                radial_feat_flat.shape[0],
                self.node_init_lmax + 1,
                self.channels,
            ),
        )  # (E, node_init_lmax+1, C)
        if self.version >= 1.1:
            radial_feat = radial_feat * xp.reshape(edge_cache.edge_env, (-1, 1, 1))

        # === Step 5. Env FiLM conditioning (optional, fp32+) ===
        if self.use_env_seed:
            spin_flat = (
                xp.reshape(spin, (n_nodes, 3))
                if (self.spin_embedding is not None and spin is not None)
                else None
            )
            film = self.env_seed_embedding(
                edge_cache=edge_cache,
                atype_flat=atype_flat,
                n_nodes=n_nodes,
                spin=spin_flat,
            )  # (N, 2*C)
            scale_logits = film[:, : self.channels]  # (N, C)
            shift_logits = film[:, self.channels :]  # (N, C)
            scale_hat = (
                self.film_scale_norm(scale_logits) if self.film_norm else scale_logits
            )  # (N, C)
            shift_hat = (
                self.film_shift_norm(shift_logits) if self.film_norm else shift_logits
            )  # (N, C)
            scale_strength = xp.exp(
                xp_asarray_nodetach(
                    xp, self.film_scale_strength_log[...], device=device
                )
            )
            shift_strength = xp.exp(
                xp_asarray_nodetach(
                    xp, self.film_shift_strength_log[...], device=device
                )
            )
            scale = 1.0 + scale_strength * xp.tanh(scale_hat)  # (N, C)
            shift = shift_strength * xp.tanh(shift_hat)  # (N, C)
            x0_out = x0 * scale + shift

        # === Step 6. Build backbone l=0 features ===
        x = xp.concat(
            [
                xp.reshape(x0_out, (n_nodes, 1, 1, self.channels)),
                xp.zeros(
                    (n_nodes, ebed_dim_0 - 1, 1, self.channels),
                    dtype=type_ebed.dtype,
                    device=device,
                ),
            ],
            axis=1,
        )  # (N, D, 1, C)

        # === Step 7. Geometric Initial Embedding ===
        if self.use_gie:
            zonal_coupling = self._build_gie_zonal_coupling(edge_cache)
            x = (
                x
                + self.gie(
                    n_nodes=n_nodes,
                    edge_cache=edge_cache,
                    radial_feat=radial_feat[:, 1:, :],
                    zonal_coupling=zonal_coupling,
                )[:, :, None, :]
            )

        # === Step 9. Fuse edge type features into radial features (fp32+) ===
        if self._variable_cutoffs:
            rad_feat_per_block = self._block_radial_features(radial_feat, edge_caches)
        else:
            radial_feat = xp.astype(radial_feat, get_xp_precision(xp, self.precision))
            radial_feat = radial_feat + xp.reshape(
                xp.astype(
                    edge_cache.edge_type_feat, get_xp_precision(xp, self.precision)
                ),
                (-1, 1, self.channels),
            )
            rad_feat_per_block = [
                radial_feat[:, :rad_len, :] for rad_len in self.rad_sizes_per_block
            ]

        # === Step 10. Convert to self.dtype and run blocks ===
        # The block stage is skipped entirely for the zero-block descriptor,
        # sparing the working edge-cache dtype cast that only the blocks consume.
        x = xp.astype(x, get_xp_precision(xp, self.precision))  # (N, D, 1, C)
        if force_embedding is not None:
            x = x + xp.astype(force_embedding, get_xp_precision(xp, self.precision))
        route = self._expert_route(atype_flat, condition)
        if self.blocks:
            cast_caches = {
                radius: edge_cache_to_dtype(cache, get_xp_precision(xp, self.precision))
                for radius, cache in dict(
                    zip(self.block_rcut, edge_caches, strict=True)
                ).items()
            }
            block_caches = [cast_caches[radius] for radius in self.block_rcut]
            x = self._forward_blocks(
                x,
                block_caches,
                rad_feat_per_block,
                comm_dict=comm_dict,
                unit_routes=(
                    None
                    if route is None
                    else self._unit_routes(route, stop=self._n_block_units())
                ),
            )

        # === Step 11. Keep the owned-atom rows for the read-out ===
        # ``n_out_nodes`` is the owned-node count in the flattened layout
        # (``nf * nloc``). Single-domain: ``out_nloc == n_per_frame``, so this
        # equals the whole node set and the slice is a no-op. Parallel
        # (single-frame): it drops the trailing ghost rows that only fed message
        # passing -- LAMMPS orders owned atoms before ghosts, so they lead.
        x = x[:n_out_nodes, ...]

        # === Step 12. Final l=0 output mixing ===
        readout_routes = None
        if route is not None:
            if owned_rows_only:
                route = self._expert_route(atype_flat, condition, n_out_nodes)
            readout_routes = self._unit_routes(route, first=self._n_block_units())
        x_scalar = self._apply_readout(x, n_out_nodes, readout_routes)
        return xp.astype(x_scalar, get_xp_precision(xp, "global")), x

    def _use_fused_edge_geometry(self, edge_vec: Array) -> bool:
        """Whether the execution target supports fused radial and Wigner operators."""
        return False

    @property
    def _packed_wigner_train(self) -> bool:
        """Whether all training blocks consume a shared set of rotation runs."""
        return False

    def _density_floor(self, radius: float) -> Any:
        """Floor of the neighborhood normalization at one block cutoff.

        With ``density_floor`` set, the floor is that multiple of the measured
        mean envelope mass at ``radius``. Without it, the absolute default 1/4
        (or ``eps`` before version 1.1) scales with the uniform-density mass
        ratio ``(radius / rcut)^3``.
        """
        if self.density_floor is not None:
            return (
                self.density_floor * self.envelope_mass[self.block_rcut.index(radius)]
            )
        floor = 0.25 if self.version >= 1.1 else self.eps
        return floor * (radius / self.rcut) ** 3

    def _initial_null_mass(self, block_idx: int) -> float | None:
        """Initial attention null mass of a block, the counterpart of its floor."""
        if self.density_floor is not None:
            return self.density_floor
        ratio = self.block_rcut[block_idx] / self.rcut
        return None if ratio == 1.0 else ratio**3

    def _prepare_block_edge_caches(
        self, edge_cache: EdgeCache, atype: Array, spin: Array | None
    ) -> list[EdgeCache]:
        """Build one cache per distinct cutoff and condition each radial basis.

        Every smaller cutoff compacts the edges of the graph cache itself, so
        the compact edge count of each cutoff is bounded by the edge count of
        the graph, never by the data-dependent count of another cutoff.
        """
        caches = {
            radius: (
                edge_cache
                if radius == self.rcut
                else restrict_edge_cache(
                    edge_cache,
                    radius,
                    deg_norm_floor=self._density_floor(radius),
                    edge_envelope=self.edge_envelope,
                    radial_basis=self.radial_basis,
                )
            )
            for radius in dict.fromkeys(self.block_rcut)
        }
        if self.spin_embedding is not None and spin is not None:
            xp = array_api_compat.array_namespace(spin)
            for cache in caches.values():
                cache.edge_rbf = cache.edge_rbf + self.spin_embedding.edge_features(
                    xp.reshape(spin, (-1, 3)), atype, cache
                )
        return [caches[radius] for radius in self.block_rcut]

    def _block_radial_features(
        self, seed_radial: Array, caches: list[EdgeCache]
    ) -> list[Array]:
        """Embed each distinct cutoff and truncate the radial features per block."""
        xp = array_api_compat.array_namespace(seed_radial)
        dtype = get_xp_precision(xp, self.precision)
        radial_by_cutoff = {self.block_rcut[0]: seed_radial}
        result = []
        for radius, cache, size in zip(
            self.block_rcut, caches, self.rad_sizes_per_block, strict=True
        ):
            if radius not in radial_by_cutoff:
                radial = xp.reshape(
                    self.radial_embedding(cache.edge_rbf),
                    (cache.src.shape[0], self.node_init_lmax + 1, self.channels),
                )
                if self.version >= 1.1:
                    radial = radial * xp.reshape(cache.edge_env, (-1, 1, 1))
                radial_by_cutoff[radius] = radial
            radial = xp.astype(radial_by_cutoff[radius], dtype)
            radial = radial + xp.astype(cache.edge_type_feat, dtype)[:, None, :]
            result.append(radial[:, :size, :])
        return result

    def _forward_blocks(
        self,
        x: Array,
        edge_caches: list[EdgeCache],
        radial_feat_per_block: list[Array],
        comm_dict: dict[str, Array] | None = None,
        unit_routes: list[UnitRoute] | None = None,
    ) -> Array:
        """
        Run the interaction blocks with optional depth attention.

        Parameters
        ----------
        x
            Initial node features with shape (N, D, 1, C).
        edge_caches
            Per-block caches, shared by blocks with the same cutoff.
        radial_feat_per_block
            List of per-block radial features already truncated to l_schedule[i]+1.
        comm_dict
            Border-exchange tensors for parallel inference, forwarded to each
            block. The block refreshes ghost rows at the SO(2) convolution
            input — the descriptor's only cross-node operation — so message
            passing always reads up-to-date neighbours regardless of the
            (per-node) attention-residual history.
        unit_routes
            Route of the nodes for every FFN subblock of the blocks (see
            :meth:`_unit_routes`); None without MoE.

        Returns
        -------
        Array
            Output features with shape (N, D, 1, C).
        """
        xp = array_api_compat.array_namespace(x)

        def ffn_routes(i: int) -> list[UnitRoute] | None:
            """Routes of the FFN subblocks of block ``i``.

            The subblocks of a block occupy consecutive unit slots, so the
            slice starts after the subblocks of the preceding blocks.
            """
            if unit_routes is None:
                return None
            start = sum(self.ffn_block_schedule[:i])
            return unit_routes[start : start + self.ffn_block_schedule[i]]

        if not self.use_full_attn_res and not self.use_block_attn_res:
            # === Fast path without descriptor-level attention residuals ===
            for i, block in enumerate(self.blocks):
                dim = self.node_ebed_dims[i]
                pass_dim = self.node_pass_dims[i]
                blk_radial = radial_feat_per_block[i]
                x_blk, _, _, _ = block(
                    x[:, :dim, :, :],
                    edge_caches[i],
                    blk_radial,
                    comm_dict=self._block_comm(i, comm_dict),
                    ffn_routes=ffn_routes(i),
                )
                # Rows above the block degree that later stages read pass on.
                x = (
                    xp.concat([x_blk, x[:, dim:pass_dim, :, :]], axis=1)
                    if pass_dim > dim
                    else x_blk
                )
            return x

        n_node = x.shape[0]

        def node_l0_extractor(v: Array) -> Array:
            """Extract scalar features from global SO(3) layout."""
            return xp.reshape(v[:, 0, :, :], (n_node, self.channels))

        if self.use_full_attn_res:
            # === Step 1. Maintain descriptor-level unit history ===
            unit_history = [x]

            # === Step 2. Run each block with selective unit-history aggregation ===
            for i, block in enumerate(self.blocks):
                current_dim = self.node_ebed_dims[i]
                current_x = x[:, :current_dim, :, :]
                truncated_unit_history = [
                    source[:, :current_dim, :, :] for source in unit_history
                ]
                blk_radial = radial_feat_per_block[i]
                block_output, _, so2_unit_output, ffn_unit_outputs = block(
                    current_x,
                    edge_caches[i],
                    blk_radial,
                    unit_history=truncated_unit_history,
                    comm_dict=self._block_comm(i, comm_dict),
                    ffn_routes=ffn_routes(i),
                )
                unit_history.append(so2_unit_output)
                unit_history.extend(ffn_unit_outputs)
                x = block_output

            # === Step 3. Final aggregation over all completed unit representations ===
            final_dim = self.node_readout_dim
            final_sources = [source[:, :final_dim, :, :] for source in unit_history]
            x = xp.astype(
                self.final_full_attn_res(
                    sources=final_sources,
                    scalar_extractor=node_l0_extractor,
                    current_x=x,
                ),
                get_xp_precision(xp, self.precision),
            )
            return x

        # === Step 1. Maintain descriptor-level block history ===
        block_history = [x]

        # === Step 2. Run each block with selective block-history aggregation ===
        for i, block in enumerate(self.blocks):
            current_dim = self.node_ebed_dims[i]
            current_x = x[:, :current_dim, :, :]
            truncated_block_history = [
                source[:, :current_dim, :, :] for source in block_history
            ]
            blk_radial = radial_feat_per_block[i]
            block_output, block_summary, _, _ = block(
                current_x,
                edge_caches[i],
                blk_radial,
                unit_history=truncated_block_history,
                comm_dict=self._block_comm(i, comm_dict),
                ffn_routes=ffn_routes(i),
            )
            block_history.append(block_summary)
            x = block_output

        # === Step 3. Final aggregation over all completed block summaries ===
        final_dim = self.node_readout_dim
        final_sources = [source[:, :final_dim, :, :] for source in block_history]
        x = xp.astype(
            self.final_block_attn_res(
                sources=final_sources,
                scalar_extractor=node_l0_extractor,
                current_x=x,
            ),
            get_xp_precision(xp, self.precision),
        )
        return x

    def _apply_readout(
        self,
        x: Array,
        n_rows: int,
        routes: list[UnitRoute] | None = None,
    ) -> Array:
        """Fold the node tensor into the scalar (``l=0``) descriptor.

        Runs the ``readout_layers`` stack of equivariant residual read-out FFNs.
        ``so3_readout="none"`` feeds only the ``l=0`` slice; ``"glu"``/``"mlp"``
        feed the full ``(N, D, 1, C)`` node tensor so the SO(3) grid folds
        ``l>0`` geometry into ``l=0``. Each layer is an ``x + FFN(x)`` residual:
        the ``readout_pre_layers`` keep the full tensor so the geometry keeps
        folding, while the final ``output_ffn`` slices the ``l=0`` channel from
        its residual sum. Slicing the summed tensor rather than the FFN output
        keeps the saved degree-axis stride static under ``torch.compile`` dynamic
        shapes.

        Parameters
        ----------
        x
            Node features with shape ``(n_rows, D, 1, channels)``. With the
            blocks skipped (zero-block or empty-edge path) ``D`` is the initial
            degree; otherwise the last block hands on exactly the read-out
            degree, so the read-out slice to ``node_readout_dim`` is a no-op
            there.
        n_rows
            Number of node rows fed to the read-out.
        routes
            Route of the rows for every read-out FFN, the ``output_ffn`` last;
            None without MoE.

        Returns
        -------
        Array
            Scalar descriptor with shape ``(n_rows, 1, 1, channels)``.
        """
        xp = array_api_compat.array_namespace(x)
        if self.so3_readout == "none":
            x_ro = xp.astype(
                xp.reshape(x[:, 0:1, :, :], (n_rows, 1, 1, self.channels)),
                get_xp_precision(xp, self.compute_precision),
            )
        else:
            x_ro = xp.astype(
                x[:, : self.node_readout_dim, :, :],
                get_xp_precision(xp, self.compute_precision),
            )
        if self.readout_norm is not None:
            x_ro = self.readout_norm(x_ro)
        if routes is None:
            routes = [None] * (len(self.readout_pre_layers) + 1)
        for layer, route in zip(self.readout_pre_layers, routes[:-1], strict=True):
            x_ro = x_ro + layer(x_ro, route)
        if self.so3_readout == "none":
            return (x_ro + self.output_ffn(x_ro, routes[-1]))[:, 0:1, :, :]
        return x_ro[:, 0:1, :, :] + self.output_ffn.call_scalar(x_ro, routes[-1])

    def _edge_quaternion(self, edge_cache: EdgeCache) -> Array:
        """
        Return the cached global->local edge quaternion, rebuilding if absent.

        Parameters
        ----------
        edge_cache : EdgeCache
            Per-edge cache. ``edge_quat`` is populated by the cache builder; the
            fallback covers caches produced without it.

        Returns
        -------
        Array
            Unit quaternions with shape (E, 4).
        """
        edge_quat = edge_cache.edge_quat
        if edge_quat is None:
            edge_len = edge_cache.edge_len
            edge_quat = build_edge_quaternion(
                edge_cache.edge_vec,
                edge_len=edge_len,
                eps=self.eps,
            )
        return edge_quat

    def _build_full_wigner(self) -> bool:
        """Return whether the active execution path needs dense Wigner blocks."""
        if not self._need_full_wigner:
            return False
        if self._in_training_mode():
            return not self._packed_wigner_train
        return not (self._wigner_free_conv and kernels_enabled(self))

    def _shared_wigner_runs(
        self,
        edge_cache: EdgeCache,
        lmax: int,
    ) -> Array | None:
        """
        Zonal coupling taken from the packed runs the convolution already builds.

        The fused convolution stages a packed block-diagonal Wigner run per
        edge whose degree-``l`` ``m = 0`` row occupies entries ``l ** 2`` to
        ``(l + 1) ** 2``. That is the same quantity as
        ``Dt_full[:, row(l, m), col(l, 0)]``, so degrees ``1..lmax`` are one
        contiguous slice and the rotation algebra runs once per step instead of
        twice. The runs are cached on the edge cache, so whichever consumer
        comes first pays for them.

        Parameters
        ----------
        edge_cache : EdgeCache
            The step's edge feature cache.
        lmax : int
            Highest degree the coupling must cover.

        Returns
        -------
        Array or None
            Coupling with shape ``(E, (lmax + 1) ** 2 - 1)``, or ``None`` when
            no convolution supplies runs of at least this degree.
        """
        return None

    def _build_gie_zonal_coupling(
        self,
        edge_cache: EdgeCache,
    ) -> Array | None:
        """
        Build node-level zonal coupling for GIE when node degrees exceed MP degrees.

        Returns
        -------
        Array or None
            Coupling with shape ``(E, D_node - 1)``. ``None`` is returned only
            when the full Wigner-D blocks are present and ``extra_node_l == 0``,
            in which case GIE gathers the coupling from the cache directly. When
            the blocks are skipped (all-Cartesian model) the full coupling is
            reconstructed from the edge quaternion via the m=0-only path.
        """
        if edge_cache.Dt_full is None:
            calc = self.gie_zonal_wigner_calc or self.wigner_calc
            shared = self._shared_wigner_runs(edge_cache, calc.lmax)
            if shared is not None:
                return shared
            return calc.forward_zonal(self._edge_quaternion(edge_cache), lmin=1)
        if self.gie_zonal_wigner_calc is None:
            return None
        xp = array_api_compat.array_namespace(edge_cache.Dt_full)
        device = array_api_compat.device(edge_cache.Dt_full)
        mp_row_count = self.mp_init_dim - 1
        mp_row_index = self.gie.non_scalar_row_index[:mp_row_count]
        mp_m0_col_index = self.gie.zonal_m0_col_index_for_row[:mp_row_count]
        dim_full = edge_cache.Dt_full.shape[-1]
        mp_coupling = xp.take(
            xp.reshape(edge_cache.Dt_full, (-1, dim_full * dim_full)),
            xp_asarray_nodetach(
                xp, mp_row_index * dim_full + mp_m0_col_index, device=device
            ),
            axis=1,
        )
        extra_coupling = self.gie_zonal_wigner_calc.forward_zonal(
            self._edge_quaternion(edge_cache),
            lmin=self.lmax + 1,
        )
        return xp.concat([mp_coupling, extra_coupling], axis=1)

    def _apply_charge_spin_embedding(
        self,
        type_ebed: Array,
        charge_spin: Array,
        n_node: Array,
    ) -> Array:
        """
        Add frame-level charge and spin conditions to scalar type features.

        Parameters
        ----------
        type_ebed
            Flattened type embeddings with shape (N, channels).
        charge_spin
            Frame-level charge and spin conditions with shape (nf, 2).
        n_node
            Node count of every frame with shape (nf,); the frames occupy
            consecutive blocks of the node axis.

        Returns
        -------
        Array
            Conditioned type embeddings with shape (N, channels).
        """
        xp = array_api_compat.array_namespace(type_ebed, charge_spin)
        condition = self.charge_spin_embedding(xp.astype(charge_spin, type_ebed.dtype))
        frame_id = frame_id_from_n_node(n_node, n_total=type_ebed.shape[0])
        return type_ebed + xp.take(condition, frame_id, axis=0)

    def _apply_spin_embedding(
        self,
        type_ebed: Array,
        spin: Array,
        atype_flat: Array,
        *,
        n_nodes: int,
    ) -> Array:
        """Add time-even moment magnitude features to the scalar type state."""
        xp = array_api_compat.array_namespace(type_ebed, spin)
        scalar = self.spin_embedding(xp.reshape(spin, (n_nodes, 3)), atype_flat)
        return type_ebed + xp.astype(scalar, type_ebed.dtype)

    @staticmethod
    def _broadcast_grid_setting(
        value: bool | int | list[bool] | list[int],
        *,
        name: str,
        cast: type,
        non_negative: bool = False,
    ) -> list:
        """Normalize a grid-path setting to ``[node_wise, message_node, ffn]``.

        A scalar is broadcast to all three grid paths, while a length-three
        list is validated element-wise. When ``non_negative`` is set, every
        entry must be ``>= 0``.
        """
        entries = list(value) if isinstance(value, list) else [value, value, value]
        if len(entries) != 3:
            raise ValueError(
                f"`{name}` must be a {cast.__name__} or a list[{cast.__name__}] "
                "of length 3: [node_wise, message_node, ffn]"
            )
        normalized = [cast(entry) for entry in entries]
        if non_negative and any(entry < 0 for entry in normalized):
            raise ValueError(f"`{name}` entries must be non-negative")
        return normalized

    def _resolve_ffn_blocks(self, ffn_blocks: int | list[int]) -> list[int]:
        """Resolve the FFN depth setting to one entry per interaction block.

        Parameters
        ----------
        ffn_blocks
            One depth applied to every block, or one depth per block.

        Returns
        -------
        list[int]
            FFN depth of every block, in block order.

        Raises
        ------
        ValueError
            If a scalar depth is smaller than one, if the list does not hold
            one entry per block, or if an entry is smaller than one.
        """
        if isinstance(ffn_blocks, int):
            if ffn_blocks < 1:
                raise ValueError("`ffn_blocks` must be >= 1")
            return [ffn_blocks] * self.n_blocks
        schedule = [int(depth) for depth in ffn_blocks]
        if len(schedule) != self.n_blocks:
            raise ValueError(
                "`ffn_blocks` must be an integer or hold one entry per block, "
                f"got {len(schedule)} entries for {self.n_blocks} blocks"
            )
        if any(depth < 1 for depth in schedule):
            raise ValueError("`ffn_blocks` entries must be >= 1")
        return schedule

    def _resolve_ffn_neurons(
        self,
        ffn_neurons: int,
        *,
        glu_activation: bool,
    ) -> int:
        """Resolve one FFN hidden width from the descriptor config."""
        resolved = int(ffn_neurons)
        if resolved < 0:
            raise ValueError("`ffn_neurons` must be >= 0")
        if resolved > 0:
            return resolved
        base_width = (
            (8.0 * float(self.channels) / 3.0)
            if glu_activation
            else (4.0 * float(self.channels))
        )
        return int(32 * math.ceil(base_width / 32.0))

    def _init_lm_schedules(
        self,
        lmax: int,
        n_blocks: int,
        l_schedule: list[int] | None,
        mmax: int | None,
        m_schedule: list[int] | None,
    ) -> None:
        """Parse and validate L/M schedules, setting self.l_schedule/m_schedule/lmax/mmax.

        An empty schedule (``n_blocks=0`` or ``l_schedule=[]``) is valid and
        selects the zero-block descriptor: no interaction blocks are built, only
        the initial SO(3) backbone (type embedding, optional env FiLM and GIE)
        followed by the final read-out. The backbone degree then derives from
        the configured ``lmax``/``mmax`` instead of the schedule endpoints.
        """
        # === L schedule ===
        if l_schedule is None:
            self.l_schedule = [int(lmax)] * int(n_blocks)
        else:
            self.l_schedule = [int(x) for x in l_schedule]
        if any(x < 0 for x in self.l_schedule):
            raise ValueError("`l_schedule` entries must be non-negative")

        # The largest entry sets the working degree; with zero blocks the
        # backbone degree falls back to the configured ``lmax``.
        self.lmax = int(max(self.l_schedule)) if self.l_schedule else int(lmax)
        self.n_blocks = len(self.l_schedule)

        # === M schedule ===
        if m_schedule is None:
            if mmax is None:
                self.m_schedule = [int(l) for l in self.l_schedule]
            else:
                mmax_i = int(mmax)
                if mmax_i < 0:
                    raise ValueError("`mmax` must be non-negative")
                self.m_schedule = [min(mmax_i, int(l)) for l in self.l_schedule]
        else:
            self.m_schedule = [int(x) for x in m_schedule]
        if len(self.m_schedule) != len(self.l_schedule):
            raise ValueError("`m_schedule` must have the same length as `l_schedule`")
        if any(x < 0 for x in self.m_schedule):
            raise ValueError("`m_schedule` entries must be non-negative")
        if any(m > l for m, l in zip(self.m_schedule, self.l_schedule, strict=True)):
            raise ValueError(
                "`m_schedule` entries must satisfy `m_schedule[i] <= l_schedule[i]`"
            )

        self.mmax = (
            int(max(self.m_schedule))
            if self.m_schedule
            else (int(mmax) if mmax is not None else int(self.lmax))
        )

    def _init_node_l_schedules(self, extra_node_l: int) -> None:
        """Parse node degree schedules and resolve the canonical backbone degrees.

        The descriptor references three backbone degrees that must stay valid
        even with zero interaction blocks, so they are resolved here into
        scalars rather than indexed off the (possibly empty) schedules:

        - ``mp_init_lmax`` : message-passing degree at initialization, driving
          the Wigner-D calculator and the GIE message-passing coupling rows.
        - ``node_init_lmax`` : node backbone degree at initialization, driving
          the radial-embedding width, the initial state dimension, and GIE.
        - ``node_readout_lmax`` : node backbone degree fed to the read-out FFN.

        With blocks these equal ``max(l_schedule)``, ``max(node_l_schedule)``
        and ``node_l_schedule[-1]``; with zero blocks all three collapse onto
        the configured ``lmax`` (plus ``extra_node_l`` on the node side), so the
        schedule endpoints are never read from an empty list.

        ``node_pass_dims[i]`` is the number of degree rows that block ``i``
        hands on: the rows the later blocks and the read-out still read. Rows
        above the block's own degree pass through it unchanged.
        """
        self.extra_node_l = int(extra_node_l)
        if self.extra_node_l < 0:
            raise ValueError("`extra_node_l` must be non-negative")
        self.node_l_schedule = [
            int(l_value) + self.extra_node_l for l_value in self.l_schedule
        ]
        self.node_ebed_dims = [
            get_so3_dim_of_lmax(l_value) for l_value in self.node_l_schedule
        ]

        # === Canonical backbone degrees (valid for any block count) ===
        self.mp_init_lmax = int(self.lmax)
        self.node_init_lmax = int(self.lmax) + self.extra_node_l
        self.node_readout_lmax = (
            int(self.node_l_schedule[-1]) if self.n_blocks > 0 else self.node_init_lmax
        )
        self.mp_init_dim = get_so3_dim_of_lmax(self.mp_init_lmax)
        self.node_init_dim = get_so3_dim_of_lmax(self.node_init_lmax)
        self.node_readout_dim = get_so3_dim_of_lmax(self.node_readout_lmax)
        self.node_pass_dims = [
            max([*self.node_ebed_dims[i + 1 :], self.node_readout_dim])
            for i in range(self.n_blocks)
        ]

    def _canonicalize_charge_spin(
        self,
        charge_spin: Array | None,
        *,
        nf: int,
        ref: Array,
    ) -> Array | None:
        """
        Canonicalize charge/spin conditions for the public descriptor path.

        Parameters
        ----------
        charge_spin
            Optional frame-level charge and spin conditions.
        nf
            Number of frames.
        ref
            A reference array from the caller's compute context; the
            target namespace, dtype and device are all inferred from it
            (array-API pitfall: deriving the namespace from the numpy
            ``default_chg_spin`` attribute breaks the torch path).

        Returns
        -------
        Array or None
            Tensor with shape (nf, 2) when condition embedding is enabled.
        """
        if self.charge_spin_embedding is None:
            return None
        xp = array_api_compat.array_namespace(ref)
        dtype = ref.dtype
        device = array_api_compat.device(ref)
        if charge_spin is None:
            if self.default_chg_spin is None:
                raise ValueError("`charge_spin` is required for this SeZM descriptor.")
            charge_spin = xp.reshape(
                xp_asarray_nodetach(
                    xp, self.default_chg_spin, dtype=dtype, device=device
                ),
                (1, 2),
            )
        else:
            charge_spin = xp.astype(charge_spin, dtype)

        if charge_spin.ndim == 1:
            if math.prod(charge_spin.shape) != 2:
                raise ValueError("`charge_spin` must contain [charge, spin].")
            charge_spin = xp.reshape(charge_spin, (1, 2))
        elif charge_spin.ndim != 2 or charge_spin.shape[-1] != 2:
            raise ValueError("`charge_spin` must have shape (nf, 2).")

        if charge_spin.shape[0] == 1 and nf != 1:
            charge_spin = xp.broadcast_to(charge_spin, (nf, charge_spin.shape[-1]))
        elif charge_spin.shape[0] != nf:
            raise ValueError("`charge_spin` first dimension must match nframes.")
        return charge_spin

    def _block_comm(
        self,
        block_idx: int,
        comm_dict: dict[str, Array] | None,
    ) -> dict[str, Array] | None:
        """Return the border-exchange tensors block ``block_idx`` actually needs.

        Only the SO(2) convolution reads neighbour features, so a block needs the
        ghost exchange exactly when its neighbour rows cannot be rebuilt locally.
        Block 0 reads the initial node state: a rank reproduces its ghost rows
        from ``extended_atype`` (type embedding) unless env-seed / GIE folds
        neighbour-environment information into them. Every later block reads a
        previous block's output, which a rank cannot reproduce for ghosts (they
        receive no messages locally). Returning ``None`` skips the exchange, so a
        purely local model (``use_env_seed=False`` with a single block) runs
        multi-rank with no communication at all.
        """
        if comm_dict is None:
            return None
        if block_idx == 0 and not self.use_env_seed:
            return None
        return comm_dict

    # === DeePMD descriptor interface ===
    def get_rcut(self) -> float:
        return self.rcut

    def get_rcut_smth(self) -> float:
        return self.rcut

    def get_sel(self) -> list[int]:
        return self.sel

    def get_nsel(self) -> int:
        return sum(self.sel)

    def get_ntypes(self) -> int:
        return self.ntypes

    def _make_element_prior(self, embed_dim: int) -> ElementPrior | None:
        """Build the element prior of one embedding width when enabled.

        Parameters
        ----------
        embed_dim
            Width of the embedding the prior feeds.

        Returns
        -------
        ElementPrior or None
            Prior for the element-indexed embedding, or None when the
            descriptor keeps plain learned tables.
        """
        if not self.use_element_prior:
            return None
        return ElementPrior(
            type_map=list(self.type_map),
            ntypes=self.ntypes,
            embed_dim=embed_dim,
            precision=self.compute_precision,
            trainable=self.trainable,
        )

    def get_type_map(self) -> list[str]:
        return self.type_map if self.type_map is not None else []

    def has_chg_spin_ebd(self) -> bool:
        """Return whether a frame charge/spin condition is configured."""
        return self.charge_spin_embedding is not None

    def get_dim_chg_spin(self) -> int:
        """Return the charge/spin condition width."""
        return 2 if self.add_chg_spin_ebd else 0

    def _expert_units(self) -> list[EquivariantFFN]:
        """
        The MoE feed-forward networks.

        Each network is a unit of the route with coefficients of its own: the
        FFN subblocks in block order, then the read-out networks with the
        ``output_ffn`` last.
        """
        if self.moe is None:
            return []
        return [
            *(ffn for block in self.blocks for ffn in block.ffns),
            *self.readout_pre_layers,
            self.output_ffn,
        ]

    def _n_block_units(self) -> int:
        """Number of units that are FFN subblocks of the blocks."""
        return sum(self.ffn_block_schedule)

    def _router_reads_state(self) -> bool:
        """Whether the router reads the charge/spin state of the frames."""
        return self.expert_router is not None and self.add_chg_spin_ebd

    def _state_embedding(self, charge_spin: Array) -> Array:
        """The charge/spin embedding of states with shape (nf, 2)."""
        xp = array_api_compat.array_namespace(charge_spin)
        return self.charge_spin_embedding(
            xp.astype(charge_spin, get_xp_precision(xp, self.compute_precision))
        )

    def _scenario_charge_spin(self, scenario: ExpertScenario) -> list[float] | None:
        """
        Charge/spin state at which the router is merged.

        Returns
        -------
        list[float] or None
            The state of the scenario, or the default state of the
            descriptor; None for a router that reads none.

        Raises
        ------
        ValueError
            If the scenario gives a state that no router reads, or lacks one
            without a default.
        """
        if not self._router_reads_state():
            if scenario.charge_spin is not None:
                raise ValueError(
                    "no router of the descriptor reads the charge and spin "
                    "multiplicity of a frame, so the scenario takes none"
                )
            return None
        state = (
            self.default_chg_spin
            if scenario.charge_spin is None
            else scenario.charge_spin
        )
        if state is None:
            raise ValueError("the descriptor has no default charge/spin; give one")
        return validate_charge_state(state)

    def _finish_merge(self, charge_spin: list[float] | None) -> None:
        """Take the charge/spin state of the merge as the default state."""
        if charge_spin is not None:
            self.default_chg_spin = [float(value) for value in charge_spin]

    def get_default_chg_spin(self) -> list[float] | None:
        """Return default charge/spin conditions."""
        return self.default_chg_spin

    def get_dim_out(self) -> int:
        return self.channels

    def get_dim_emb(self) -> int:
        return self.get_dim_out()

    def mixed_types(self) -> bool:
        """
        If true, the descriptor
        1. assumes total number of atoms aligned across frames;
        2. requires a neighbor list that does not distinguish different atomic types.

        If false, the descriptor
        1. assumes total number of atoms of each atom type aligned across frames;
        2. requires a neighbor list that distinguishes different atomic types.

        SeZM uses SeZMTypeEmbedding for type handling, so it does not require
        a type-distinguished neighbor list.
        """
        return True

    def has_message_passing(self) -> bool:
        # SeZM resolves ghost neighbours through the atom-map fold (single
        # domain) or border_op exchange (parallel) instead of reading them
        # directly, so its lower path always needs message-passing handling.
        return True

    def has_message_passing_across_ranks(self) -> bool:
        """SeZM reads ghost-neighbour features at every interaction block.

        The GRAPH lower implements the exchange per block (pt_expt
        ``exchange_ghost_features``), so multi-rank inference always exchanges
        ghost features: through the with-comm artifact of an energy model, or
        through the border plan that the main program of a native-spin model
        or of the compact canonical lower takes. Whether multi-rank is
        POSSIBLE at all is :meth:`supports_edge_parallel`.

        The DENSE (nlist) lower remains comm-less — see
        :meth:`dense_lower_supports_comm`; the freeze machinery consults both
        so nlist-kind artifacts carry ``has_comm_artifact=False``.
        """
        return True

    def supports_edge_parallel(self) -> bool:
        """Multi-rank inference is supported for every SeZM configuration."""
        return True

    def dense_lower_supports_comm(self) -> bool:
        """The DPA4 dense (nlist) lower has no comm_dict implementation.

        The dense adapter raises on ``comm_dict``; only the graph lower
        exchanges ghosts. Consulted by the freeze machinery for non-graph
        lower kinds so no dead-comm dense artifact is ever emitted.
        """
        return False

    def requires_full_neighbor_list(self) -> bool:
        """Selection counts normalize features without truncating neighbors."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """The dense adapter uses the same graph core; native spin needs it."""
        return True

    def uses_graph_lower(self) -> bool:
        """Whether this descriptor supports the sel-free NeighborGraph lower.

        Returns
        -------
        bool
            False only when the escape hatch has been pulled
            (``disable_graph_lower()`` / ``_graph_lower_disabled``). Every
            conditioning input DPA4 supports -- native spin
            (``spin_embedding``), charge/spin FiLM (``charge_spin_embedding``),
            and the contact clamp of a bridged model (``contact_clamp``) --
            rides the graph lower: spin and charge_spin are threaded through
            ``call_graph`` like any other per-node/per-frame input, and the
            clamp acts on the edge lengths inside the shared ``_run_graph``
            forward.
        """
        return not self._graph_lower_disabled

    def uses_compact_edge_pairs(self) -> bool:
        """DPA4 attention is a per-edge scatter softmax; no pair axis."""
        return False

    def supports_canonical_graph(self) -> bool:
        """Whether the graph lower evaluates the compact canonical graph.

        The compact canonical graph carries single-precision bond vectors,
        which a descriptor computing in single precision reads without loss;
        its interaction blocks refresh the ghost rows through the border plan.
        """
        return self.compute_precision == "float32"

    def _rotation_angles(self, edge_vec: Array) -> Array | None:
        """Supply explicit random rolls for backends with functional RNGs.

        A ``None`` result delegates sampling to the edge-cache backend.
        """
        return None

    def _in_training_mode(self) -> bool:
        """Whether the descriptor is currently in training mode.

        Gates the training-only random local-Z roll (``random_gamma``): the
        roll is applied only when the descriptor is training, mirroring pt's
        ``self.random_gamma and self.training``. dpmodel is an
        inference/reference backend with no training mode, so this returns
        ``False`` (deterministic, fixed gamma); the pt_expt wrapper overrides
        it with the torch module's ``training`` flag.
        """
        return False

    def supports_native_spin(self) -> bool:
        """DPA4 accepts a per-node ``spin`` on ``call_graph`` (native magnetic conditioning); overrides the ``BaseDescriptor`` default of ``False``."""
        return True

    def supports_charge_spin(self) -> bool:
        """DPA4 accepts a frame-level ``charge_spin`` on ``call_graph`` (FiLM conditioning); overrides the ``BaseDescriptor`` default of ``False``."""
        return True

    def disable_graph_lower(self) -> None:
        """Route this descriptor through the legacy dense lower."""
        self._graph_lower_disabled = True

    def graph_type_embedding_table(self) -> None:
        """DPA4 embeds types internally; the graph seam passes nothing."""
        return None

    def need_sorted_nlist_for_lower(self) -> bool:
        return False

    def get_env_protection(self) -> float:
        return self.eps

    @property
    def dim_out(self) -> int:
        return self.get_dim_out()

    @property
    def dim_emb(self) -> int:
        return self.get_dim_emb()

    # Every learned or measured member, shared by a sharing replica. The
    # pair-exclusion mask, the contact clamp, which records the contacts of
    # the training data of its branch, and the task increments and task
    # embedding of the MoE stay branch-local.
    _SHARED_ATTRIBUTES: ClassVar[tuple[str, ...]] = (
        "type_embedding",
        "charge_spin_embedding",
        "spin_embedding",
        "env_seed_embedding",
        "film_scale_norm",
        "film_shift_norm",
        "film_scale_strength_log",
        "film_shift_strength_log",
        "radial_basis",
        "radial_embedding",
        "blocks",
        "final_full_attn_res",
        "final_block_attn_res",
        "readout_norm",
        "readout_pre_layers",
        "output_ffn",
        "expert_router",
        "mean",
        "stddev",
        "envelope_mass",
    )
    # Members built from the native-spin flags, which may differ between
    # replicas; they share their common learned layers.
    _SPIN_ADAPTED_ATTRIBUTES: ClassVar[tuple[str, ...]] = (
        "spin_embedding",
        "env_seed_embedding",
    )

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """
        Share the parameters of self to the base_class with shared_level during multitask training.

        At level 0 the replica takes every learned or measured member of the
        base that its configuration builds (``_SHARED_ATTRIBUTES``): the
        embeddings, the radial stack, the interaction blocks, the read-out,
        the expert router and the descriptor statistics. The pair-exclusion
        mask, the contact clamp and the task increments and task embedding of
        the MoE stay branch-local, so every branch is a task of the
        shared networks. The native-spin switches
        may differ between the replicas (see :meth:`structure_signature`): the
        spin and environment-seed embeddings share their common learned layers
        and keep the spin flags of the replica, so a spin-free replica of a
        native-spin base holds no spin layers and its state is that of its own
        configuration.

        Parameters
        ----------
        base_class
            The base class to share parameters with. Must be the same class as self.
        shared_level
            The level of sharing; only ``0`` is supported.
        model_prob
            Sampling probability of this replica relative to the base, which
            weights its envelope-mass statistics in the merged statistics.
        resume
            Whether the sharing is restored from a checkpoint, whose
            statistics are merged already.

        Raises
        ------
        TypeError
            If ``base_class`` is not a DPA4 descriptor.
        NotImplementedError
            If ``shared_level`` is not ``0``.
        ValueError
            If the structural configurations differ, or a native-spin replica
            has a spin-free base or a base of another spin mode.
        """
        if self.__class__ != base_class.__class__:
            raise TypeError("Only DPA4 descriptors can share parameters.")
        if shared_level != 0:
            raise NotImplementedError("DPA4 supports only shared_level=0.")
        signature = self.structure_signature()
        base_signature = base_class.structure_signature()
        if signature != base_signature:
            differing = sorted(
                key
                for key in signature.keys() | base_signature.keys()
                if signature.get(key) != base_signature.get(key)
            )
            raise ValueError(
                "DPA4 parameter sharing requires identical structural parameters; "
                f"they differ in {differing}"
            )
        if self.use_spin is not None and (
            base_class.use_spin is None or base_class.spin_mode != self.spin_mode
        ):
            raise ValueError(
                "a native-spin branch shares the spin layers of its base, the "
                "first branch sharing the descriptor; list a native-spin branch "
                "of the same spin mode first"
            )
        if self.density_floor is not None and not resume:
            base_class._merge_envelope_mass(self, model_prob)
        for name in self._SHARED_ATTRIBUTES:
            member = getattr(self, name, None)
            if member is None:
                continue
            if name in self._SPIN_ADAPTED_ATTRIBUTES:
                member.share_params(getattr(base_class, name))
            else:
                setattr(self, name, getattr(base_class, name))

    def structure_signature(self) -> dict[str, Any]:
        """Configuration that must agree between sharing replicas.

        The native-spin switches are left out: the replica of a spin-free task
        shares the spin-capable modules of its base and never passes moments,
        so the spin paths stay inactive for it. The seed is left out as well.
        """
        config = self._config()
        for key in ("use_spin", "spin_mode", "seed"):
            config.pop(key, None)
        return config

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Receive the statistics (distance, max_nbor_size and env_mat_range) of the training data.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        raise NotImplementedError("Compression is unsupported for SeZM.")

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        raise NotImplementedError("change_type_map is not supported for SeZM")

    def reinit_exclude(
        self, exclude_types: list[tuple[int, int]] | None = None
    ) -> None:
        if exclude_types is None:
            exclude_types = []
        self.exclude_types = exclude_types
        self.emask = PairExcludeMask(self.ntypes, exclude_types=exclude_types)

    # =========================================================================
    # Statistics interface (interface compatibility only)
    # -------------------------------------------------------------------------
    # SeZM uses EquivariantRMSNorm inside blocks for feature normalization,
    # so mean/stddev are NOT used in forward(). These methods are kept for:
    #   1. Interface compatibility with BaseDescriptor
    #   2. Consistent serialization format (davg/dstd in checkpoint)
    # =========================================================================

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Set mean and stddev (interface compatibility, not used in forward)."""
        self.mean = mean
        self.stddev = stddev

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Get mean and stddev (interface compatibility, not used in forward)."""
        return self.mean, self.stddev

    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: DPPath | None = None,
    ) -> None:
        """
        Measure the mean envelope mass that sets the density floor.

        With ``density_floor`` set, the mean envelope mass of the sampled
        neighborhoods at every block cutoff is stored, and the attention null
        mass of every block starts at its floor. Without it the descriptor has
        no data statistics: ``mean`` and ``stddev`` stay at zero and one.

        Parameters
        ----------
        merged : Callable[[], list[dict]] or list[dict]
            Sampled systems, or a lazy callable that returns them.
        path : DPPath or None
            Statistics file. A stored measurement for the same cutoffs and
            envelope is read back; a new one is written.
        """
        if self.density_floor is None:
            return
        mass, count = load_or_measure_envelope_mass(
            merged,
            path,
            radii=self.block_rcut,
            exponent=self.edge_envelope.p,
            ntypes=self.ntypes,
            exclude_types=self.exclude_types,
        )
        store_envelope_mass(self, mass, count)
        self._init_null_masses()

    def _init_null_masses(self) -> None:
        """Start the attention null mass of every block at its density floor."""
        for block, radius in zip(self.blocks, self.block_rcut, strict=False):
            null_mass = block.so2_conv.adamw_attn_z_bias_raw
            if null_mass is not None:
                null_mass[...] = inverse_softplus(float(self._density_floor(radius)))

    def _merge_envelope_mass(self, replica: DescrptDPA4, weight: float) -> None:
        """
        Merge the envelope mass measured by a sharing replica into this one.

        The masses average over the atoms each descriptor measured, the atoms
        of the replica weighted by its sampling probability relative to this
        descriptor, as the shared statistics of other descriptors; the null
        masses then start at the merged floor.
        """
        merge_envelope_mass(self, replica, weight)
        self._init_null_masses()

    def _variables(self) -> dict[str, np.ndarray]:
        """Variables keyed by the pt ``state_dict`` key names."""
        variables: dict[str, np.ndarray] = {}
        # === Descriptor-level version and statistics buffers ===
        variables["version_tensor"] = np.asarray(self.version, dtype=np.float64)
        variables["mean"] = to_numpy_array(self.mean)
        if self.density_floor is not None:
            variables["envelope_mass"] = to_numpy_array(self.envelope_mass)
        variables["stddev"] = to_numpy_array(self.stddev)
        # === Type embedding (always present) ===
        for key, value in self.type_embedding.serialize()["@variables"].items():
            variables[f"type_embedding.{key}"] = value
        # === Frame charge/spin embedding (optional) ===
        if self.add_chg_spin_ebd:
            for key, value in self.charge_spin_embedding.serialize()[
                "@variables"
            ].items():
                variables[f"charge_spin_embedding.{key}"] = value
        # === Native per-atom spin embedding (optional) ===
        if self.spin_embedding is not None:
            for key, value in self.spin_embedding.serialize()["@variables"].items():
                variables[f"spin_embedding.{key}"] = value
        # === Environment FiLM stack (optional) ===
        if self.use_env_seed:
            for key, value in self.env_seed_embedding.serialize()["@variables"].items():
                variables[f"env_seed_embedding.{key}"] = value
            if self.film_norm:
                for key, value in self.film_scale_norm.serialize()[
                    "@variables"
                ].items():
                    variables[f"film_scale_norm.{key}"] = value
                for key, value in self.film_shift_norm.serialize()[
                    "@variables"
                ].items():
                    variables[f"film_shift_norm.{key}"] = value
            variables["film_scale_strength_log"] = to_numpy_array(
                self.film_scale_strength_log
            )
            variables["film_shift_strength_log"] = to_numpy_array(
                self.film_shift_strength_log
            )
        # === Radial basis and shared radial embedding ===
        for key, value in self.radial_basis.serialize()["@variables"].items():
            variables[f"radial_basis.{key}"] = value
        for key, value in self.radial_embedding.serialize()["@variables"].items():
            variables[f"radial_embedding.net.{key}"] = value
        # === Wigner-D static buffers ===
        # The Wigner-D index/sign tables are derived constants with no trainable
        # parameters. They are emitted to keep the ``state_dict`` key set complete
        # and are rebuilt at construction on load (see ``_load_variables``).
        variables["wigner_calc.l1_perm"] = to_numpy_array(self.wigner_calc.l1_perm)
        variables["wigner_calc.l1_sign_outer"] = to_numpy_array(
            self.wigner_calc.l1_sign_outer
        )
        if self.gie_zonal_wigner_calc is not None:
            variables["gie_zonal_wigner_calc.l1_perm"] = to_numpy_array(
                self.gie_zonal_wigner_calc.l1_perm
            )
            variables["gie_zonal_wigner_calc.l1_sign_outer"] = to_numpy_array(
                self.gie_zonal_wigner_calc.l1_sign_outer
            )
        # === Geometric initial embedding index buffers (optional) ===
        if self.use_gie:
            variables["gie.non_scalar_row_index"] = to_numpy_array(
                self.gie.non_scalar_row_index
            )
            variables["gie.zonal_m0_col_index_for_row"] = to_numpy_array(
                self.gie.zonal_m0_col_index_for_row
            )
            variables["gie.radial_slot_index_for_row"] = to_numpy_array(
                self.gie.radial_slot_index_for_row
            )
        # === Interaction blocks ===
        for i, block in enumerate(self.blocks):
            for key, value in block._variables().items():
                variables[f"blocks.{i}.{key}"] = value
        # === Descriptor-level attention residuals (optional, mutually exclusive) ===
        if self.use_full_attn_res:
            for key, value in self.final_full_attn_res.serialize()[
                "@variables"
            ].items():
                variables[f"final_full_attn_res.{key}"] = value
        if self.use_block_attn_res:
            for key, value in self.final_block_attn_res.serialize()[
                "@variables"
            ].items():
                variables[f"final_block_attn_res.{key}"] = value
        # === Read-out normalization and pre-layers (optional) ===
        if self.readout_norm is not None:
            for key, value in self.readout_norm.serialize()["@variables"].items():
                variables[f"readout_norm.{key}"] = value
        for i, layer in enumerate(self.readout_pre_layers):
            for key, value in layer._variables().items():
                variables[f"readout_pre_layers.{i}.{key}"] = value
        # === Output FFN ===
        for key, value in self.output_ffn._variables().items():
            variables[f"output_ffn.{key}"] = value
        # === Task increments and router of the MoE (optional) ===
        variables.update(self._task_and_router_variables())
        # === Contact record and data edges (bridged descriptors only) ===
        if self.contact_clamp is not None:
            for name in ("edges", "contacts"):
                variables[f"contact_clamp.{name}"] = to_numpy_array(
                    getattr(self.contact_clamp, name)
                ).astype(np.float64)
        return variables

    def _load_variables(self, variables: dict[str, np.ndarray]) -> None:
        """Load variables keyed by the pt ``state_dict`` key names."""

        def take_prefix(prefix: str) -> dict[str, np.ndarray]:
            return {
                key[len(prefix) :]: value
                for key, value in variables.items()
                if key.startswith(prefix)
            }

        def load(module: Any, prefix: str) -> Any:
            data = module.serialize()
            data["@variables"] = take_prefix(prefix)
            return type(module).deserialize(data)

        prec = PRECISION_DICT[self.precision]
        compute_prec = PRECISION_DICT[self.compute_precision]
        # === Descriptor-level statistics buffers ===
        # ``version_tensor`` and the derived Wigner-D / GIE index tables are
        # transient: they are rebuilt at construction, so they are ignored here.
        self.mean = np.asarray(variables["mean"], dtype=prec)
        if self.density_floor is not None:
            self.envelope_mass = np.asarray(variables["envelope_mass"], dtype=prec)
        self.stddev = np.asarray(variables["stddev"], dtype=prec)
        # === Contact record and data edges (bridged descriptors only) ===
        # A record of an unbridged descriptor holds none, and its clamp keeps
        # the empty record and the covalent bond lengths it starts from.
        if self.contact_clamp is not None:
            for name in ("edges", "contacts"):
                key = f"contact_clamp.{name}"
                if key in variables:
                    setattr(
                        self.contact_clamp,
                        name,
                        np.asarray(variables[key], dtype=np.float64),
                    )
        # === Type embedding (always present) ===
        self.type_embedding = load(self.type_embedding, "type_embedding.")
        # === Frame charge/spin embedding (optional) ===
        if self.add_chg_spin_ebd:
            self.charge_spin_embedding = load(
                self.charge_spin_embedding, "charge_spin_embedding."
            )
        # === Native per-atom spin embedding (optional) ===
        if self.spin_embedding is not None:
            self.spin_embedding = load(self.spin_embedding, "spin_embedding.")
        # === Environment FiLM stack (optional) ===
        if self.use_env_seed:
            self.env_seed_embedding = load(
                self.env_seed_embedding, "env_seed_embedding."
            )
            if self.film_norm:
                self.film_scale_norm = load(self.film_scale_norm, "film_scale_norm.")
                self.film_shift_norm = load(self.film_shift_norm, "film_shift_norm.")
            self.film_scale_strength_log = np.asarray(
                variables["film_scale_strength_log"], dtype=compute_prec
            )
            self.film_shift_strength_log = np.asarray(
                variables["film_shift_strength_log"], dtype=compute_prec
            )
        # === Radial basis and shared radial embedding ===
        self.radial_basis = load(self.radial_basis, "radial_basis.")
        self.radial_embedding = load(self.radial_embedding, "radial_embedding.net.")
        # === Interaction blocks ===
        for i, block in enumerate(self.blocks):
            block._load_variables(take_prefix(f"blocks.{i}."))
        # === Descriptor-level attention residuals (optional, mutually exclusive) ===
        if self.use_full_attn_res:
            self.final_full_attn_res = load(
                self.final_full_attn_res, "final_full_attn_res."
            )
        if self.use_block_attn_res:
            self.final_block_attn_res = load(
                self.final_block_attn_res, "final_block_attn_res."
            )
        # === Read-out normalization and pre-layers (optional) ===
        if self.readout_norm is not None:
            self.readout_norm = load(self.readout_norm, "readout_norm.")
        for i, layer in enumerate(self.readout_pre_layers):
            layer._load_variables(take_prefix(f"readout_pre_layers.{i}."))
        # === Output FFN ===
        self.output_ffn._load_variables(take_prefix("output_ffn."))
        # === Task increments and router of the MoE (optional) ===
        self._load_task_and_router(variables)

    def _migrate_version(self, version: float) -> float:
        """Return the forward version for structurally compatible weights.

        Records before 1.1 retain their forward semantics. Later compatible
        records need no parameter transformation. Updating the version does
        not convert weights between different architectures.
        """
        if 1.1 <= version < self.LATEST_VERSION:
            return self.LATEST_VERSION
        return version

    def serialize(self) -> dict[str, Any]:
        return {
            "@class": "Descriptor",
            "type": "SeZM",
            "@version": self.version,
            "config": self._config(),
            "@variables": self._variables(),
            "env_mat": EnvMat(self.rcut, self.rcut, self.eps).serialize(),
        }

    def _config(self) -> dict[str, Any]:
        """Constructor arguments that rebuild this descriptor."""
        return {
            "ntypes": self.ntypes,
            "sel": self.sel,
            "rcut": (list(self.block_rcut) if self._variable_cutoffs else self.rcut),
            "env_exp": self.env_exp,
            "type_map": self.type_map,
            "lmax": self.lmax,
            "n_blocks": self.n_blocks,
            "l_schedule": self.l_schedule,
            "mmax": self.mmax,
            "kmax": self.kmax,
            "m_schedule": self.m_schedule,
            "extra_node_l": self.extra_node_l,
            "channels": self.channels,
            "basis_type": self.basis_type,
            "n_radial": self.n_radial,
            "radial_mlp": self.radial_mlp,
            "edge_norm": [
                self.radial_norm,
                self.film_norm,
                self.focus_norm,
            ],
            "density_floor": self.density_floor,
            "use_env_seed": self.use_env_seed,
            **(
                {"env_seed_embed_dim": self.env_seed_embed_dim}
                if self.env_seed_embed_dim != min(self.channels, 128)
                else {}
            ),
            "random_gamma": self.random_gamma,
            "use_amp": self.use_amp,
            "edge_cartesian": self.edge_cartesian,
            "node_cartesian": self.node_cartesian,
            "so2_norm": self.so2_norm,
            "mixing_layers": self.mixing_layers,
            "so2_attn_res": self.so2_attn_res_mode,
            "radial_so2_mode": self.radial_so2_mode,
            "radial_so2_rank": self.radial_so2_rank,
            "n_focus": self.n_focus,
            "focus_dim": self.focus_dim,
            "ffn_neurons": self.ffn_neurons,
            "grid_mlp": self.grid_mlp,
            "grid_branch": self.grid_branch,
            **({"use_element_prior": True} if self.use_element_prior else {}),
            "ffn_blocks": self.ffn_blocks,
            "layer_scale": self.layer_scale,
            "n_atten_head": self.n_atten_head,
            "atten_f_mix": self.atten_f_mix,
            "atten_v_proj": self.use_atten_v_proj,
            "atten_o_proj": self.use_atten_o_proj,
            "sandwich_norm": self.sandwich_norm,
            "full_attn_res": self.full_attn_res_mode,
            "block_attn_res": self.block_attn_res_mode,
            "s2_activation": self.s2_activation,
            "ffn_so3_grid": self.ffn_so3_grid,
            "node_wise_s2": self.node_wise_s2,
            "node_wise_so3": self.node_wise_so3,
            "message_node_s2": self.message_node_s2,
            "message_node_so3": self.message_node_so3,
            "so3_readout": self.so3_readout,
            "readout_kmax": self.readout_kmax,
            "readout_layers": self.readout_layers,
            "readout_norm": self.use_readout_norm,
            "lebedev_quadrature": self.lebedev_quadrature,
            "activation_function": self.activation_function,
            "glu_activation": self.glu_activation,
            "precision": np.dtype(PRECISION_DICT[self.precision]).name,
            "mlp_bias": self.mlp_bias,
            "exclude_types": self.exclude_types,
            "eps": self.eps,
            "trainable": self.trainable,
            "seed": self.seed,
            "contact_clamp": (
                None if self.contact_clamp is None else self.contact_clamp.inner
            ),
            "contact_support": (
                DEFAULT_SUPPORT
                if self.contact_clamp is None
                else self.contact_clamp.support
            ),
            "add_chg_spin_ebd": self.add_chg_spin_ebd,
            "default_chg_spin": self.default_chg_spin,
            "use_spin": self.use_spin,
            "parity": self.parity,
            "spin_mode": self.spin_mode,
            "moe": self.moe,
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> DescrptDPA4:
        data = data.copy()
        data_cls = data.pop("@class")
        if data_cls != "Descriptor":
            raise ValueError(f"Invalid class for DescrptDPA4: {data_cls}")
        type_val = data.pop("type")
        if type_val not in ("SeZM", "sezm", "dpa4"):
            raise ValueError(f"Invalid type for DescrptDPA4: {type_val}")
        version = float(data.pop("@version"))
        check_version_compatibility(version, cls.LATEST_VERSION, 1)
        config = data.pop("config").copy()
        variables = data.pop("@variables")
        data.pop("env_mat", None)
        config.pop("s2_grid_resolution", None)
        drop_retired_descriptor_options(config)
        obj = cls(**config)
        obj.version = obj._migrate_version(version)
        obj._load_variables(variables)
        return obj

    @classmethod
    def update_sel(
        cls,
        train_data: DeepmdDataSystem,
        type_map: list[str] | None,
        local_jdata: dict,
    ) -> tuple[dict, float | None]:
        """
        Update the selection and perform neighbor statistics.

        Parameters
        ----------
        train_data : DeepmdDataSystem
            Data used to do neighbor statistics.
        type_map : list[str] | None
            The name of each type of atoms.
        local_jdata : dict
            The local data refer to the current class.

        Returns
        -------
        dict
            The updated local data.
        float | None
            The minimum distance between two atoms.
        """
        local_jdata_cpy = local_jdata.copy()
        min_nbor_dist, sel = UpdateSel().update_one_sel(
            train_data,
            type_map,
            max(local_jdata_cpy["rcut"])
            if isinstance(local_jdata_cpy["rcut"], list)
            else local_jdata_cpy["rcut"],
            local_jdata_cpy["sel"],
            True,  # mixed_type=True for unified sel
        )
        local_jdata_cpy["sel"] = sel[0]
        return local_jdata_cpy, min_nbor_dist
