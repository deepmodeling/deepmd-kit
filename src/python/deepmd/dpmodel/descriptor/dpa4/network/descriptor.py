# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 maps atomic neighborhoods to invariant features for the fitting network.

Forces follow by differentiating the fitted energy. Each distinct cutoff has
one edge cache and radial projection. The first cutoff supplies the initial
node embeddings. Interaction blocks update the node state, and the readout
produces invariant features. Tensor heads can also request degree-one vectors.

Node features have shape (N, D_node, 1, C) with C channels and
D_node = (l_schedule[i] + extra_node_l + 1)**2 in block i. The focus axis
expands inside the edge convolution, where the reduced m-major layout has
shape (E, F, D_m_trunc, Cf) with F streams of width Cf.
"""

from __future__ import (
    annotations,
)

import functools
import math
from contextlib import (
    nullcontext,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np
import torch
from torch.nn import (
    ModuleList,
)

from deepmd.atomistic.charge_state import (
    CHARGE_STATE_WIDTH,
    validate_charge_state,
)
from deepmd.dpmodel.composition.models.spin_types import (
    validate_spin_mode,
)
from deepmd.dpmodel.conditions.charge_state import (
    canonicalize_charge_spin,
)
from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
    get_promoted_dtype,
    get_xp_precision,
    precision_name,
)
from deepmd.dpmodel.definition.versions import (
    check_version_compatibility,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    EdgeCache,
    _edge_cache_from_arrays,
    edge_cache_to_dtype,
    restrict_edge_cache,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.radial_projection import (
    RadialMLP,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    attention_layout,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant import (
    norm,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.depth_attention import (
    DepthAttnRes,
    node_scalar,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    get_so3_dim_of_lmax,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    WignerDCalculator,
)
from deepmd.dpmodel.descriptor.dpa4.network import (
    embedding,
)
from deepmd.dpmodel.descriptor.dpa4.network.block import (
    SeZMInteractionBlock,
)
from deepmd.dpmodel.descriptor.dpa4.network.ffn import (
    EquivariantFFN,
)
from deepmd.dpmodel.descriptor.dpa4.network.functions import (
    ARRAY_FUNCTIONS,
    DPA4Functions,
)
from deepmd.dpmodel.descriptor.embedding import (
    radial,
    type_tables,
)
from deepmd.dpmodel.descriptor.representation.backbone import (
    BaseDescriptor,
)
from deepmd.dpmodel.descriptor.representation.features import (
    GraphFeatures,
    TypeEmbedding,
)
from deepmd.dpmodel.neighbor.environment.contact_clamp import (
    ContactClamp,
)
from deepmd.dpmodel.neighbor.environment.cutoff import (
    C3CutoffEnvelope,
    resolve_block_cutoffs,
)
from deepmd.dpmodel.neighbor.environment.matrix import (
    EnvMat,
)
from deepmd.dpmodel.neighbor.local.dense import (
    graph_from_dense_quartet,
)
from deepmd.dpmodel.neighbor.local.exclusions import (
    PairExclusions,
)
from deepmd.dpmodel.neighbor.local.graph import (
    apply_pair_exclusion,
    frame_id_from_n_node,
)
from deepmd.dpmodel.nn.experts.routing import (
    ExpertComponent,
    UnitRoute,
    expert_parameter_roles,
)
from deepmd.dpmodel.nn.layers.network import (
    resolve_swiglu_hidden_width,
)
from deepmd.dpmodel.nn.state.module import (
    set_buffer,
    set_parameter,
    share_parameters,
)
from deepmd.dpmodel.nn.state.parameters import (
    parameter_device,
    variables_with_prefix,
)
from deepmd.dpmodel.nn.state.seed import (
    child_seed,
)
from deepmd.dpmodel.nn.state.variables import (
    collect_module_variables,
    restore_module_variables,
    restore_weights,
)
from deepmd.dpmodel.options.descriptor.dpa4 import (
    DEFAULT_ENV_EXP,
    DEFAULT_RADIAL_MLP,
    DEFAULT_S2_ACTIVATION,
    DEFAULT_SANDWICH_NORM,
    DEFAULT_SEL,
    SO3_READOUT_MODES,
    normalize_mode,
    parse_depth_attn_res,
    radial_mixing,
    validate_dpa4_options,
)
from deepmd.dpmodel.options.model.short_range import (
    DEFAULT_SUPPORT,
    drop_retired_descriptor_options,
)
from deepmd.dpmodel.stats.envelope import (
    checked_envelope_mass,
    load_or_measure_envelope_mass,
    merge_envelope_mass,
    store_envelope_mass,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )
    from deepmd.dpmodel.neighbor.local.ownership import (
        RowExchange,
    )
    from deepmd.dpmodel.nn.experts.routing import (
        ExpertCondition,
    )
    from deepmd.dpmodel.stats.samples import (
        StatCache,
    )
    from deepmd.tensors.array_api import (
        Array,
    )


def _integer(name: str, value: int) -> int:
    """Reject truncation of fractional widths, degrees and depths."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"`{name}` must be an integer, got {value!r}")
    return int(value)


def _flag(name: str, value: bool) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"`{name}` must be a boolean, got {value!r}")
    return bool(value)


def _flags(
    name: str,
    value: list[bool],
    labels: tuple[str, ...],
) -> list[bool]:
    """Validate the length and type of positional flags."""
    if not isinstance(value, list) or len(value) != len(labels):
        raise ValueError(
            f"`{name}` must be a list[bool] of length {len(labels)}: "
            f"[{', '.join(labels)}]"
        )
    return [_flag(name, flag) for flag in value]


def _block_depths(
    name: str, value: int | list[int], count: int, minimum: int
) -> tuple[int | list[int], list[int]]:
    """Keep the configured scalar or list and resolve a depth for each block."""
    if not isinstance(value, (list, tuple)):
        depth = _integer(name, value)
        if depth < minimum:
            raise ValueError(f"`{name}` must be >= {minimum}")
        return depth, [depth] * count
    schedule = [_integer(name, depth) for depth in value]
    if len(schedule) != count:
        raise ValueError(
            f"`{name}` must be an integer or hold one entry per block, "
            f"got {len(schedule)} entries for {count} blocks"
        )
    if any(depth < minimum for depth in schedule):
        raise ValueError(f"`{name}` entries must be >= {minimum}")
    return schedule, schedule


@BaseDescriptor._register_builtin("dpa4")
class DescrptDPA4(ExpertComponent, BaseDescriptor):
    r"""
    DPA4 descriptor (Smooth Equivariant Zone-bridging Model).

    DPA4 stores the state of atom :math:`i` at layer :math:`l` as SO(3)
    coefficients :math:`\mathbf h_i^{(l,\ell,m)}`.  For an edge :math:`j\to i`,
    the SO(2) path rotates the source state into the local frame, applies
    an equivariant convolution and rotates the result back.

    .. math::

        \mathbf q_{ji}^{(l)} =
        \mathbf D(\hat{\mathbf r}_{ji})\mathbf h_j^{(l)},
        \qquad
        \mathbf m_{ji}^{(l)} =
        \mathbf D(\hat{\mathbf r}_{ji})^{\mathsf T}
        \operatorname{SO2Conv}\!\left(
        \mathbf q_{ji}^{(l)},\boldsymbol\rho_{ji}\right),

    where :math:`\mathbf D` maps global coefficients to the edge frame, and
    :math:`\boldsymbol\rho_{ji}` combines the radial embedding with the types
    of both endpoints. The message weights include the cutoff envelope.
    The equations omit channel projections and normalization. In the
    baseline residual path, the aggregated message is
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

    The AttnRes modes replace these baseline shortcuts with selective
    depth-wise aggregation before the SO(2) and/or FFN units.

    The readout maps the last node state to an invariant descriptor:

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

    Parameters
    ----------
    ntypes
        Number of element types.
    sel
        Selection counts retained for configuration and serialization.
        The graph includes every neighbor within the cutoff. Neighborhood
        normalization uses the cutoff envelope and density floor independently
        of ``sel``.
    rcut
        Cutoff radius in Å, or one radius per block in any order. The graph
        uses the largest radius; initial environment and geometric features
        use the first block's radius. Each smaller radius has a compact edge
        cache and its own envelopes and density floor. Without a measured
        density floor, the default scales as the cube of the cutoff ratio.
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
        Hidden widths of the radial network. Its final projection produces
        ``channels`` features for every degree through the initial node degree.
    edge_norm
        Channel RMSNorm on the radial hidden layers, environment-seed FiLM
        logits and focus scores. The edge envelope suppresses the aggregated
        contribution at the cutoff. A bool switches all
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
        one). The geometric normalization uses ``(m + f)^(-1/2)``, where
        ``m`` is the sum of the squared cutoff envelopes of an atom's neighbors.
        Each attention head adds ``softplus(b) + eps`` to its denominator.
        With a measured floor, ``softplus(b)`` starts at ``f`` and can change
        during training. :meth:`compute_input_stats` measures the mean mass
        ``m_bar`` at every block cutoff, so a block reads ``f = density_floor *
        m_bar``. A floor of the order of the training mass keeps a sparse
        neighborhood a small perturbation of the isolated atom, where a small
        floor hands a lone neighbor the weight of several bulk neighbors.
    use_env_seed
        Condition scalar type features on the local geometry through a
        learned scale and shift. A positive initial node degree also enables
        geometric initialization of nonscalar coefficients. Native spin
        requires this option to capture correlations with neighboring moments.
    random_gamma
        When enabled, each training pass samples an independent roll about
        the local +Z axis of each edge. Inference and Hessian-vector products
        use a fixed frame.
    edge_cartesian
        Select a global-frame Cartesian tensor product for degrees 1 and 2.
        It bypasses radial degree mixing and is incompatible with the
        node-wise and message-node grid products. Other degrees use SO(2).
    node_cartesian
        Per-node global-frame Cartesian rank-2 tensor product on the aggregated
        message, applied in every block whose message-passing degree is ``1`` or
        ``2``. Configured by a ``"<mode>:<layers>"`` string where ``mode`` is
        ``"default"`` (one-sided product) or ``"parity"`` (symmetrized product)
        and ``layers`` is the stack depth; a bare integer ``N`` is shorthand for
        ``"default:N"``, and ``"none"`` disables it. This choice is independent
        of ``edge_cartesian``. When active, parity forces the symmetrized product.
    lmax
        Maximum message degree when the schedule is absent or empty.
    l_schedule
        Message degree per block. A nonempty schedule fixes the block count
        and sets the initial node degree to its largest entry plus
        ``extra_node_l``. An empty schedule uses ``lmax + extra_node_l``.
        Blocks update coefficients through their own node degree, retaining
        higher degrees unchanged if a later block needs them. Rising schedules
        require both descriptor-level attention residuals to be disabled.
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
        Number of interaction blocks when ``l_schedule`` is absent. With zero
        blocks, the scalar or SO(3) readout operates on the initial features.
        The optional environment seed still supplies local geometry.
    so2_norm
        If True, apply intermediate ReducedEquivariantRMSNorm between SO(2) mixing layers.
        When False (default), no normalization is applied between layers.
    mixing_layers
        Number of learnable edge mixers, as an integer or one count per block.
        With zero mixers, SO(2) skips rotations only when ``radial_so2_mode``
        is ``"none"`` and no node-wise grid product is active. The Cartesian
        path still applies one edge tensor product. The node Cartesian stack
        has independent depth.
    so2_layers
        Alias for ``mixing_layers``. Supply only one name. Direct Python calls
        that supply both use ``so2_layers``.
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
        Zero selects an envelope-weighted sum normalized by the local
        envelope mass and floor. A positive count enables envelope-gated
        grouped softmax attention with an output-side head gate.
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
        Set a positive value to override the default width of
        ``min(channels, 128)``. The FiLM projection still produces two
        outputs per node channel.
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
        The first flag multiplies two intermediate SO(2) fields on the
        sphere. The second selects the block FFN's spherical grid operation.
        In both cases, scalar inputs gate all coefficients and add a
        SwiGLU term to the scalar output.
        S2-grid resolutions are resolved automatically per block. The
        SO(2) tensor-product grid uses the smallest even azimuthal count
        of at least ``2 * mmax + 4`` and strictly above ``3 * mmax``, with
        ``ceil_even(3 * lmax + 2)`` polar points. The FFN uses the larger
        dimension on both axes. Lebedev branches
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
        Number of residual FFNs in the readout. Scalar readout uses only
        the l=0 slice throughout. In SO(3) mode intermediate layers retain
        all degrees, and the final layer adds its scalar update to the
        scalar residual.
    readout_norm
        Apply equivariant RMS normalization before readout independently of
        the block normalization settings.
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
        Enable GLU in the FFN. The block FFN always uses GLU when either
        ``s2_activation[1]`` or ``ffn_so3_grid`` is enabled. The readout
        retains the configured value.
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
        :class:`~deepmd.dpmodel.neighbor.environment.contact_clamp.ContactClamp`), and it needs
        a ``type_map`` of element symbols.
    contact_support
        Rank, counted from the smallest, of the distinct per-frame shortest
        separation of a pair that becomes its data edge (see
        :class:`~deepmd.dpmodel.neighbor.environment.contact_clamp.ContactClamp`).
    add_chg_spin_ebd
        Shift scalar type embeddings by the frame charge and spin multiplicity.
    default_chg_spin
        Default ``[charge, multiplicity]`` pair when frame conditions are absent.
    use_spin
        Magnetic atom types, as one boolean per type. Nonmagnetic moments
        contribute zero to all spin contractions.
    spin_mode
        The exchange mode uses squared moment magnitudes and pairwise dot
        products. The orbit mode also uses the squares and product of the two
        bond projections. Both preserve global spin reversal.
    moe
        Mixture of experts (MoE) of the feed-forward networks of the
        interaction blocks and of the read-out (see
        :class:`~deepmd.dpmodel.nn.experts.linear.ExpertWeights`), as
        ``{"n_experts": K, "element": ..., "mat_prob": p, "router":
        {...}}`` with the defaults of
        :func:`~deepmd.dpmodel.nn.experts.configuration.normalize_moe`. Every map of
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
    The mean and stddev buffers are empty by default. Only the envelope mass
    enters neighborhood normalization when ``density_floor`` is configured.
    """

    manages_amp: ClassVar[bool] = True
    accepts_native_spin = True
    LATEST_VERSION: float = 1.5

    def __init__(
        self,
        ntypes: int,
        sel: list[int] | int | str = DEFAULT_SEL,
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
        super().__init__()
        if so2_layers is not None:
            mixing_layers = so2_layers
        self.version = float(self.LATEST_VERSION)
        if env_exp is None:
            env_exp = list(DEFAULT_ENV_EXP)
        if not isinstance(env_exp, (list, tuple)):
            self.env_exp = _integer("env_exp", env_exp)
            edge_env_exp = self.env_exp
        else:
            if len(env_exp) != 2:
                raise ValueError(
                    "`env_exp` must be an integer or a list of two integers: "
                    "[rbf_env_exp, edge_env_exp]"
                )
            self.env_exp = [_integer("env_exp", x) for x in env_exp]
            edge_env_exp = self.env_exp[1]
        # Ratio of the neighborhood-normalization floor to the measured mean
        # envelope mass of the training data (``_density_floor``).
        if density_floor is not None and not 0.0 < density_floor < math.inf:
            raise ValueError(
                f"`density_floor` must be positive and finite, got {density_floor}"
            )
        self.density_floor = None if density_floor is None else float(density_floor)

        self.ntypes = _integer("ntypes", ntypes)
        self.type_map = None if type_map is None else list(type_map)
        if self.type_map is not None and len(self.type_map) != self.ntypes:
            raise ValueError(
                f"`type_map` holds {len(self.type_map)} elements for {self.ntypes} types"
            )
        # Numeric selection metadata is retained for model records. A full
        # neighborhood has no capacity to infer from an automatic setting.
        if isinstance(sel, str):
            from deepmd.dpmodel.neighbor.local.capacity import (
                parse_auto_sel_ratio,
            )

            parse_auto_sel_ratio(sel)
            sel = DEFAULT_SEL
        self.sel = [
            _integer("sel", count)
            for count in (sel if isinstance(sel, (list, tuple)) else [sel])
        ]

        self.channels = _integer("channels", channels)
        self.n_focus = _integer("n_focus", n_focus)
        self.focus_dim = _integer("focus_dim", focus_dim)
        self.basis_type = str(basis_type).lower()
        self.n_radial = _integer("n_radial", n_radial)
        if radial_mlp is None:
            radial_mlp = list(DEFAULT_RADIAL_MLP)
        self.radial_mlp = [
            _integer("radial_mlp", x) or self.channels for x in radial_mlp
        ]
        if isinstance(edge_norm, bool):
            edge_norm = [edge_norm] * 3
        elif isinstance(edge_norm, tuple):
            edge_norm = list(edge_norm)
        self.radial_norm, self.film_norm, self.focus_norm = _flags(
            "edge_norm", edge_norm, ("radial", "film", "focus")
        )
        if sandwich_norm is None:
            sandwich_norm = list(DEFAULT_SANDWICH_NORM)
        elif isinstance(sandwich_norm, tuple):
            sandwich_norm = list(sandwich_norm)
        self.sandwich_norm = _flags(
            "sandwich_norm",
            sandwich_norm,
            ("so2_pre", "so2_post", "ffn_pre", "ffn_post"),
        )
        so2_pre_norm, so2_post_norm, ffn_pre_norm, ffn_post_norm = self.sandwich_norm
        self.s2_activation = _flags(
            "s2_activation",
            list(DEFAULT_S2_ACTIVATION) if s2_activation is None else s2_activation,
            ("so2_activation", "ffn_activation"),
        )
        self.ffn_so3_grid = _flag("ffn_so3_grid", ffn_so3_grid)
        self.node_wise_s2 = _flag("node_wise_s2", node_wise_s2)
        self.node_wise_so3 = _flag("node_wise_so3", node_wise_so3)
        self.message_node_s2 = _flag("message_node_s2", message_node_s2)
        self.message_node_so3 = _flag("message_node_so3", message_node_so3)
        self.so3_readout = normalize_mode("so3_readout", so3_readout, SO3_READOUT_MODES)
        self.readout_layers = _integer("readout_layers", readout_layers)
        self.use_readout_norm = _flag("readout_norm", readout_norm)
        if self.readout_layers < 1:
            raise ValueError("`readout_layers` must be >= 1")
        self.readout_kmax = (
            None if readout_kmax is None else _integer("readout_kmax", readout_kmax)
        )
        if self.readout_kmax is not None and self.readout_kmax < 0:
            raise ValueError(f"`readout_kmax` must be non-negative, got {readout_kmax}")
        if lebedev_quadrature is None:
            lebedev_quadrature = [True, True]
        elif isinstance(lebedev_quadrature, bool):
            lebedev_quadrature = [lebedev_quadrature, lebedev_quadrature]
        self.lebedev_quadrature = _flags(
            "lebedev_quadrature",
            lebedev_quadrature,
            ("so2_quadrature", "ffn_quadrature"),
        )
        self.activation_function = str(activation_function)
        self.glu_activation = _flag("glu_activation", glu_activation)

        # === Split effective activation config by branch ===
        so2_s2_activation, ffn_s2_activation = self.s2_activation
        ffn_s2_activation = ffn_s2_activation and not self.ffn_so3_grid
        so2_lebedev_quadrature, ffn_lebedev_quadrature = self.lebedev_quadrature
        so2_activation_function = (
            "silu" if so2_s2_activation else self.activation_function
        )
        ffn_activation_function = (
            "silu" if ffn_s2_activation else self.activation_function
        )
        ffn_glu_activation = (
            ffn_s2_activation or self.ffn_so3_grid or self.glu_activation
        )
        self.precision = precision_name(str(precision))
        self.compute_precision = str(
            np.dtype(get_promoted_dtype(PRECISION_DICT[self.precision])).name
        )
        self.eps = float(eps)
        # The squared radius floor enters the geometry in compute precision.
        with np.errstate(over="ignore", under="ignore"):
            squared_floor = PRECISION_DICT[self.compute_precision](self.eps * self.eps)
        if not (self.eps > 0 and 0 < squared_floor < math.inf):
            raise ValueError(
                f"`eps` must be positive with a finite, nonzero square in "
                f"{self.compute_precision}, got {eps}"
            )
        self.mlp_bias = _flag("mlp_bias", mlp_bias)
        self.layer_scale = _flag("layer_scale", layer_scale)
        self.trainable = _flag("trainable", trainable)
        self.seed = seed
        self.random_gamma = _flag("random_gamma", random_gamma)
        self.edge_cartesian = _flag("edge_cartesian", edge_cartesian)
        self.node_cartesian = str(node_cartesian)
        self.add_chg_spin_ebd = _flag("add_chg_spin_ebd", add_chg_spin_ebd)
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
        self.use_spin = (
            None if use_spin is None else [_flag("use_spin", flag) for flag in use_spin]
        )
        self.parity = _flag("parity", parity) or self.use_spin is not None
        self.spin_mode = validate_spin_mode(spin_mode)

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
                self.type_map, inner=contact_clamp, support=contact_support
            )
        )

        # === Env seed parameters ===
        self.use_env_seed = _flag("use_env_seed", use_env_seed)
        if self.use_spin is not None and not self.use_env_seed:
            raise ValueError(
                "Native spin requires use_env_seed=True for neighbor spin correlations."
            )
        env_seed_embed_dim = _integer("env_seed_embed_dim", env_seed_embed_dim)
        if env_seed_embed_dim < 0:
            raise ValueError("env_seed_embed_dim must be non-negative")
        self.env_seed_embed_dim = env_seed_embed_dim or min(self.channels, 128)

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
            set_buffer(
                self,
                "envelope_mass",
                checked_envelope_mass(
                    np.ones(len(self.block_rcut), dtype=np.float64),
                    self.density_floor,
                    dtype=PRECISION_DICT[self.compute_precision],
                    size=len(self.block_rcut),
                ),
            )
            # Number of atoms the measured mass averages; it weights the masses
            # of replicas merged by ``share_params``.
            self.envelope_count = 0.0
        self.kmax = _integer("kmax", kmax)
        if self.kmax < 0:
            raise ValueError("`kmax` must be non-negative")
        if self.kmax > self.lmax:
            raise ValueError("`kmax` must be <= `lmax`")
        self._init_node_l_schedules(extra_node_l)
        self.rad_sizes_per_block = [degree + 1 for degree in self.l_schedule]

        self.so2_norm = _flag("so2_norm", so2_norm)
        self.mixing_layers, self.mixing_schedule = _block_depths(
            "mixing_layers", mixing_layers, self.n_blocks, 0
        )
        self.ffn_blocks, self.ffn_block_schedule = _block_depths(
            "ffn_blocks", ffn_blocks, self.n_blocks, 1
        )
        self.so2_attn_res_mode = normalize_mode("so2_attn_res", so2_attn_res)
        self.radial_so2_mode, self.radial_so2_rank = radial_mixing(
            radial_so2_mode, _integer("radial_so2_rank", radial_so2_rank)
        )
        self.ffn_neurons = _integer("ffn_neurons", ffn_neurons)
        block_ffn_neurons = self._resolve_ffn_neurons(
            self.ffn_neurons,
            glu_activation=ffn_glu_activation,
        )
        out_ffn_neurons = self._resolve_ffn_neurons(
            self.ffn_neurons,
            glu_activation=self.glu_activation,
        )
        self.grid_mlp = _flags(
            "grid_mlp",
            grid_mlp if isinstance(grid_mlp, list) else [grid_mlp] * 3,
            ("node_wise", "message_node", "ffn"),
        )
        if not isinstance(grid_branch, list):
            grid_branch = [grid_branch] * 3
        if len(grid_branch) != 3:
            raise ValueError(
                "`grid_branch` must be an int or a list[int] of length 3: "
                "[node_wise, message_node, ffn]"
            )
        self.grid_branch = [_integer("grid_branch", entry) for entry in grid_branch]
        if min(self.grid_branch) < 0:
            raise ValueError("`grid_branch` entries must be non-negative")
        node_wise_grid_mlp, message_node_grid_mlp, ffn_grid_mlp = self.grid_mlp
        node_wise_grid_branch, message_node_grid_branch, ffn_grid_branch = (
            self.grid_branch
        )
        self.use_element_prior = _flag("use_element_prior", use_element_prior)
        if self.use_element_prior:
            if not self.type_map:
                raise ValueError(
                    "`use_element_prior` reads the periodic table of the types, "
                    "so it needs a `type_map` of element symbols"
                )
        self.full_attn_res_mode, self.block_attn_res_mode = parse_depth_attn_res(
            full_attn_res, block_attn_res
        )
        self.use_full_attn_res = self.full_attn_res_mode != "none"
        self.use_block_attn_res = self.block_attn_res_mode != "none"
        if (self.use_full_attn_res or self.use_block_attn_res) and any(
            self.node_pass_dims[i] > self.node_ebed_dims[i]
            for i in range(self.n_blocks)
        ):
            raise ValueError(
                "An `l_schedule` whose degree rises after a block requires "
                "`full_attn_res` and `block_attn_res` to be 'none'; got "
                f"l_schedule={self.l_schedule}"
            )
        self.n_atten_head = _integer("n_atten_head", n_atten_head)
        self.atten_f_mix = _flag("atten_f_mix", atten_f_mix)
        self.use_atten_v_proj = _flag("atten_v_proj", atten_v_proj)
        self.use_atten_o_proj = _flag("atten_o_proj", atten_o_proj)
        if not self.n_blocks:
            attention_layout(
                self.channels,
                self.n_focus,
                self.focus_dim,
                self.n_atten_head,
                self.atten_f_mix,
            )

        # === Excluded type pairs ===
        self.emask = PairExclusions(
            self.ntypes, () if exclude_types is None else exclude_types
        )

        # === Type embedding ===
        self.type_embedding = type_tables.SeZMTypeEmbedding(
            ntypes=self.ntypes,
            embed_dim=self.channels,
            precision=self.compute_precision,  # force fp32+
            seed=seed_type_embedding,
            trainable=self.trainable,
            element_prior=self._make_element_prior(self.channels),
        )
        if self.add_chg_spin_ebd:
            self.charge_spin_embedding: embedding.ChargeSpinEmbedding | None = (
                embedding.ChargeSpinEmbedding(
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
            self.spin_embedding = embedding.SpinEmbedding(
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
            axis_dim, type_dim, hidden_dim = embedding.environment_widths(
                self.env_seed_embed_dim
            )
            self.env_seed_embedding: embedding.EnvironmentInitialEmbedding | None = (
                embedding.EnvironmentInitialEmbedding(
                    ntypes=self.ntypes,
                    n_radial=self.n_radial,
                    channels=self.channels,
                    embed_dim=self.env_seed_embed_dim,
                    axis_dim=axis_dim,
                    type_dim=type_dim,
                    hidden_dim=hidden_dim,
                    mlp_bias=self.mlp_bias,
                    activation_function=self.activation_function,
                    use_spin=self.use_spin,
                    precision=self.compute_precision,  # force fp32+
                    trainable=self.trainable,
                    seed=seed_env_seed,
                    element_prior=self._make_element_prior(type_dim),
                )
            )
            # The FiLM logits derive from the env-seed matrix D = envᵀenv, which
            # vanishes at rcut; normalizing them shares the radial network's
            # cutoff-smoothness issue, so ``edge_norm=False`` also drops these
            # norms (identity pass-through) to keep the FiLM scale/shift smooth.
            if self.film_norm:
                self.film_scale_norm = norm.ScalarRMSNorm(
                    channels=self.channels,
                    n_focus=1,
                    eps=self.eps,
                    precision=self.compute_precision,
                    trainable=self.trainable,
                )
                self.film_shift_norm = norm.ScalarRMSNorm(
                    channels=self.channels,
                    n_focus=1,
                    eps=self.eps,
                    precision=self.compute_precision,
                    trainable=self.trainable,
                )
            else:
                self.film_scale_norm = None
                self.film_shift_norm = None
            for name in ("film_scale_strength_log", "film_shift_strength_log"):
                set_parameter(
                    self,
                    name,
                    np.full(
                        (1,),
                        math.log(0.01),
                        dtype=PRECISION_DICT[self.compute_precision],
                    ),
                    trainable=self.trainable,
                )
        else:
            self.env_seed_embedding = None
            self.film_scale_norm = None
            self.film_shift_norm = None
            self.film_scale_strength_log = None
            self.film_shift_strength_log = None

        self.radial_basis = radial.RadialBasis(
            rcut=self.rcut,
            basis_type=self.basis_type,
            n_radial=self.n_radial,
            precision=self.compute_precision,  # force fp32+
            trainable=self.trainable,
            exponent=0 if isinstance(self.env_exp, int) else self.env_exp[0],
        )

        # The radial projection covers the largest node degree. The initial
        # embeddings use the first cutoff, and each block retains its own degrees.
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
        self.wigner_calc = WignerDCalculator(
            lmax=self.mp_init_lmax,
            eps=self.eps,
            precision=self.compute_precision,  # force fp32+
        )

        self.use_gie = self.use_env_seed and self.node_init_lmax > 0
        if self.use_gie:
            self.gie = embedding.GeometricInitialEmbedding(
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
                    edge_cartesian=self.edge_cartesian and l_b in (1, 2),
                    node_cartesian=self.node_cartesian if l_b in (1, 2) else "none",
                    ffn_neurons=block_ffn_neurons,
                    node_wise_grid_mlp=node_wise_grid_mlp,
                    node_wise_grid_branch=node_wise_grid_branch,
                    message_node_grid_mlp=message_node_grid_mlp,
                    message_node_grid_branch=message_node_grid_branch,
                    ffn_grid_mlp=ffn_grid_mlp,
                    ffn_grid_branch=ffn_grid_branch,
                    ffn_blocks=self.ffn_block_schedule[block_idx],
                    layer_scale=self.layer_scale,
                    full_attn_res=self.full_attn_res_mode,
                    block_attn_res=self.block_attn_res_mode,
                    so2_s2_activation=so2_s2_activation,
                    node_wise_s2=self.node_wise_s2,
                    node_wise_so3=self.node_wise_so3,
                    message_node_s2=self.message_node_s2,
                    message_node_so3=self.message_node_so3,
                    ffn_s2_activation=ffn_s2_activation,
                    ffn_so3_grid=self.ffn_so3_grid,
                    kmax=k_b,
                    so2_lebedev_quadrature=so2_lebedev_quadrature,
                    ffn_lebedev_quadrature=ffn_lebedev_quadrature,
                    n_atten_head=self.n_atten_head,
                    atten_null_mass=self._initial_null_mass(block_idx),
                    atten_f_mix=self.atten_f_mix,
                    atten_v_proj=self.use_atten_v_proj,
                    atten_o_proj=self.use_atten_o_proj,
                    so2_pre_norm=so2_pre_norm,
                    so2_post_norm=so2_post_norm,
                    so2_post_norm_eps=1.0e-5 if self.radial_norm else 1.0,
                    so2_activation_function=so2_activation_function,
                    ffn_pre_norm=ffn_pre_norm,
                    ffn_post_norm=ffn_post_norm,
                    ffn_activation_function=ffn_activation_function,
                    ffn_glu_activation=ffn_glu_activation,
                    mlp_bias=self.mlp_bias,
                    eps=self.eps,
                    precision=self.precision,
                    experts=experts,
                    seed=child_seed(seed_blocks, block_idx),
                    trainable=self.trainable,
                )
            )
        self.blocks = ModuleList(blocks)
        self._need_full_wigner = any(
            block.so2_conv.needs_local_frame for block in self.blocks
        )

        # === Optional descriptor-level attention residuals ===
        self.final_full_attn_res = self._final_attention(
            self.full_attn_res_mode, seed_full_attn
        )
        self.final_block_attn_res = self._final_attention(
            self.block_attn_res_mode, seed_block_attn
        )

        # === Residual readout ===
        # The final output layer retains its own checkpoint name and seed.
        readout_ffn_kwargs = {
            "lmax": 0 if self.so3_readout == "none" else self.node_readout_lmax,
            "channels": self.channels,
            "hidden_channels": out_ffn_neurons,
            "kmax": min(
                self.kmax if self.readout_kmax is None else self.readout_kmax,
                self.node_readout_lmax,
            ),
            "grid_mlp": self.so3_readout == "mlp",
            "grid_branch": 0,
            "precision": self.compute_precision,
            "s2_activation": False,
            "ffn_so3_grid": self.so3_readout != "none",
            "activation_function": self.activation_function,
            "glu_activation": self.glu_activation,
            "mlp_bias": self.mlp_bias,
            "experts": experts,
            "trainable": self.trainable,
        }
        # Intermediate tensors preserve natural parity. The final quadratic
        # Haar scalar pairs equal degrees and is intrinsically inversion-even,
        # so its fused evaluation needs no full-tensor parity projection.
        self.readout_pre_layers = ModuleList(
            [
                EquivariantFFN(
                    **readout_ffn_kwargs,
                    parity=self.parity,
                    seed=child_seed(seed_out, layer_index),
                )
                for layer_index in range(self.readout_layers - 1)
            ],
        )
        self.output_ffn = EquivariantFFN(**readout_ffn_kwargs, seed=seed_out)
        self.readout_norm = (
            norm.EquivariantRMSNorm(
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

        # The record stores empty mean and stddev buffers by default. Only
        # envelope_mass enters normalization when density_floor is set.
        self.set_stat_mean_and_stddev(
            np.zeros(0, dtype=PRECISION_DICT[self.precision]),
            np.ones(0, dtype=PRECISION_DICT[self.precision]),
        )

        self.register_buffer(
            "version_tensor",
            torch.tensor(self.version, dtype=torch.float64, device=parameter_device()),
        )
        self._widest_block_index = (
            self.l_schedule.index(self.lmax) if self.l_schedule else 0
        )

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        mapping: Array | None = None,
        comm_dict: RowExchange | None = None,
        fparam: Array | None = None,
        charge_spin: Array | None = None,
        spin: Array | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[
        Array,
        Array | None,
        Array | None,
        Array | None,
        Array | None,
    ]:
        """
        Adapt an explicit neighbor tensor to the graph equations.

        This descriptor interface accepts a complete neighborhood padded
        to a common width. Model evaluation uses :meth:`call_graph` directly
        and never sizes a neighbor tensor from ``sel``.

        Parameters
        ----------
        coord_ext
            Extended coordinates of atoms with shape (nf, nall*3) or (nf, nall, 3) in Å.
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor list with shape (nf, nloc, nnei).
        mapping
            Owner indices with shape (nf, nall). Omit the mapping only when
            all atoms are local (nall == nloc).
        comm_dict
            Cross-rank communication requires :meth:`call_graph`.
        fparam
            DPA4 ignores frame parameters supplied through this argument.
        charge_spin
            Frame charge and multiplicity pairs with shape (nf, 2).
        spin
            Spin vectors of the local atoms with shape (nf * nloc, 3).

        Returns
        -------
        descriptor
            Invariant features with shape (nf, nloc, dim_out).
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
        if comm_dict is not None:
            raise NotImplementedError(
                "The dense input to DPA4.call cannot exchange halo features. "
                "Use call_graph with comm_dict for multi-rank inference."
            )
        xp = array_api_compat.array_namespace(coord_ext, atype_ext)
        if coord_ext.ndim not in (2, 3):
            raise ValueError("coord_ext must have shape (nf, nall*3) or (nf, nall, 3)")
        # Form the displacement before any narrowing to the model precision.
        # Rounding both endpoints first can erase a bond far from the origin.
        dtype = xp.result_type(
            coord_ext.dtype, get_xp_precision(xp, self.compute_precision)
        )
        graph, atype_flat = graph_from_dense_quartet(
            xp.astype(coord_ext, dtype, copy=False),
            atype_ext,
            nlist,
            mapping,
        )
        features = self.call_graph(
            graph, atype_flat, charge_spin=charge_spin, spin=spin, functions=functions
        )
        nf, nloc, _ = nlist.shape
        descriptor = xp.reshape(features.invariant, (nf, nloc, self.get_dim_out()))
        return descriptor, None, None, None, None

    @property
    def geometry_precision(self) -> str:
        """Precision of the edge vectors entering the equivariant basis."""
        return self.compute_precision

    def graph_output_dtype(self, xp: Any, edge_dtype: Any) -> Any:
        """The invariant readout uses the global floating-point precision."""
        return get_xp_precision(xp, "global")

    def get_l1_channels(self) -> int:
        """Number of Cartesian vector channels on each output node."""
        return self.channels if self.node_readout_lmax >= 1 else 0

    def call_graph(
        self,
        graph: NeighborGraph,
        atype: Array,
        type_embedding: Array | None = None,
        comm_dict: RowExchange | None = None,
        spin: Array | None = None,
        charge_spin: Array | None = None,
        condition: ExpertCondition | None = None,
        return_l1: bool = False,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> GraphFeatures:
        """Graph-native descriptor forward on the flat node axis.

        Parameters
        ----------
        graph
            Edge displacements and validity mask over the flat node axis,
            including any halo or isolated reference nodes.
        atype
            Flat node types with shape (N,).
        type_embedding
            DPA4 computes type embeddings from ``atype`` and ignores this argument.
        comm_dict
            Exchange of halo rows after the endpoint projection, with an
            adjoint returning each image contribution to its owner.
        spin
            Optional per-node moments with shape (N, 3). On-site magnitudes
            shift scalar type embeddings, pair invariants modulate the radial
            basis, and the environment seed contracts neighbor spin densities.
        charge_spin
            Frame charge and spin multiplicity with shape (nf, 2). A single
            pair broadcasts to all frames. When omitted, the descriptor uses
            ``default_chg_spin``. The counts in ``graph.n_node`` assign each node
            to its frame, including frames of unequal size.
        condition
            Conditions of the frames of the nodes, which an MoE descriptor
            reads (see :meth:`has_experts`); required with a router and
            unused without MoE.
        return_l1
            Include the Cartesian degree-one channels of the final node state.

        Returns
        -------
        GraphFeatures
            Invariant features with shape (N, dim_out) in global precision.
            Requested Cartesian vectors have shape (N, 3, channels) and retain
            the precision of the final node state.
        """
        n_nodes = atype.shape[0]
        if self.charge_spin_embedding is not None:
            charge_spin = canonicalize_charge_spin(
                charge_spin,
                self.default_chg_spin,
                nf=graph.n_node.shape[0],
                ref=graph.edge_vec,
            )
        x_scalar, latent = self._run_graph(
            graph,
            atype,
            charge_spin=charge_spin,
            spin=spin,
            comm_dict=comm_dict,
            condition=condition,
            functions=functions,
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
        charge_spin: Array | None = None,
        spin: Array | None = None,
        comm_dict: RowExchange | None = None,
        condition: ExpertCondition | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> tuple[Array, Array]:
        """Evaluate the invariant readout and packed multipoles on the graph.

        The descriptor adds its pair exclusions to the model mask before
        building the edge caches. The scalar result has shape (N, 1, 1, C)
        in global precision. The final node state has shape (N, D, 1, C)
        in block precision.
        """
        # === Step 1. Select descriptor edges ===
        graph = apply_pair_exclusion(graph, atype_flat, self.emask)
        edge_index = graph.edge_index
        edge_vec = graph.edge_vec
        edge_mask = graph.edge_mask

        xp = array_api_compat.array_namespace(edge_vec)
        device = edge_vec.device

        # === Step 2. Type embedding (l=0) ===
        type_ebed = xp.reshape(
            self.type_embedding(atype_flat), (-1, self.channels)
        )  # (N, C)
        if self.charge_spin_embedding is not None:
            frame_id = frame_id_from_n_node(graph.n_node, n_total=type_ebed.shape[0])
            charge_spin = xp.astype(charge_spin, type_ebed.dtype)
            type_ebed = self._apply_charge_spin_embedding(
                type_ebed, charge_spin, frame_id
            )
        n_nodes = type_ebed.shape[0]

        # Native spin conditions the scalar type features on moment magnitude.
        if self.spin_embedding is not None and spin is not None:
            type_ebed = self._apply_spin_embedding(
                type_ebed, spin, atype_flat, n_nodes=n_nodes
            )

        # === Step 3. Geometry at the largest cutoff ===
        random_gamma = self.random_gamma and self.training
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
        edge_cache = self._edge_geometry(
            graph,
            exchange_sources=comm_dict is not None and self.has_message_passing(),
            type_ebed=type_ebed,
            edge_index=edge_index,
            edge_vec=edge_vec,
            edge_mask=edge_mask,
            compute_dtype=compute_dtype,
            eps=self.eps,
            deg_norm_floor=self._density_floor(self.rcut),
            variable_cutoffs=self._variable_cutoffs,
            read_distance=read_distance,
            edge_envelope=self.edge_envelope,
            radial_basis=self.radial_basis,
            random_gamma=random_gamma,
            need_quaternion=self.use_gie or self._need_full_wigner,
            gamma=functions.roll_angles(edge_vec)
            if random_gamma and functions.roll_angles is not None
            else None,
            functions=functions,
        )

        # === Step 4. Initial features at the first cutoff ===
        by_cutoff = self._cutoff_features(edge_cache, atype_flat, spin)
        edge_cache, radial_feat = by_cutoff[self.block_rcut[0]]
        scalar = type_ebed

        # === Step 5. Condition the scalar channels on the local environment ===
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
            scalar = type_ebed * scale + shift
        elif not self.blocks:
            scalar = type_ebed + xp.astype(graph.zero_edge_response(), type_ebed.dtype)

        # === Step 6. Build backbone l=0 features ===
        x = xp.concat(
            [
                xp.reshape(scalar, (n_nodes, 1, 1, self.channels)),
                xp.zeros(
                    (n_nodes, self.node_init_dim - 1, 1, self.channels),
                    dtype=type_ebed.dtype,
                    device=device,
                ),
            ],
            axis=1,
        )  # (N, D, 1, C)

        # === Step 7. Geometric initialization of the nonscalar channels ===
        if self.use_gie:
            assert radial_feat is not None
            zonal_coupling = self._build_gie_zonal_coupling(
                edge_cache, functions=functions
            )
            x = (
                x
                + functions.apply(
                    self.gie,
                    n_nodes=n_nodes,
                    edge_cache=edge_cache,
                    radial_feat=radial_feat[:, 1:, :],
                    zonal_coupling=zonal_coupling,
                )[:, :, None, :]
            )

        # === Step 8. Combine radial and type features in block precision ===
        dtype = get_xp_precision(xp, self.precision)
        x = xp.astype(x, dtype, copy=False)
        routes = self._expert_route(atype_flat, condition)
        if self.blocks:
            for radius, (cache, radial) in by_cutoff.items():
                assert radial is not None
                block_cache = edge_cache_to_dtype(cache, dtype)
                features = (
                    xp.astype(radial, dtype, copy=False)
                    + block_cache.edge_type_feat[:, None, :]
                )
                by_cutoff[radius] = block_cache, features
            block_dtype = (
                functions.autocast_dtype(self.training)
                if functions.autocast_dtype is not None
                else None
            )
            with (
                torch.autocast("cuda", dtype=block_dtype)
                if block_dtype is not None and x.is_cuda
                else nullcontext()
            ):
                x = self._forward_blocks(
                    x,
                    by_cutoff,
                    comm_dict=comm_dict,
                    unit_routes=routes,
                    functions=functions,
                )

        # === Step 9. Scalar readout in graph node order ===
        readout_routes = None if routes is None else routes[-self.readout_layers :]
        x_scalar = self._apply_readout(x, n_nodes, readout_routes, functions=functions)
        output_dtype = self.graph_output_dtype(xp, graph.edge_vec.dtype)
        return xp.astype(x_scalar, output_dtype), x

    def _edge_geometry(
        self,
        graph: NeighborGraph,
        *,
        edge_vec: Array,
        exchange_sources: bool,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
        **kwargs: Any,
    ) -> EdgeCache:
        """Construct edge geometry with dense rotations for local-frame messages."""
        if functions.geometry is not None:
            return functions.geometry(
                self,
                graph,
                edge_vec=edge_vec,
                functions=functions,
                exchange_sources=exchange_sources,
                **kwargs,
            )
        return _edge_cache_from_arrays(
            edge_vec=edge_vec,
            wigner_calc=self.wigner_calc if self._need_full_wigner else None,
            **kwargs,
        )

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

    @property
    def uses_radial_projection(self) -> bool:
        """The scalar environment seed consumes the unprojected radial basis."""
        return self.use_gie or self.n_blocks > 0

    def _cutoff_features(
        self, graph_cache: EdgeCache, atype: Array, spin: Array | None
    ) -> dict[float, tuple[EdgeCache, Array | None]]:
        """Build one geometry cache and radial projection per distinct cutoff.

        Every restriction starts from the full graph. This preserves edge order
        when radii rise again and bounds each dynamic edge count by the graph.
        Pair spin features are applied after the envelope of each cutoff.
        """
        xp = array_api_compat.array_namespace(graph_cache.edge_vec)
        features = {}
        for radius in dict.fromkeys(self.block_rcut):
            cache = graph_cache
            if radius != self.rcut:
                cache = restrict_edge_cache(
                    graph_cache,
                    radius,
                    deg_norm_floor=self._density_floor(radius),
                    edge_envelope=self.edge_envelope,
                    radial_basis=self.radial_basis,
                )
            if self.spin_embedding is not None and spin is not None:
                cache.edge_rbf = cache.edge_rbf + self.spin_embedding.edge_features(
                    xp.reshape(spin, (-1, 3)), atype, cache
                )
            if not self.uses_radial_projection:
                features[radius] = cache, None
                continue
            radial = xp.reshape(
                self.radial_embedding(cache.edge_rbf),
                (cache.src.shape[0], self.node_init_lmax + 1, self.channels),
            )
            if self.version >= 1.1:
                radial = radial * xp.reshape(cache.edge_env, (-1, 1, 1))
            features[radius] = cache, radial
        return features

    def _forward_blocks(
        self,
        x: Array,
        block_inputs: dict[float, tuple[EdgeCache, Array]],
        comm_dict: RowExchange | None = None,
        unit_routes: list[UnitRoute] | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """Run the blocks with shared radial features and optional depth attention.

        Each block consumes the routes of its FFNs in module order. With depth
        attention, a block contributes either each unit output or one block
        summary. A rising degree schedule instead carries unprocessed rows
        forward without attention.
        """
        xp = array_api_compat.array_namespace(x)
        final_attention = (
            self.final_full_attn_res
            if self.use_full_attn_res
            else self.final_block_attn_res
        )
        history = [x] if final_attention is not None else None
        start = 0
        for i, block in enumerate(self.blocks):
            dim = self.node_ebed_dims[i]
            cache, radial = block_inputs[self.block_rcut[i]]
            stop = start + len(block.ffns)
            routes = None if unit_routes is None else unit_routes[start:stop]
            start = stop
            current = x[:, :dim, :, :]
            radial = radial[:, : self.rad_sizes_per_block[i], :]
            comm = self._block_comm(i, comm_dict)
            if history is not None:
                x, additions = block(
                    current,
                    cache,
                    radial,
                    unit_history=[value[:, :dim, :, :] for value in history],
                    comm_dict=comm,
                    ffn_routes=routes,
                    functions=functions,
                )
                history.extend(additions)
            else:
                output, _ = block(
                    current,
                    cache,
                    radial,
                    comm_dict=comm,
                    ffn_routes=routes,
                    functions=functions,
                )
                pass_dim = self.node_pass_dims[i]
                x = (
                    xp.concat([output, x[:, dim:pass_dim, :, :]], axis=1)
                    if pass_dim > dim
                    else output
                )
        if history is None:
            return x
        combined = final_attention(
            sources=[value[:, : self.node_readout_dim, :, :] for value in history],
            scalar_extractor=node_scalar,
            current_x=x,
        )
        return xp.astype(combined, get_xp_precision(xp, self.precision))

    def _apply_readout(
        self,
        x: Array,
        n_rows: int,
        routes: list[UnitRoute] | None = None,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array:
        """Fold the node tensor into the scalar (``l=0``) descriptor.

        Scalar readout starts with the l=0 slice. In SO(3) readout mode,
        intermediate layers retain all degrees. The final layer computes only
        the scalar update and adds it to the scalar residual.

        Parameters
        ----------
        x
            Node features with shape (n_rows, D, 1, channels). The initial
            features feed the readout directly when the schedule is empty.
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
            x_ro = functions.apply(self.readout_norm, x_ro)
        if routes is None:
            routes = [None] * (len(self.readout_pre_layers) + 1)
        for layer, route in zip(self.readout_pre_layers, routes[:-1], strict=True):
            x_ro = x_ro + layer(x_ro, route, functions=functions)
        if self.so3_readout == "none":
            return (x_ro + self.output_ffn(x_ro, routes[-1], functions=functions))[
                :, 0:1, :, :
            ]
        return x_ro[:, 0:1, :, :] + self.output_ffn.call_scalar(
            x_ro, routes[-1], functions=functions
        )

    def _build_gie_zonal_coupling(
        self,
        edge_cache: EdgeCache,
        functions: DPA4Functions = ARRAY_FUNCTIONS,
    ) -> Array | None:
        """Supply the initial embedding with zonal coefficients for every degree.

        A complete dense rotation lets the embedding gather its own rows.
        Otherwise, use shared packed coefficients or evaluate the missing
        degrees from the same edge quaternion, including its sampled roll.
        """
        if edge_cache.Dt_full is None:
            calc = self.gie_zonal_wigner_calc or self.wigner_calc
            if functions.wigner_runs is not None:
                shared = functions.wigner_runs(self, edge_cache, calc.lmax)
                if shared is not None:
                    return shared
            return calc.forward_zonal(edge_cache.edge_quat, lmin=1, functions=functions)
        if self.gie_zonal_wigner_calc is None:
            return None
        xp = array_api_compat.array_namespace(edge_cache.Dt_full)
        mp_coupling = self.gie.zonal_rows(edge_cache.Dt_full, self.mp_init_dim - 1)
        extra_coupling = self.gie_zonal_wigner_calc.forward_zonal(
            edge_cache.edge_quat,
            lmin=self.lmax + 1,
            functions=functions,
        )
        return xp.concat([mp_coupling, extra_coupling], axis=1)

    def _apply_charge_spin_embedding(
        self,
        type_ebed: Array,
        charge_spin: Array,
        frame_id: Array,
    ) -> Array:
        """
        Add frame-level charge and spin conditions to scalar type features.

        Parameters
        ----------
        type_ebed
            Flattened type embeddings with shape (N, channels).
        charge_spin
            Frame-level charge and spin conditions with shape (nf, 2), in the
            dtype of ``type_ebed``.
        frame_id
            Frame index of every node with shape (N,).

        Returns
        -------
        Array
            Conditioned type embeddings with shape (N, channels).
        """
        xp = array_api_compat.array_namespace(type_ebed, charge_spin)
        condition = self.charge_spin_embedding(charge_spin)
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

    def _final_attention(
        self, mode: str, seed: int | list[int] | None
    ) -> DepthAttnRes | None:
        """Build the final aggregation for the selected depth history."""
        if mode == "none":
            return None
        return DepthAttnRes(
            channels=self.channels,
            input_dependent=mode == "dependent",
            eps=self.eps,
            bias=self.mlp_bias,
            precision=self.compute_precision,
            trainable=self.trainable,
            seed=child_seed(seed, 2000),
        )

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
        if glu_activation:
            return resolve_swiglu_hidden_width(self.channels, multiple=32)
        return 32 * ((4 * self.channels + 31) // 32)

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
        lmax = _integer("lmax", lmax)
        if mmax is not None:
            mmax = _integer("mmax", mmax)
        if l_schedule is None:
            n_blocks = _integer("n_blocks", n_blocks)
            if n_blocks < 0:
                raise ValueError(f"`n_blocks` must be non-negative, got {n_blocks}.")
            self.l_schedule = [lmax] * n_blocks
        else:
            self.l_schedule = [_integer("l_schedule", x) for x in l_schedule]
        if any(x < 0 for x in self.l_schedule):
            raise ValueError("`l_schedule` entries must be non-negative")

        # The largest entry sets the working degree; with zero blocks the
        # backbone degree falls back to the configured ``lmax``.
        self.lmax = max(self.l_schedule) if self.l_schedule else lmax
        self.n_blocks = len(self.l_schedule)

        # === M schedule ===
        if m_schedule is None:
            if mmax is None:
                self.m_schedule = list(self.l_schedule)
            else:
                if mmax < 0:
                    raise ValueError("`mmax` must be non-negative")
                self.m_schedule = [min(mmax, degree) for degree in self.l_schedule]
        else:
            self.m_schedule = [_integer("m_schedule", x) for x in m_schedule]
        if len(self.m_schedule) != len(self.l_schedule):
            raise ValueError("`m_schedule` must have the same length as `l_schedule`")
        if any(x < 0 for x in self.m_schedule):
            raise ValueError("`m_schedule` entries must be non-negative")
        if any(m > l for m, l in zip(self.m_schedule, self.l_schedule, strict=True)):
            raise ValueError(
                "`m_schedule` entries must satisfy `m_schedule[i] <= l_schedule[i]`"
            )

        self.mmax = (
            max(self.m_schedule)
            if self.m_schedule
            else (mmax if mmax is not None else self.lmax)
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
        self.extra_node_l = _integer("extra_node_l", extra_node_l)
        if self.extra_node_l < 0:
            raise ValueError("`extra_node_l` must be non-negative")
        self.node_l_schedule = [
            l_value + self.extra_node_l for l_value in self.l_schedule
        ]
        self.node_ebed_dims = [
            get_so3_dim_of_lmax(l_value) for l_value in self.node_l_schedule
        ]

        # === Canonical backbone degrees (valid for any block count) ===
        self.mp_init_lmax = self.lmax
        self.node_init_lmax = self.lmax + self.extra_node_l
        self.node_readout_lmax = (
            self.node_l_schedule[-1] if self.n_blocks > 0 else self.node_init_lmax
        )
        self.mp_init_dim = get_so3_dim_of_lmax(self.mp_init_lmax)
        self.node_init_dim = get_so3_dim_of_lmax(self.node_init_lmax)
        self.node_readout_dim = get_so3_dim_of_lmax(self.node_readout_lmax)
        self.node_pass_dims = [
            max([*self.node_ebed_dims[i + 1 :], self.node_readout_dim])
            for i in range(self.n_blocks)
        ]

    def _block_comm(
        self,
        block_idx: int,
        comm_dict: RowExchange | None,
    ) -> dict[str, Array] | None:
        """Skip the first exchange when type features determine the ghost rows."""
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

    def get_ntypes(self) -> int:
        return self.ntypes

    def _make_element_prior(self, embed_dim: int) -> type_tables.ElementPrior | None:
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
        return type_tables.ElementPrior(
            type_map=list(self.type_map),
            ntypes=self.ntypes,
            embed_dim=embed_dim,
            precision=self.compute_precision,
            trainable=self.trainable,
        )

    def response_layers(self, graph: NeighborGraph, atype: Array) -> tuple[Array, ...]:
        """Follow the descriptor's edge exclusions and block cutoffs."""
        return self._response_masks(graph, atype, self.emask, tuple(self.block_rcut))

    def condition_tables(self) -> tuple[Array, ...]:
        embedding = self.charge_spin_embedding
        if embedding is None:
            return ()
        return (
            embedding.charge_embedding.adam_type_embedding,
            embedding.spin_embedding.adam_type_embedding,
        )

    def table_dependencies(self) -> list[tuple[Any, tuple[float, ...], float | None]]:
        """Trace element lookups through subsequent message passing blocks."""
        radii = tuple(reversed(self.block_rcut))
        tables = [(self.type_embedding.adam_type_embedding, radii, None)]
        if self.env_seed_embedding is not None:
            # The seed reads both endpoints of each initial environment edge.
            table = self.env_seed_embedding.env_type_embed.adam_type_embedding
            tables.append((table, radii, self.block_rcut[0]))
        return tables

    def type_embeddings(
        self, type_map: tuple[str, ...], path: str
    ) -> dict[str, TypeEmbedding]:
        """Expose both the node table and any independent edge type features."""
        tables = {path: self.type_embedding.element_features(type_map)}
        if self.env_seed_embedding is not None:
            tables[f"{path}.env_seed_embedding"] = (
                self.env_seed_embedding.env_type_embed.element_features(type_map)
            )
        return tables

    def get_type_map(self) -> list[str] | None:
        """Return the element names in model order, or None when unspecified."""
        return self.type_map

    def has_chg_spin_ebd(self) -> bool:
        """Return whether a frame charge/spin condition is configured."""
        return self.charge_spin_embedding is not None

    def get_dim_chg_spin(self) -> int:
        """Return the charge/spin condition width."""
        return CHARGE_STATE_WIDTH if self.add_chg_spin_ebd else 0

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

    def propagated_element_banks(self) -> list[tuple[list[Any], tuple[float, ...]]]:
        """Trace each bank through the subsequent neighbor projections.

        Each block mixes neighbors before its feed-forward layers. The final
        feed-forward layers and the readout therefore depend on element weights
        only at the center. The shared router serves every active unit.
        """
        paths = []
        for i, block in enumerate(self.blocks[:-1]):
            maps = [layer for unit in block.ffns for layer in unit.expert_maps()]
            if maps:
                radii = tuple(reversed(self.block_rcut[i + 1 :]))
                paths.append((self._element_parameters(maps), radii))
        return paths

    def router_reads_state(self) -> bool:
        """Whether the router reads the charge/spin state of the frames."""
        return self.expert_router is not None and self.add_chg_spin_ebd

    def _state_embedding(self, charge_spin: Array) -> Array:
        """The charge/spin embedding of states with shape (nf, 2)."""
        xp = array_api_compat.array_namespace(charge_spin)
        return self.charge_spin_embedding(
            xp.astype(charge_spin, get_xp_precision(xp, self.compute_precision))
        )

    def get_default_chg_spin(self) -> list[float] | None:
        """Return default charge/spin conditions."""
        return self.default_chg_spin

    def get_dim_out(self) -> int:
        return self.channels

    def get_dim_emb(self) -> int:
        return self.get_dim_out()

    def get_rotation_dim(self) -> int:
        """The degree-one channels do not define a fitting rotation matrix."""
        return 0

    def mixed_types(self) -> bool:
        """DPA4 embeds types internally and accepts all types in one neighbor list."""
        return True

    def has_message_passing(self) -> bool:
        """Return whether an interaction reads another center's local environment.

        Without an environment seed the first block reads only source types.
        A later block requires the preceding state of each source atom.
        """
        return self.n_blocks > 1 or (self.n_blocks == 1 and self.use_env_seed)

    def has_message_passing_across_ranks(self) -> bool:
        """Remote messages require the intermediate features of their owners."""
        return self.has_message_passing()

    def supports_full_neighbors(self) -> bool:
        """Every neighbor inside the cutoff contributes independently of ``sel``."""
        return True

    def supports_graph_vacuum(self) -> bool:
        """The dense adapter uses the same graph core; native spin needs it."""
        return True

    def supports_long_range(self) -> bool:
        """DPA4 is validated for public long-range energy models."""
        return True

    def supports_canonical_graph(self) -> bool:
        """Whether the graph lower evaluates the compact canonical graph.

        The compact canonical graph carries single-precision bond vectors,
        which a descriptor computing in single precision reads without loss;
        its interaction blocks refresh the ghost rows through the border plan.
        """
        return self.compute_precision == "float32"

    def supports_native_spin(self) -> bool:
        """Return whether magnetic moments condition the node and edge features."""
        return self.spin_embedding is not None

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

    # Direct submodules use their attribute names as checkpoint prefixes.
    _VARIABLE_MODULES = (
        "type_embedding",
        "charge_spin_embedding",
        "spin_embedding",
        "env_seed_embedding",
        "film_scale_norm",
        "film_shift_norm",
        "radial_basis",
        "final_full_attn_res",
        "final_block_attn_res",
        "readout_norm",
    )
    _VARIABLE_LISTS = ("blocks", "readout_pre_layers")

    # The exclusion mask, contact clamp, task increments and task
    # embedding belong to the branch even when the backbone is shared.
    _SHARED_ATTRIBUTES: ClassVar[tuple[str, ...]] = (
        *_VARIABLE_MODULES,
        "film_scale_strength_log",
        "film_shift_strength_log",
        "radial_embedding",
        *_VARIABLE_LISTS,
        "output_ffn",
        "expert_router",
        "mean",
        "stddev",
        "envelope_mass",
    )

    # The reference stores learned layers directly. A trainable descriptor
    # binds their parameters while retaining its own execution state.
    @staticmethod
    def _bind_shared_member(
        owner: torch.nn.Module, name: str, source: torch.nn.Module | torch.Tensor
    ) -> None:
        """Bind parameters without transferring the source module's mode or kernels."""
        if isinstance(source, torch.nn.Module):
            share_parameters(getattr(owner, name), source)
        else:
            setattr(owner, name, source)

    def validate_sharing(self, base_class: Any, shared_level: int) -> None:
        """Check the layout before collecting or merging task statistics."""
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
                f"A native-spin branch with spin_mode={self.spin_mode!r} requires "
                "an owner with the same spin mode."
            )

    @torch.no_grad()
    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share the learned backbone and pool neighborhood density statistics.

        Spin and environment embeddings bind only the learned layers present
        in the receiving branch. A spin-free branch can use a spin-capable
        backbone without acquiring magnetic weights, flags or inputs.

        Parameters
        ----------
        base_class
            The base class to share parameters with. Must be the same class as self.
        shared_level
            The level of sharing; only ``0`` is supported.
        model_prob
            Weight of this task's envelope mass relative to the first sampled
            task, or ``None`` when this task starts the weighted accumulation.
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
        self.validate_sharing(base_class, shared_level)
        if self.density_floor is not None and not resume:
            base_class._merge_envelope_mass(self, model_prob)
        for name in self._SHARED_ATTRIBUTES:
            member = getattr(self, name, None)
            if member is None:
                continue
            source = getattr(base_class, name)
            if name in ("spin_embedding", "env_seed_embedding"):
                for layer in member.LEARNED_LAYERS:
                    if getattr(member, layer, None) is not None:
                        self._bind_shared_member(member, layer, getattr(source, layer))
            else:
                self._bind_shared_member(self, name, source)

    def validate_spin_transfer(self, source: DescrptDPA4) -> None:
        """Check the geometry consumed by the native-spin conversion.

        Parity is projected by the conversion. Expert routes have their own
        transfer contract, and numerical precision and trainability do not
        change the layout of the geometric operators.
        """
        if source.n_blocks != self.n_blocks:
            raise ValueError(
                "Spin transfer requires matching DPA4 descriptor.n_blocks, "
                f"got {source.n_blocks} in the source and {self.n_blocks} in the target."
            )
        old = source.structure_signature()
        new = self.structure_signature()
        independent = {"parity", "moe", "precision", "trainable"}
        for key in sorted((old.keys() | new.keys()) - independent):
            if old.get(key) != new.get(key):
                raise ValueError(
                    f"Spin transfer requires matching DPA4 descriptor.{key}, "
                    f"got {old.get(key)!r} in the source and {new.get(key)!r} "
                    "in the target."
                )

    def structure_signature(self) -> dict[str, Any]:
        """Compare the configuration that fixes the meaning of shared weights.

        Each task supplies its own magnetic mask, default frame condition,
        exclusions and measured contacts. The spin mode is checked separately
        because the receiving branch can omit the magnetic features.
        """
        config = self._config()
        config["mixing_layers"] = self.mixing_schedule
        config["ffn_blocks"] = self.ffn_block_schedule
        for key in (
            "use_spin",
            "spin_mode",
            "sel",
            "seed",
            "default_chg_spin",
            "exclude_types",
            "contact_clamp",
            "contact_support",
        ):
            config.pop(key, None)
        return config

    def validate_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Check the element selection before any model component changes."""
        if type_map != self.type_map:
            type_tables.TypeSelection(self.type_map, type_map)

    def change_type_map(
        self, type_map: list[str], model_with_new_type_stat: Any | None = None
    ) -> None:
        """Select a permutation or subset of the pretrained elements.

        Parameters
        ----------
        type_map
            Target element symbols.
        model_with_new_type_stat
            Unused. Every requested element must have pretrained weights.
        """
        if self.type_map == type_map:
            return
        selection = type_tables.TypeSelection(self.type_map, type_map)
        self.remap_element_slots(type_map)
        type_tables.remap_descriptor_types(self, selection)
        if self.env_seed_embedding is not None:
            self.env_seed_embedding.remap_types(selection)
        if self.spin_embedding is not None:
            self.spin_embedding.remap_types(selection)

    @property
    def exclude_types(self) -> list[tuple[int, int]]:
        """Return the descriptor exclusions in the order of the input."""
        return self.emask.input_pairs

    def reinit_exclude(
        self, exclude_types: list[tuple[int, int]] | None = None
    ) -> None:
        """Rebuild both pair axes on the descriptor's current device."""
        self.emask.reinit(self.ntypes, () if exclude_types is None else exclude_types)

    def set_stat_mean_and_stddev(self, mean: Array, stddev: Array) -> None:
        """Set the mean and stddev buffers of the portable record."""
        set_buffer(self, "mean", mean)
        set_buffer(self, "stddev", stddev)

    def get_stat_mean_and_stddev(self) -> tuple[Array, Array]:
        """Return the mean and stddev buffers of the portable record."""
        return self.mean, self.stddev

    @torch.no_grad()
    def compute_input_stats(
        self,
        merged: Callable[[], list[dict]] | list[dict],
        path: StatCache | None = None,
    ) -> None:
        """
        Measure the mean envelope mass that sets the density floor.

        With ``density_floor`` set, the mean envelope mass of the sampled
        neighborhoods at every block cutoff is stored, and the attention null
        mass of every block starts at its floor. Without a density floor,
        no sampling is needed.

        Parameters
        ----------
        merged : Callable[[], list[dict]] or list[dict]
            Sampled systems, or a lazy callable that returns them.
        path : StatCache or None
            Statistics directory. Reuse a matching measurement when available
            and otherwise save the measured means and atom count.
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
            block.so2_conv.init_null_mass(self._density_floor(radius))

    def _merge_envelope_mass(self, replica: DescrptDPA4, weight: float | None) -> None:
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
        """Collect the flat arrays of the portable descriptor record."""
        variables: dict[str, np.ndarray] = {}
        # === Descriptor-level version and statistics buffers ===
        variables["version_tensor"] = np.asarray(self.version, dtype=np.float64)
        variables["mean"] = to_numpy_array(self.mean)
        if self.density_floor is not None:
            variables["envelope_mass"] = to_numpy_array(self.envelope_mass)
        variables["stddev"] = to_numpy_array(self.stddev)
        variables.update(collect_module_variables(self, self._VARIABLE_MODULES))
        if self.use_env_seed:
            variables["film_scale_strength_log"] = to_numpy_array(
                self.film_scale_strength_log
            )
            variables["film_shift_strength_log"] = to_numpy_array(
                self.film_shift_strength_log
            )
        # The radial network stores its weights under the inner layer list.
        for key, value in self.radial_embedding._variables().items():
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
        variables.update(collect_module_variables(self, (), self._VARIABLE_LISTS))
        variables.update(collect_module_variables(self, ("output_ffn",)))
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
        """Restore the flat arrays of the portable descriptor record."""
        prec = PRECISION_DICT[self.precision]
        compute_prec = PRECISION_DICT[self.compute_precision]
        # === Descriptor-level statistics buffers ===
        # The record header supplies the forward version. The descriptor
        # configuration determines the Wigner-D and GIE index tables.
        self.set_stat_mean_and_stddev(
            np.asarray(variables["mean"], dtype=prec),
            np.asarray(variables["stddev"], dtype=prec),
        )
        if self.density_floor is not None:
            set_buffer(
                self,
                "envelope_mass",
                checked_envelope_mass(
                    variables["envelope_mass"],
                    self.density_floor,
                    dtype=compute_prec,
                    size=len(self.block_rcut),
                ),
            )
        # === Contact record and data edges (bridged descriptors only) ===
        if self.contact_clamp is not None:
            self.contact_clamp._load_variables(
                variables_with_prefix(variables, "contact_clamp.")
            )
        restore_module_variables(
            self,
            variables,
            (*self._VARIABLE_MODULES, "output_ffn"),
            self._VARIABLE_LISTS,
        )
        if self.use_env_seed:
            restore_weights(
                self, variables, "film_scale_strength_log", "film_shift_strength_log"
            )
        self.radial_embedding._load_variables(
            variables_with_prefix(variables, "radial_embedding.net.")
        )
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
        """Write a SeZM descriptor with geometry defined by its configuration.

        The record includes the Wigner and initial embedding index tables.
        Loading reconstructs these constants from the angular layout. The
        optional ``env_mat`` field does not determine the geometry.
        """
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
            "precision": precision_name(self.precision),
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

    validate_config = staticmethod(validate_dpa4_options)

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> DescrptDPA4:
        """Read a portable descriptor tagged SeZM, sezm or dpa4."""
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
        config.pop("use_amp", None)
        drop_retired_descriptor_options(config)
        obj = cls(**config)
        obj.version = obj._migrate_version(version)
        obj.version_tensor.fill_(obj.version)
        obj._load_variables(variables)
        return obj

    def equation_signature(self) -> dict[str, Any]:
        """Identify the physical operations captured with shared weights.

        Version 1.1 changes the normalization floor and radial envelope.
        Two branches can also feed different magnetic species through the
        same embedding weights.
        """
        return {
            **self.structure_signature(),
            "version": self.version,
            "rcut": self.block_rcut,
            "spin_mode": self.spin_mode,
            "use_spin": self.use_spin,
        }

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        """Identify projections of sparse inputs and task-specific parameters."""
        sparse = [self.radial_embedding.net[0]]
        if self.env_seed_embedding is not None:
            sparse.append(self.env_seed_embedding.rbf_proj_layer1)
            if self.use_spin is not None:
                sparse.append(self.env_seed_embedding.spin_output_proj)
        if self.charge_spin_embedding is not None:
            sparse.append(self.charge_spin_embedding.mix_layer)
        if self.spin_embedding is not None:
            sparse.extend(
                [self.spin_embedding.mag_layer2, self.spin_embedding.pair_layer]
            )
        for layer in sparse:
            for parameter in layer.parameters():
                yield parameter, "sparse"
        yield from expert_parameter_roles(self)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # A legacy checkpoint's routing flag cannot override the full neighborhood.
        state_dict.pop(prefix + "graph_lower_disabled", None)

        # Interpret an absent version_tensor as version 1.1 before migration.
        version_key = prefix + "version_tensor"
        if version_key not in state_dict:
            state_dict[version_key] = self.version_tensor.new_tensor(1.1)
        state_dict[version_key] = self.version_tensor.new_tensor(
            self._migrate_version(float(state_dict[version_key].item()))
        )

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.version = float(self.version_tensor.item())
