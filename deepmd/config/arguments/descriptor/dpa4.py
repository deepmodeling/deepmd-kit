# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 and DPA4C descriptor settings."""

from dargs import (
    Argument,
)

from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
)

from ..common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    list_to_doc,
    supported_backends,
)
from ..experts import (
    moe_argument,
)


def descrpt_dpa4c_args() -> list[Argument]:
    """Return the DPA4C descriptor arguments."""
    return [
        Argument(
            "rcut",
            [float, list[float]],
            optional=True,
            default=6.0,
            doc=(
                "The cutoff radius shared by every message-passing block, or "
                "a list of one non-increasing cutoff per block whose length "
                "equals `n_blocks`. The first cutoff is the cutoff of the "
                "neighbor graph and of the radial representation; the cutoff "
                "of every further block bounds the edges its messages act on."
            ),
        ),
        Argument(
            "channels",
            int,
            optional=True,
            default=32,
            doc=(
                "Scalar degree-zero and edge channel width. The default "
                "degree profiles support 8, 16, 32, 64 and 128. An explicit "
                "`degree_channels` profile sets this width to its first entry."
            ),
        ),
        Argument(
            "lmax",
            int,
            optional=True,
            default=2,
            doc="Maximum angular degree. Supported values are 2, 3, and 4.",
        ),
        Argument(
            "basis_type",
            str,
            optional=True,
            default="bessel",
            doc=(
                "Radial basis type. Supported values are `bessel`, `gaussian`, "
                "`bessel/fix` and `gaussian/fix`. The `/fix` forms keep the "
                "Bessel frequencies or Gaussian centres at their initial "
                "values instead of training them."
            ),
        ),
        Argument(
            "n_radial",
            int,
            optional=True,
            default=16,
            doc=(
                "Number of DPA4 radial basis functions forming the fixed "
                "analytic radial input."
            ),
        ),
        Argument(
            "radial_modes",
            int,
            optional=True,
            default=0,
            doc=(
                "Number of shared radial mode profiles that every ordered "
                "atom-type pair mixes with its own coefficients. Zero leaves "
                "each pair with a rescaled copy of one shared radial "
                "function; larger values let each pair select its own radial "
                "shape."
            ),
        ),
        Argument(
            "n_blocks",
            int,
            optional=True,
            default=1,
            doc=(
                "Number of message-passing blocks. One block is the one-hop "
                "descriptor. Every further block reads the features of the "
                "edge sources in the previous block, widens the receptive "
                "field by one cutoff and exchanges one node feature across "
                "ranks. A model with several blocks extrapolates poorly in "
                "pair contacts closer than about 0.45 of the covalent bond "
                "length and should enable `bridging_method` wherever such "
                "contacts can occur."
            ),
        ),
        Argument(
            "use_amp",
            bool,
            optional=True,
            default=False,
            doc=(
                "If True, run the per-edge stage under bfloat16 automatic "
                "mixed precision on CUDA during training. This lowers the "
                "dominant activation footprint, which scales with the edge "
                "count. The destination reduction and the invariant readout "
                "stay in the descriptor precision. Evaluation and inference "
                "are governed independently by the `DP_AMP_INFER` environment "
                "variable, so a model trained in full precision can still "
                "infer under mixed precision, and the reverse."
            ),
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc="Ordered atom-type pairs excluded from the descriptor.",
        ),
        Argument(
            "precision",
            str,
            optional=True,
            default="float32",
            doc="Floating-point precision of descriptor parameters.",
        ),
        Argument(
            "trainable",
            bool,
            optional=True,
            default=True,
            doc="Whether descriptor parameters are trainable.",
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=(
                "Whether to condition the descriptor on the frame-level "
                "`charge_spin` input `[charge, multiplicity]` of shape "
                "`[nframes, 2]`. The embedded condition is added to the "
                "center type embedding and to the hidden state of the "
                "ordered type-pair encoder, so it changes how a given "
                "geometry maps to the degree-wise moments. This is unrelated "
                "to `model.spin`, which carries a per-atom magnetic moment."
            ),
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=(
                "Fallback `[charge, multiplicity]` used when `charge_spin` is "
                "absent from the input data. Only read when "
                "`add_chg_spin_ebd` is enabled. Data without `charge_spin` "
                "take this condition in every frame, and with `vacuum_ref` it "
                "is the reference condition of every element whose "
                "`preset_out_bias` entry names none, so an atom without "
                "neighbors in this condition has exactly its preset energy; "
                "keep it at `[0, 1]` for such data. Compression folds this "
                "value into the frozen tables, so a compressed model evaluates "
                "exactly this charge state and requires the option to be set."
            ),
        ),
        Argument(
            "density_floor",
            float,
            optional=True,
            default=0.0,
            doc=(
                "Floor of the neighborhood normalization in units of the mean "
                "envelope mass of the training data, which training measures "
                "and stores with the model. `0` keeps the fixed default floor."
            ),
        ),
        Argument(
            "degree_channels",
            [list[int], None],
            optional=True,
            default=None,
            doc="Per-degree channel widths `[C_0, C_1, ..., C_lmax]` (`C_0 >= 8` and divisible by 8). When omitted, derived from `channels` and `lmax`.",
        ),
        Argument(
            "swiglu_width_multiple",
            int,
            optional=True,
            default=8,
            doc="Alignment multiple for SwiGLU hidden widths.",
        ),
        Argument(
            "seed",
            [int, None],
            optional=True,
            default=None,
            doc="Random seed for parameter initialization.",
        ),
    ]


def descrpt_se_zm_args() -> list[Argument]:
    # Follows exact order of docstring in sezm.py DescrptSeZM class
    doc_sel = 'The neighbor-search capacity, with a default of 256. The conservative energy path keeps every neighbor within `rcut` regardless of this value, so `sel` only sets the initial search capacity of the O(N) `nvalchemiops` builder (which grows on demand) and never truncates the energy-path neighbor list. The denoising (`dens`) path still caps the neighbor list at `sum(sel)`, so for that mode `sel` must cover the true maximum neighbor count. It can be:\n\n\
    - `int`: the total capacity across all atom types.\n\n\
    - `list[int]`: `sel[i]` is the type-i capacity; only `sum(sel)` is used.\n\n\
    - `str`: "auto" or "auto:factor" sizes `sel` from the training data via neighbor statistics (`factor` larger than 1, rounded up to a multiple of 4; "auto" equals "auto:1.1"). This requires the neighbor-statistics pass and is therefore unavailable under `--skip-neighbor-stat`.'
    doc_rcut = (
        "A cutoff radius in angstrom, or a list with one radius per interaction "
        "block (JAX and PyTorch Exportable backends)."
    )
    doc_parity = (
        "Make the model O(3)-equivariant. The default is false. Native-spin "
        "models are always O(3)-equivariant."
    )
    doc_env_exp = (
        "C^3 cutoff envelope exponents. A list `[rbf_env_exp, edge_env_exp]` "
        "specifies the radial-basis and message-passing envelopes separately. "
        "A zero radial-basis exponent disables that envelope. "
        "An integer specifies only the message-passing envelope exponent and "
        "disables the radial-basis envelope. "
        "Larger values give weaker suppression."
    )
    doc_channels = "Total channels per (l,m) coefficient."
    doc_basis_type = (
        "Radial basis type. Supported values are `bessel`, `gaussian`, `bessel/fix` and `gaussian/fix`. "
        "The `/fix` forms keep the Bessel frequencies or Gaussian centres at their initial values instead of training them, "
        "so that separations no training frame constrains cannot move them."
    )
    doc_n_radial = "Number of radial basis functions."
    doc_radial_mlp = "Hidden layer sizes for radial networks. An output layer of size (max(l_schedule)+extra_node_l+1)*channels will be automatically appended. Use 0 as a placeholder to be replaced by channels."
    doc_edge_norm = "Channel RMSNorm on the cutoff-vanishing feature branches. A bool switches every site together: `false` removes the RMSNorm from the radial-network hidden layers, the environment-seed FiLM scale/shift logits and the cross-focus competition scalars, and uses unit-floor residual scaling for post-SO(2) messages. A list of three bools `[radial, film, focus]` switches the sites individually; the post-SO(2) treatment follows the first (radial) entry. Recommended: `[false, true, false]` — the radial-site norms amplify noise where the radial features vanish at the cutoff and produce a spurious long-range force step, while the FiLM and focus norms are safe to keep."
    doc_density_floor = (
        "Floor of the neighborhood normalization in units of the mean "
        "neighborhood density of the training data, which training measures "
        "and stores with the model. `null` keeps the fixed default floor."
    )
    doc_use_env_seed = (
        "If True, seed the initial node state with local-environment information: "
        "apply environment matrix FiLM conditioning on l=0 features using 4D "
        "[s, s*r_hat] representation, and enable the non-scalar geometric initial "
        "embedding when max(l_schedule) + extra_node_l > 0. If False, the initial state contains "
        "only atom-local scalar features before message passing. Native spin requires "
        "use_env_seed=True to retain neighbor spin correlations. Internal dimensions "
        "are derived from channels: embed_dim=min(channels, 128), "
        "axis_dim=min(4 if embed_dim < 64 else 8, embed_dim-1), "
        "type_dim=clamp(channels//4, 8, 32), "
        "rbf_out_dim=max(32, embed_dim-2*type_dim), "
        "hidden_dim=min(256, max(2*embed_dim, rbf_out_dim+2*type_dim))."
    )
    doc_random_gamma = (
        "If True, apply a random roll about the edge-aligned local +Z axis before "
        "building Wigner-D blocks. The roll is sampled independently per edge and "
        "per forward call."
    )
    doc_edge_cartesian = (
        "If True, every interaction block whose message-passing degree is 1 or 2 "
        "replaces its per-edge SO(2) rotation-frame tensor product with an "
        "equivalent global-frame Cartesian rank-2 tensor product, removing the "
        "two per-edge Wigner-D rotations. Blocks with degree 0 or at least 3 keep "
        "the SO(2) path. When every block takes the Cartesian path, the full "
        "Wigner-D construction is skipped automatically."
    )
    doc_node_cartesian = (
        "Per-node global-frame Cartesian rank-2 tensor product applied to the "
        "aggregated message in every interaction block whose message-passing "
        "degree is 1 or 2, coupling it with the destination node feature. "
        "Configured by a string `<mode>:<layers>` where `mode` is `default` (the "
        "one-sided product) or `parity` (the symmetrized product), and `layers` "
        "is the stack depth; a bare integer `N` is shorthand for `default:N`, and "
        "`none` (or `0`) disables it. Orthogonal to `edge_cartesian`: "
        "either, both, or neither may be enabled. Its cost scales with the number "
        "of nodes rather than edges, leaving the per-edge message path unchanged."
    )
    doc_lmax = "Maximum degree, only used when `l_schedule` is None."
    doc_l_schedule = (
        "Degree of each block, e.g. [3, 3, 2] or [1, 2]. If set, lmax and n_blocks "
        "will be ignored. A schedule whose degree rises after a block requires "
        "the JAX or PyTorch Exportable backend, with full_attn_res and "
        "block_attn_res set to 'none'."
    )
    doc_mmax = "Maximum SO(2) order (|m|), only used when `m_schedule` is None. If None, defaults to the per-block lmax."
    doc_m_schedule = (
        "Schedule of mmax per block. Must have the same length as "
        "`l_schedule` and satisfy `m_schedule[i] <= l_schedule[i]`. "
        "If set, `mmax` will be ignored."
    )
    doc_extra_node_l = (
        "Extra node representation degree above each message-passing degree. "
        "`0` keeps the node representation identical to `l_schedule`. In general, "
        "block `i` uses node degree `l_schedule[i] + extra_node_l`, while SO(2) "
        "message passing still uses `l_schedule[i]`."
    )
    doc_n_blocks = (
        "Number of interaction blocks (only used when `l_schedule` is None). "
        "`0` disables the interaction blocks and builds the zero-block "
        "descriptor: type embedding, optional env FiLM and geometric initial "
        "embedding, then the final SO(3) read-out. The backbone degree is taken "
        "from `lmax` (plus `extra_node_l`); geometry then enters only through "
        "the geometric initial embedding, so `use_env_seed=True` with "
        "`lmax + extra_node_l > 0` is required for a non-trivial descriptor."
    )
    doc_block_attn_res = (
        "Descriptor-level block attention residual mode over block history "
        "`[x0, b1, b2, ...]`, where each block summary is the sum of the SO(2) "
        "unit output and all FFN unit outputs inside one interaction block. "
        "`independent` uses learned query vectors, while `dependent` derives "
        "queries from the current SeZM state before the SO(2) unit, before "
        "each FFN unit, and before the final block aggregation. Must be one of "
        "`none`, `independent`, or `dependent`. Cannot be enabled together "
        "with `full_attn_res`."
    )
    doc_so2_norm = (
        "If True, apply intermediate ReducedEquivariantRMSNorm between SO(2) mixing layers. "
        "When False (default), no normalization is applied between layers."
    )
    doc_mixing_layers = (
        "Number of learnable mixing layers in the per-edge message core of each "
        "block (legacy alias: so2_layers). An integer applies to every block; a "
        "list (JAX and PyTorch Exportable backends) gives one value per block, "
        "e.g. `[1, 3]`. `0` applies only the edge-condition "
        "modulation: the rotation-free per-degree radial scaling on the SO(2) "
        "path, or a single `x @ T_e` when edge_cartesian applies. The per-node "
        "node_cartesian stack carries its own independent depth."
    )
    doc_so2_attn_res = (
        "Depth-wise attention residual mode across the internal SO(2) layer "
        "history inside each interaction block. Must be one of `none`, "
        "`independent`, or `dependent`."
    )
    attn_res_modes = {"none", "independent", "dependent"}
    radial_so2_modes = {"none", "degree", "degree_channel"}
    doc_radial_so2_mode = (
        "Dynamic radial degree mixer mode inside SO(2) convolution. "
        "`none` applies elementwise radial modulation. "
        "`degree` uses an edge-conditioned cross-degree kernel "
        "`W[l_in,l_out,|m|](r)` shared by all channels. "
        "`degree_channel` uses `W[l_in,l_out,|m|,c](r)`, optionally low-rank "
        "when `radial_so2_rank > 0`. "
        "This setting has no effect on blocks that take the Cartesian path "
        "(edge_cartesian with degree 1 or 2), where the dynamic radial degree "
        "mixer is bypassed."
    )
    doc_radial_so2_rank = (
        "Low-rank channel factorization rank for `radial_so2_mode=degree_channel`. "
        "`0` uses the full per-channel dynamic degree kernel."
    )
    doc_n_focus = (
        "Number of parallel focus streams used only inside the SO(2) convolution."
    )
    doc_focus_dim = "Hidden width per focus stream inside the SO(2) convolution. `0` means using `channels`."
    doc_n_atten_head = (
        "Number of attention heads when aggregating messages in SO(2) "
        "convolution. 0 applies a plain envelope-weighted scatter-sum. When >0, "
        "the attention width must be divisible by `n_atten_head`, and envelope-gated "
        "grouped softmax attention with output-side head gate is applied. Attention uses "
        "`w**2 * exp(logit)` in the numerator and "
        "`zeta + sum(w**2 * exp(logit))` in the denominator."
    )
    doc_atten_f_mix = (
        "If True, merge all SO(2) focus streams into one attention stream after "
        "rotate-back. Attention heads split `n_focus * focus_dim` (or "
        "`n_focus * channels` when `focus_dim=0`) instead of each focus stream "
        "independently. The default False preserves per-focus attention."
    )
    doc_atten_v_proj = (
        "If True, apply an explicit degree-aware value projection inside SO(2) "
        "attention. The default False keeps the raw rotated message as the "
        "attention value."
    )
    doc_atten_o_proj = (
        "If True, apply an explicit degree-aware output projection after the "
        "SO(2) attention output gate. The default False keeps the legacy output "
        "path without this projection."
    )
    doc_ffn_neurons = (
        "Hidden width for block FFNs and the final scalar output FFN. "
        "`>0` uses the same explicit width for both. "
        "`0` lets each path resolve its own width from `channels`: "
        "`4 * channels` without GLU, `(8 / 3) * channels` with GLU, "
        "then round up to a multiple of 32."
    )
    doc_ffn_blocks = (
        "Number of FFN sublayers per interaction block. An integer applies to "
        "every block; a list (JAX and PyTorch Exportable backends) gives one "
        "value per block, e.g. `[1, 1, 2, 2]` with `l_schedule: [2, 3, 4, 4]` "
        "to deepen the higher-degree blocks, whose many-body terms carry the "
        "largest angular content. Every value must be at least 1. The hidden "
        "width of every sublayer is set independently by `ffn_neurons`."
    )
    doc_sandwich_norm = (
        "Pre/post-norm switches for residual branches. Use [so2_pre, so2_post, ffn_pre, ffn_post] to "
        "enable pre-norm before and post-norm after SO(2) and FFN operations."
    )
    doc_mlp_bias = (
        "Whether to use bias in equivariant layers. When False, removes bias from:\n"
        "- SO3Linear: l=0 bias\n"
        "- SO2Linear: l=0 bias\n"
        "- GatedActivation: gate linear bias\n"
        "- DepthAttnRes: input-dependent query projection\n"
        "- EnvironmentInitialEmbedding MLPs: rbf_proj_layer1/2 and g_layer1/2\n"
        "Attention logit and output-gate parameters in SO(2) convolution "
        "are always bias-free."
    )
    doc_layer_scale = (
        "If True, apply learnable LayerScale (init 1e-3) on residual branches: "
        "SO(2) branch uses per-focus-channel scales "
        "(shape `(n_focus, focus_dim)`) on each SO(2) mixing layer, "
        "and FFN branch uses per-channel scales (shape `(channels,)`) on each "
        "FFN residual branch."
    )
    doc_full_attn_res = (
        "Descriptor-level full attention residual mode over the unit history "
        "`[x0, so2_0, ffn_0_0, ffn_0_1, ..., so2_1, ffn_1_0, ffn_1_1, ...]`. "
        "`independent` uses learned query vectors, while `dependent` derives "
        "the query from the current SeZM state before the SO(2) unit, before "
        "each FFN unit, and before the final aggregation. Must be one of "
        "`none`, `independent`, or `dependent`. Cannot be enabled together "
        "with `block_attn_res`."
    )
    doc_s2_activation = (
        "Two booleans `[so2_enabled, ffn_enabled]`. "
        "`so2_enabled=true` makes the SO(2) gated activation path use "
        '`activation_function="silu"`. '
        "`ffn_enabled=true` makes the block-internal FFN path use "
        '`activation_function="silu"` and `glu_activation=true`. '
        "S2-grid resolutions are resolved automatically per block. The tensor-product "
        "SO(2) grid uses the message-passing lmax as `[2 * mmax + 4, ceil_even(3 * lmax + 2)]`, "
        "and the tensor-product FFN grid is lifted from the node lmax to `[max(R_phi, R_theta), max(R_phi, R_theta)]`. "
        "Lebedev branches use the smallest packaged rule with precision at "
        "least `3 * lmax`. "
        "The final scalar output FFN is unchanged."
    )
    doc_ffn_so3_grid = (
        "If True, use the Wigner-D SO(3) grid in the block-internal FFN. "
        "This option takes precedence over the FFN grid path and ignores "
        "`s2_activation[1]`; the SO(2) branch still follows `s2_activation[0]`."
    )
    doc_node_wise_s2 = (
        "If True, enable an edge-local S2 pointwise product branch between "
        "source and destination node features inside the SO(2) convolution."
    )
    doc_node_wise_so3 = (
        "If True, enable the corresponding edge-local SO(3) Wigner-D grid-net "
        "branch. It uses the source side as query and the destination side as "
        "context. When enabled together with `node_wise_s2`, the SO(3) branch "
        "is used for this path."
    )
    doc_message_node_s2 = (
        "If True, enable a post-aggregation S2 pointwise product branch between "
        "hidden messages and destination node features inside the SO(2) convolution."
    )
    doc_message_node_so3 = (
        "If True, enable the corresponding post-aggregation SO(3) Wigner-D "
        "grid-net branch. The message is used as query and the node state as "
        "context. When enabled together with `message_node_s2`, the SO(3) "
        "branch is used for this path."
    )
    doc_so3_readout = (
        "Read-out FFN mode for the final l=0 descriptor. `none` applies a "
        "degree-0 scalar FFN to the l=0 slice only; l>0 coefficients are "
        "discarded before the read-out. `glu` and `mlp` apply a full equivariant "
        "FFN on the SO(3) Wigner-D grid so l>0 geometry is folded into l=0 "
        "before the scalar is extracted; the value selects the quadratic grid "
        "product (`glu`) or the polynomial point-wise grid MLP (`mlp`). The "
        "read-out degree equals the node degree of the last interaction block; "
        "the Wigner-D frame order is `readout_kmax`."
    )
    doc_readout_kmax = (
        "Wigner-D frame order of the SO(3) read-out grid, or `null` to use `kmax`."
    )
    doc_readout_layers = (
        "Number of stacked equivariant residual read-out FFNs (default 1). Each "
        "layer is an `x + FFN(x)` residual block sharing the read-out degree; "
        "intermediate layers keep the full SO(3) tensor so high-degree geometry "
        "keeps folding into l=0, and only the final layer slices the l=0 channel."
    )
    doc_readout_norm = (
        "Whether to apply an equivariant RMS normalization to the node features "
        "before the read-out."
    )
    doc_lebedev_quadrature = (
        "Either one boolean applied to both S2 branches, or two booleans "
        "`[so2_enabled, ffn_enabled]` aligned with `s2_activation`. If a branch "
        "is enabled here, its S2 projector uses packaged Lebedev quadrature "
        "rules instead of the tensor-product sphere grid. The default enables "
        "Lebedev quadrature for both S2 branches."
    )
    doc_grid_mlp = (
        "Either one boolean applied to every grid path, or three booleans "
        "`[node_wise, message_node, ffn]` selecting the polynomial point-wise "
        "grid MLP operation per grid path. The grid MLP projects the two grid "
        "fields, multiplies them point-wise, and projects the result back to "
        "grid channels. On any path whose `grid_branch` entry is positive it is "
        "overridden by branch mixing, and it has no effect on the final `l=0` "
        "output head."
    )
    doc_grid_branch = (
        "Either one non-negative integer applied to every grid path, or three "
        "integers `[node_wise, message_node, ffn]` setting the number of "
        "scalar-routed polynomial product branches per grid path. `0` disables "
        "branch mixing on that path; positive values select branch mixing and "
        "take precedence over `grid_mlp`. Branch weights are computed from "
        "`l=0` scalar features only, while each branch is a quadratic product "
        "of two channel-mixed grid fields. The `node_wise` and `message_node` "
        "entries control the SO(2) convolution cross-grid paths, and the `ffn` "
        "entry controls the block-internal FFN grid path."
    )
    doc_kmax = (
        "Maximum Wigner-D frame order used by SO(3) grid nets. The frame set is "
        "`[0, -1, 1, ..., -kmax, kmax]`. `kmax=1` is the default low-cost "
        "setting that opens odd/antisymmetric coupling paths. The gamma grid is "
        "resolved internally from `kmax`."
    )
    doc_activation_function = (
        f"Base activation function for helper MLPs, the SO(2) gated activation "
        f"path, and the final scalar output FFN. Supported activation functions "
        f"are {list_to_doc(ACTIVATION_FN_DICT.keys())}. "
        f'It is overridden to `"silu"` only on paths whose `s2_activation` '
        f"switch is enabled."
    )
    doc_glu_activation = (
        "Base GLU switch for FFN (e.g., silu -> swiglu, gelu -> geglu). "
        "The block-internal FFN overrides this to `true` when `s2_activation[1]=true`, "
        "while the final scalar output FFN keeps the user-provided value."
    )
    doc_use_amp = (
        "If True, use automatic mixed precision (AMP) with bfloat16 on CUDA "
        "during training. This can improve speed and reduce memory usage. "
        "Enabling this option is recommended on GPUs with native bfloat16 support. "
        "Disable it on GPUs without native bfloat16 support to avoid runtime "
        "errors or additional conversion overhead."
    )
    doc_add_chg_spin_ebd = (
        "Whether to add frame-level charge and spin conditions to the descriptor "
        "type embedding."
    )
    doc_default_chg_spin = (
        "Default frame-level charge and spin conditions `[charge, spin]`. "
        "This option is used only when `add_chg_spin_ebd` is enabled. "
        "If set, the value is used when explicit `charge_spin` data are "
        "not provided, including during `.pt2` inference. Fine-tuning takes "
        "the value of the pretrained model unless it is set here."
    )
    doc_moe = (
        "Mixture of experts (MoE) of the feed-forward networks of the "
        "interaction blocks and of the read-out: every atom is computed with "
        "weights that depend on the task of the model, on its element and, "
        "through a router, on the charge and spin multiplicity of its frame "
        "(with `add_chg_spin_ebd`). Every branch of a multi-task model is a "
        "task, and a single-task model is one task. An empty section `{}` uses "
        "all of them with the defaults. Before freezing, `dp --pt-expt "
        "moe-merge` merges the experts into a model without MoE, or into one "
        "that keeps the weights of chosen elements."
    )

    doc_exclude_types = (
        "Exclude these pairs from the neural network while retaining analytical "
        "interactions such as ZBL. To exclude them from the entire model, use "
        "`pair_exclude_types` instead."
    )
    doc_precision = f"The precision of the descriptor parameters, supported options are {list_to_doc(PRECISION_DICT.keys())}."
    doc_eps = "Small epsilon for numerical stability in division and normalization."
    doc_trainable = "If the parameters in the descriptor are trainable."
    doc_seed = "Random seed for parameter initialization."
    return [
        Argument("sel", [int, list[int], str], optional=True, default=256, doc=doc_sel),
        Argument(
            "rcut", [float, list[float]], optional=True, default=6.0, doc=doc_rcut
        ),
        Argument(
            "parity",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_parity,
        ),
        Argument(
            "env_exp",
            [int, list[int]],
            optional=True,
            default=[7, 5],
            doc=doc_env_exp,
        ),
        Argument("channels", int, optional=True, default=64, doc=doc_channels),
        Argument(
            "basis_type", str, optional=True, default="bessel", doc=doc_basis_type
        ),
        Argument("n_radial", int, optional=True, default=16, doc=doc_n_radial),
        Argument(
            "radial_mlp",
            list[int],
            optional=True,
            default=[0],
            doc=doc_radial_mlp,
        ),
        Argument(
            "edge_norm",
            [bool, list],
            optional=True,
            default=True,
            doc=doc_edge_norm,
        ),
        Argument(
            "density_floor",
            [float, None],
            optional=True,
            default=None,
            doc=supported_backends("jax", "pt_expt") + doc_density_floor,
        ),
        Argument(
            "use_env_seed",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_use_env_seed,
        ),
        Argument(
            "random_gamma",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_random_gamma,
        ),
        Argument(
            "edge_cartesian",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_edge_cartesian,
        ),
        Argument(
            "node_cartesian",
            [str, int],
            optional=True,
            default="none",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_cartesian,
        ),
        Argument("lmax", int, optional=True, default=3, doc=doc_lmax),
        Argument(
            "l_schedule", list[int], optional=True, default=None, doc=doc_l_schedule
        ),
        Argument(
            "mmax",
            [int, None],
            optional=True,
            default=1,
            doc=doc_mmax,
        ),
        Argument(
            "kmax",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_kmax,
        ),
        Argument(
            "m_schedule", list[int], optional=True, default=None, doc=doc_m_schedule
        ),
        Argument(
            "extra_node_l",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_extra_node_l,
        ),
        Argument("n_blocks", int, optional=True, default=3, doc=doc_n_blocks),
        Argument("so2_norm", bool, optional=True, default=False, doc=doc_so2_norm),
        Argument(
            "mixing_layers",
            [int, list[int]],
            optional=True,
            default=4,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa4"]["mixing_layers"]],
            doc=doc_mixing_layers,
        ),
        Argument(
            "so2_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_so2_attn_res,
        ),
        Argument(
            "radial_so2_mode",
            str,
            optional=True,
            default="degree_channel",
            extra_check=lambda x: x in radial_so2_modes,
            extra_check_errmsg="must be one of 'none', 'degree', or 'degree_channel'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_radial_so2_mode,
        ),
        Argument(
            "radial_so2_rank",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be non-negative",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_radial_so2_rank,
        ),
        Argument("n_focus", int, optional=True, default=1, doc=doc_n_focus),
        Argument(
            "focus_dim",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_focus_dim,
        ),
        Argument("n_atten_head", int, optional=True, default=1, doc=doc_n_atten_head),
        Argument(
            "atten_f_mix",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_f_mix,
        ),
        Argument(
            "atten_v_proj",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_v_proj,
        ),
        Argument(
            "atten_o_proj",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_atten_o_proj,
        ),
        Argument(
            "ffn_neurons",
            int,
            optional=True,
            default=0,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=doc_ffn_neurons,
        ),
        Argument(
            "grid_mlp",
            [bool, list[bool]],
            optional=True,
            default=False,
            extra_check=lambda x: isinstance(x, bool) or len(x) == 3,
            extra_check_errmsg="must be a boolean or a list of three booleans: [node_wise, message_node, ffn]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_grid_mlp,
        ),
        Argument(
            "grid_branch",
            [int, list[int]],
            optional=True,
            default=0,
            extra_check=lambda x: (
                (isinstance(x, int) and x >= 0)
                or (
                    isinstance(x, list)
                    and len(x) == 3
                    and all(isinstance(i, int) and i >= 0 for i in x)
                )
            ),
            extra_check_errmsg="must be a non-negative int or a list of three non-negative ints: [node_wise, message_node, ffn]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_grid_branch,
        ),
        Argument(
            "env_seed_embed_dim",
            int,
            optional=True,
            doc=supported_backends("pt_expt")
            + "Internal width of the initial environment embedding. Zero uses "
            "the node width capped at 128 (default).",
        ),
        Argument(
            "use_element_prior",
            bool,
            optional=True,
            doc=supported_backends("pt_expt")
            + "Condition the type embeddings on standardized periodic-table "
            "properties of the elements in `type_map` (default False).",
        ),
        Argument(
            "ffn_blocks",
            [int, list[int]],
            optional=True,
            default=1,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_ffn_blocks,
        ),
        Argument(
            "sandwich_norm",
            list[bool],
            optional=True,
            default=[False, True, True, False],
            doc=supported_backends("pt", "jax", "pt_expt") + doc_sandwich_norm,
        ),
        Argument(
            "mlp_bias",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_mlp_bias,
        ),
        Argument(
            "layer_scale",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_layer_scale,
        ),
        Argument(
            "full_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_full_attn_res,
        ),
        Argument(
            "block_attn_res",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in attn_res_modes,
            extra_check_errmsg="must be one of 'none', 'independent', or 'dependent'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_block_attn_res,
        ),
        Argument(
            "s2_activation",
            list[bool],
            optional=True,
            default=[False, True],
            extra_check=lambda x: len(x) == 2,
            extra_check_errmsg="must be a list of two booleans: [so2_activation, ffn_activation]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_s2_activation,
        ),
        Argument(
            "ffn_so3_grid",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_ffn_so3_grid,
        ),
        Argument(
            "node_wise_s2",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_wise_s2,
        ),
        Argument(
            "node_wise_so3",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_node_wise_so3,
        ),
        Argument(
            "message_node_s2",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_message_node_s2,
        ),
        Argument(
            "message_node_so3",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_message_node_so3,
        ),
        Argument(
            "so3_readout",
            str,
            optional=True,
            default="none",
            extra_check=lambda x: x in ("none", "glu", "mlp"),
            extra_check_errmsg="must be one of 'none', 'glu', or 'mlp'",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_so3_readout,
        ),
        Argument(
            "readout_kmax",
            [int, None],
            optional=True,
            default=None,
            doc=supported_backends("jax", "pt_expt") + doc_readout_kmax,
        ),
        Argument(
            "readout_layers",
            int,
            optional=True,
            default=1,
            extra_check=lambda x: x >= 1,
            extra_check_errmsg="must be >= 1",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_readout_layers,
        ),
        Argument(
            "readout_norm",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_readout_norm,
        ),
        Argument(
            "lebedev_quadrature",
            [bool, list[bool]],
            optional=True,
            default=True,
            extra_check=lambda x: isinstance(x, bool) or len(x) == 2,
            extra_check_errmsg="must be a boolean or a list of two booleans: [so2_quadrature, ffn_quadrature]",
            doc=supported_backends("pt", "jax", "pt_expt") + doc_lebedev_quadrature,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument(
            "glu_activation",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_glu_activation,
        ),
        Argument(
            "use_amp",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_use_amp,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_add_chg_spin_ebd,
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_default_chg_spin,
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument("precision", str, optional=True, default="float32", doc=doc_precision),
        Argument(
            "eps",
            float,
            optional=True,
            default=1e-7,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_eps,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        moe_argument(doc_moe),
    ]
