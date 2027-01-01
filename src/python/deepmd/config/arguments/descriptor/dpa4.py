# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 and DPA4C descriptor settings."""

from collections.abc import (
    Callable,
)

from dargs import (
    Argument,
)

from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
)
from deepmd.dpmodel.descriptor.dpa4 import (
    DEFAULT_ENV_EXP,
    DEFAULT_RADIAL_MLP,
    DEFAULT_S2_ACTIVATION,
    DEFAULT_SANDWICH_NORM,
    DescrptDPA4,
)
from deepmd.dpmodel.descriptor.dpa4_nn.utils import (
    ATTN_RES_MODES,
    RADIAL_SO2_MODES,
    SO3_READOUT_MODES,
)
from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.geometry import (
    SUPPORTED_CHANNELS,
    SUPPORTED_LMAX,
)

from ..common import (
    ACTIVATION_CHOICES,
    component_field,
    valid_pairs,
)
from ..experts import (
    moe_argument,
)
from . import (
    fields,
)

_DENSITY_FLOOR = (
    "A positive value sets the normalization floor to this multiple of the "
    "mean neighborhood mass measured during training. For each atom, sum the "
    "squared cutoff weights of its neighbors to obtain this mass. The floor "
    "limits amplification in sparse neighborhoods. "
)

_FULL_NEIGHBORS = (
    "Use every eligible neighbor within each cutoff. You can omit ``sel``. "
    "Values such as ``auto`` and ``auto:factor`` neither trigger a neighbor "
    "survey nor affect normalization."
)
_ATTN_RES = (
    "The ``independent`` mode learns queries. The ``dependent`` mode derives "
    "queries from the current state. Select ``none`` to disable this attention."
)
_GRID_PATHS = (
    "A single value applies to all paths. Lists follow "
    "``[node_wise, message_node, ffn]``. The final readout is independent."
)


def _radial_basis(field: Callable[..., Argument]) -> list[Argument]:
    return [
        field(
            "basis_type",
            str,
            doc=(
                "Use ``bessel`` or ``gaussian`` to train the frequencies or centers. "
                "Use ``bessel/fix`` or ``gaussian/fix`` to keep them fixed."
            ),
        ),
        field("n_radial", int, doc="Number of radial basis functions."),
    ]


def descrpt_dpa4c_args() -> list[Argument]:
    """Return the DPA4C descriptor arguments."""
    field = component_field(DescrptDPA4C)
    return [
        Argument("sel", str, optional=True, doc=_FULL_NEIGHBORS),
        Argument(
            "rcut",
            [float, list[float]],
            optional=True,
            default=6.0,
            doc=(
                "Supply one positive cutoff in Å for all blocks or a non-increasing "
                "list of ``n_blocks`` positive cutoffs in Å. The first cutoff sets "
                "the range of the neighbor graph and radial basis. Each block uses "
                "its own cutoff for messages."
            ),
        ),
        field(
            "channels",
            int,
            doc=(
                "Width of scalar and edge features. For standard profiles, "
                f"choose from {', '.join(map(str, SUPPORTED_CHANNELS))}."
            ),
        ),
        field(
            "lmax",
            int,
            doc=f"Maximum angular degree. Choose from {', '.join(map(str, SUPPORTED_LMAX))}.",
        ),
        *_radial_basis(field),
        field(
            "radial_modes",
            int,
            doc=(
                "Number of shared radial profiles that each ordered pair of atom "
                "types mixes with its own coefficients. At zero, each pair rescales "
                "one shared radial function."
            ),
        ),
        field(
            "n_blocks",
            int,
            doc=(
                "Number of message-passing blocks, at least one. Each block adds "
                "one hop to the receptive field. Use ``rcut`` to set each hop's range."
            ),
        ),
        field(
            "exclude_types",
            list[list[int]],
            extra_check=valid_pairs,
            doc=fields.EXCLUDE_TYPES,
        ),
        Argument(
            "precision", str, optional=True, default="float32", doc=fields.PRECISION
        ),
        field("trainable", bool, doc=fields.TRAINABLE),
        field(
            "add_chg_spin_ebd",
            bool,
            doc=(
                "Condition the central type embedding and the hidden state of "
                "the ordered type-pair encoder on the frame. " + fields.CHARGE_SPIN
            ),
        ),
        fields.default_chg_spin(
            field,
            " The default also applies to isolated atoms without an explicit "
            "reference condition. Compression requires a default and supports "
            "one condition per request.",
        ),
        field(
            "density_floor",
            float,
            doc=_DENSITY_FLOOR + "Use zero for a fixed floor.",
        ),
        field(
            "degree_channels",
            [list[int], None],
            doc=(
                "Supply 3 to 5 positive integer widths, one per degree starting "
                "at zero. The first sets ``channels`` and must be a multiple of 8. "
                "No width may exceed the first. The list length sets ``lmax`` to "
                "that length minus one. Omit ``degree_channels`` to use the standard "
                "profile derived from ``channels`` and ``lmax``, as required for native "
                "spin and compression."
            ),
        ),
        field(
            "swiglu_width_multiple",
            int,
            doc=(
                "Round SwiGLU hidden widths up to a multiple of this positive "
                "integer in the radial and pair encoders and, when enabled, the "
                "charge and spin multiplicity embedding."
            ),
        ),
        field("seed", [int, None], doc=fields.SEED),
    ]


def descrpt_se_zm_args() -> list[Argument]:
    """Return the DPA4 descriptor arguments."""
    field = component_field(DescrptDPA4)

    def mode(name: str, choices: tuple[str, ...], doc: str) -> Argument:
        allowed = ", ".join(map(repr, choices))
        return field(
            name,
            str,
            extra_check=lambda x: x in choices,
            extra_check_errmsg=f"must be one of {allowed}",
            doc=doc + " Use lowercase mode names.",
        )

    return [
        field("sel", [int, list[int], str], doc=_FULL_NEIGHBORS),
        field(
            "rcut",
            [float, list[float]],
            doc=(
                "Supply one positive cutoff in Å for all blocks or one per block "
                "in any order. The largest cutoff sets the range of the neighbor "
                "graph. With zero blocks, supply a scalar."
            ),
        ),
        field(
            "parity",
            bool,
            doc=(
                "Enforce equivariance under reflections as well as rotations (O(3)). "
                "DPA4.5 presets enable this option. Native-spin models always enforce it."
            ),
        ),
        Argument(
            "env_exp",
            [int, list[int]],
            optional=True,
            default=list(DEFAULT_ENV_EXP),
            doc=(
                "C³ cutoff envelope exponents for the radial basis and messages, "
                "in that order. A zero first entry disables the radial-basis "
                "envelope. A single positive integer sets the message exponent "
                "and disables the radial-basis envelope. Larger exponents give "
                "weaker suppression."
            ),
        ),
        field("channels", int, doc="Channels per spherical harmonic coefficient."),
        *_radial_basis(field),
        Argument(
            "radial_mlp",
            list[int],
            optional=True,
            default=list(DEFAULT_RADIAL_MLP),
            doc=(
                "Hidden widths of the radial network. Zero selects ``channels``. "
                "The output projection covers all degrees up to the initial node degree."
            ),
        ),
        field(
            "edge_norm",
            [bool, list[bool]],
            extra_check=lambda x: isinstance(x, bool) or len(x) == 3,
            extra_check_errmsg="must be a boolean or three booleans [radial, film, focus]",
            doc=(
                "Use one boolean for all sites or ``[radial, film, focus]`` to "
                "control RMS normalization of the radial network, FiLM logits "
                "and focus scores. Disabling radial normalization preserves the "
                "decay of the radial signal near the cutoff. If SO(2) "
                "post-normalization is enabled, it then uses a unit variance floor."
            ),
        ),
        field(
            "density_floor",
            [float, None],
            doc=_DENSITY_FLOOR
            + "Each cutoff has its own mean. The measured floor initializes the "
            "trainable attention null mass, with ``eps`` added in the denominator. "
            "Use ``null`` for a fixed geometric floor at each cutoff.",
        ),
        field(
            "use_env_seed",
            bool,
            doc=(
                "Use local geometry to modulate the initial scalar features and "
                "initialize any higher degrees. Disabling this leaves only atom-local "
                "scalar features before message passing. Native spin requires this option."
            ),
        ),
        field(
            "random_gamma",
            bool,
            doc=(
                "Sample an independent roll about each edge's local +Z axis on "
                "each training pass. Inference and Hessian-vector products use a fixed frame."
            ),
        ),
        field(
            "edge_cartesian",
            bool,
            doc=(
                "In blocks of message-passing degree 1 or 2, use a global-frame "
                "Cartesian rank-2 tensor product on each edge. This bypasses radial "
                "degree mixing and is incompatible with node-wise and message-node "
                "grid products. Other blocks keep the SO(2) path."
            ),
        ),
        field(
            "node_cartesian",
            [str, int],
            doc=(
                "In blocks of message-passing degree 1 or 2, couple the aggregated "
                "message to the destination node with a Cartesian rank-2 tensor "
                "product, independently of ``edge_cartesian``. Use ``default:N`` for "
                "N one-sided layers or ``parity:N`` for N symmetrized layers. "
                "An integer N means ``default:N``. Enabling ``parity`` forces the "
                "symmetrized product. Use 0 or ``none`` to disable this option."
            ),
        ),
        field(
            "lmax",
            int,
            doc=(
                "Maximum degree for every block without ``l_schedule``. With zero "
                "blocks, this sets the initial degree before adding ``extra_node_l``."
            ),
        ),
        field(
            "l_schedule",
            list[int],
            doc=(
                "A nonempty list sets each block's degree and overrides ``lmax`` "
                "and ``n_blocks``. An empty list selects zero blocks and retains "
                "``lmax`` for the initial embedding. If the degree increases, set "
                "both ``full_attn_res`` and ``block_attn_res`` to ``none``."
            ),
        ),
        field(
            "mmax",
            [int, None],
            doc=(
                "Without ``m_schedule``, the maximum absolute SO(2) order ``|m|`` "
                "is the smaller of ``mmax`` and the block's degree. Set ``mmax`` "
                "to ``null`` to use each block's degree."
            ),
        ),
        field(
            "kmax",
            int,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=(
                "Maximum absolute Wigner-D frame order on SO(3) grids. Choose "
                "an integer from zero through the maximum message-passing degree. "
                "Each block caps the order at its own degree. Zero keeps only order "
                "0. A value of 1 also includes orders -1 and +1 where available, "
                "allowing odd couplings."
            ),
        ),
        field(
            "m_schedule",
            list[int],
            doc=(
                "Supply one maximum absolute order per block, from zero through "
                "that block's degree. This list overrides ``mmax``."
            ),
        ),
        field(
            "extra_node_l",
            int,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=(
                "Increase the node degree above the message-passing degree by this "
                "amount. The initial node degree is the maximum block degree plus "
                "``extra_node_l``, or ``lmax + extra_node_l`` with zero blocks."
            ),
        ),
        field(
            "n_blocks",
            int,
            doc=(
                "Number of interaction blocks without ``l_schedule``. With zero "
                "blocks, use a scalar ``rcut`` and enable ``use_env_seed`` to include "
                "local geometry even in scalar features."
            ),
        ),
        field(
            "so2_norm",
            bool,
            doc="Apply equivariant RMS normalization between SO(2) mixing layers.",
        ),
        field(
            "mixing_layers",
            [int, list[int]],
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa4"]["mixing_layers"]],
            doc=(
                "Set one mixing depth for all blocks or one per block. Zero keeps "
                "one Cartesian product on Cartesian edges. On the SO(2) path, "
                "zero reduces to per-degree radial scaling without rotations only "
                "when ``radial_so2_mode`` is ``none`` and no node-wise grid product "
                "is active. Set the node depth separately with ``node_cartesian``."
            ),
        ),
        mode(
            "so2_attn_res",
            ATTN_RES_MODES,
            "Attend to SO(2) layer outputs within each block. " + _ATTN_RES,
        ),
        mode(
            "radial_so2_mode",
            RADIAL_SO2_MODES,
            "Use ``none`` for elementwise radial modulation. To mix degrees at "
            "each SO(2) order, use ``degree`` for one kernel shared by all channels "
            "or ``degree_channel`` for a kernel per channel. Cartesian edges bypass "
            "this mixing.",
        ),
        field(
            "radial_so2_rank",
            int,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be non-negative",
            doc=(
                "Channel factorization rank for ``radial_so2_mode`` set to "
                "``degree_channel``. Zero uses the full per-channel kernel."
            ),
        ),
        field("n_focus", int, doc="Number of parallel SO(2) focus streams."),
        field(
            "focus_dim",
            int,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc="Width of one focus stream. Zero selects ``channels``.",
        ),
        field(
            "n_atten_head",
            int,
            doc=(
                "Use zero for a mass-normalized envelope-weighted sum. A positive head count enables "
                "gated softmax attention and must divide the width of one focus "
                "stream, or the combined width when ``atten_f_mix`` is enabled. "
                "A ``focus_dim`` of zero selects ``channels``."
            ),
        ),
        field(
            "atten_f_mix",
            bool,
            doc=(
                "Combine all focus streams before attention, giving a width of "
                "``n_focus`` times the width of one stream."
            ),
        ),
        field(
            "atten_v_proj",
            bool,
            doc="Project attention values separately for each degree.",
        ),
        field(
            "atten_o_proj",
            bool,
            doc="Project the gated attention output separately for each degree.",
        ),
        field(
            "ffn_neurons",
            int,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be >= 0",
            doc=(
                "Set one hidden width for the block and readout feed-forward networks "
                "(FFNs). At zero, each network uses ``4 * channels`` without GLU "
                "or ``8 * channels / 3`` with GLU, rounded up to a multiple of 32."
            ),
        ),
        field(
            "grid_mlp",
            [bool, list[bool]],
            extra_check=lambda x: isinstance(x, bool) or len(x) == 3,
            extra_check_errmsg="must be a boolean or three booleans [node_wise, message_node, ffn]",
            doc="Apply a pointwise polynomial network on the grid. " + _GRID_PATHS,
        ),
        field(
            "grid_branch",
            [int, list[int]],
            extra_check=lambda x: (
                (isinstance(x, int) and x >= 0)
                or (
                    isinstance(x, list)
                    and len(x) == 3
                    and all(isinstance(i, int) and i >= 0 for i in x)
                )
            ),
            extra_check_errmsg="must be a non-negative integer or three non-negative integers [node_wise, message_node, ffn]",
            doc=(
                "Number of polynomial product branches per grid path. Zero disables "
                "branch mixing. A positive count uses scalar features to weight "
                "the branches and overrides ``grid_mlp`` on that path. " + _GRID_PATHS
            ),
        ),
        field(
            "env_seed_embed_dim",
            int,
            doc=(
                "Width of the initial environment embedding. Zero selects "
                "``min(channels, 128)``. Supply a positive width to override it."
            ),
        ),
        field(
            "use_element_prior",
            bool,
            doc=(
                "Condition type embeddings on periodic-table properties. Supply "
                "one element symbol per type in ``type_map``. Features are standardized "
                "over the full periodic table before selecting these elements."
            ),
        ),
        field(
            "ffn_blocks",
            [int, list[int]],
            doc=(
                "Number of FFN layers in each block. Supply one positive integer "
                "for all blocks or one per block. For example, ``[1, 1, 2, 2]`` "
                "adds a second layer to the last two blocks."
            ),
        ),
        Argument(
            "sandwich_norm",
            list[bool],
            optional=True,
            default=list(DEFAULT_SANDWICH_NORM),
            doc=(
                "Use ``[so2_pre, so2_post, ffn_pre, ffn_post]`` to control normalization "
                "before and after the SO(2) and FFN operations."
            ),
        ),
        field(
            "mlp_bias",
            bool,
            doc=(
                "Enable biases for scalar outputs, activation gates, query projections "
                "and environment embeddings. SO(2) attention logits and output gates "
                "remain bias-free."
            ),
        ),
        field(
            "layer_scale",
            bool,
            doc=(
                "Learn a residual scale per channel in each FFN and per focus "
                "channel in each SO(2) mixing layer. Scales start at 1e-3."
            ),
        ),
        mode(
            "full_attn_res",
            ATTN_RES_MODES,
            "Attend to individual SO(2) and FFN outputs across blocks. "
            "Mutually exclusive with ``block_attn_res``. " + _ATTN_RES,
        ),
        mode(
            "block_attn_res",
            ATTN_RES_MODES,
            "Attend to block summaries, each a sum of SO(2) and FFN outputs. "
            "Mutually exclusive with ``full_attn_res``. " + _ATTN_RES,
        ),
        Argument(
            "s2_activation",
            list[bool],
            optional=True,
            default=list(DEFAULT_S2_ACTIVATION),
            extra_check=lambda x: len(x) == 2,
            extra_check_errmsg="must be two booleans [so2_enabled, ffn_enabled]",
            doc=(
                "Set ``[so2_enabled, ffn_enabled]`` for spherical-grid activations. "
                "The first flag multiplies two intermediate SO(2) fields on the "
                "sphere. The second selects the grid operation for the block FFN "
                "unless ``ffn_so3_grid`` is enabled. The scalar channels supply a "
                "sigmoid gate on all coefficients and a SwiGLU addition to degree zero. "
                "Grid sizes are automatic. The final scalar FFN is unchanged."
            ),
        ),
        field(
            "ffn_so3_grid",
            bool,
            doc="Use a Wigner-D SO(3) grid for the block FFN, overriding ``s2_activation[1]``.",
        ),
        field(
            "node_wise_s2",
            bool,
            doc="Multiply source and destination features pointwise on a spherical grid per edge.",
        ),
        field(
            "node_wise_so3",
            bool,
            doc=(
                "Combine source and destination features on a Wigner-D SO(3) grid "
                "per edge, overriding ``node_wise_s2``."
            ),
        ),
        field(
            "message_node_s2",
            bool,
            doc="Multiply the aggregated message and destination features on a spherical grid.",
        ),
        field(
            "message_node_so3",
            bool,
            doc=(
                "Combine the aggregated message and destination features on a "
                "Wigner-D SO(3) grid, overriding ``message_node_s2``."
            ),
        ),
        mode(
            "so3_readout",
            SO3_READOUT_MODES,
            "Use ``none`` to process only degree-zero scalars. To include higher "
            "degrees before extracting scalars, use ``glu`` for a quadratic product "
            "or ``mlp`` for a pointwise polynomial network on an SO(3) grid.",
        ),
        field(
            "readout_kmax",
            [int, None],
            doc=(
                "Maximum absolute frame order of the SO(3) readout grid. Use "
                "``null`` to inherit ``kmax`` or a non-negative integer to override "
                "it. The readout degree caps the order."
            ),
        ),
        field(
            "readout_layers",
            int,
            extra_check=lambda x: x >= 1,
            extra_check_errmsg="must be >= 1",
            doc=(
                "Number of residual readout layers. In ``glu`` and ``mlp`` modes, "
                "intermediate layers retain all degrees. In ``none`` mode, every "
                "layer uses only scalars."
            ),
        ),
        field(
            "readout_norm",
            bool,
            doc="Apply equivariant RMS normalization before readout independently of block normalization.",
        ),
        field(
            "lebedev_quadrature",
            [bool, list[bool]],
            extra_check=lambda x: isinstance(x, bool) or len(x) == 2,
            extra_check_errmsg="must be a boolean or two booleans [so2_enabled, ffn_enabled]",
            doc=(
                "Select Lebedev quadrature for spherical grids. Use one boolean for "
                "both paths or ``[so2_enabled, ffn_enabled]`` in ``s2_activation`` order. "
                "Disabled paths use a tensor-product grid."
            ),
        ),
        field(
            "activation_function",
            str,
            doc=(
                "Base activation for the embedding networks, SO(2) gates and FFNs. "
                f"Supported activations are {ACTIVATION_CHOICES} "
                "See ``s2_activation`` for overrides."
            ),
        ),
        field(
            "glu_activation",
            bool,
            doc=(
                "Use gated linear units (GLU) in the FFNs. The block FFN always "
                "uses GLU when ``s2_activation[1]`` or ``ffn_so3_grid`` is enabled. "
                "The readout retains the configured value."
            ),
        ),
        field(
            "add_chg_spin_ebd",
            bool,
            doc="Add the frame condition to the type embedding. " + fields.CHARGE_SPIN,
        ),
        fields.default_chg_spin(
            field, " The default also applies during ``.pt2`` inference."
        ),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            extra_check=valid_pairs,
            doc=fields.EXCLUDE_TYPES,
        ),
        field("precision", str, doc=fields.PRECISION),
        field(
            "eps", float, doc="Regularization constant for division and normalization."
        ),
        field("trainable", bool, doc=fields.TRAINABLE),
        field("seed", [int, None], doc=fields.SEED),
        moe_argument(
            "Mix experts in the block and readout FFNs. Routing depends on the "
            "task and, when enabled, the element and the frame's charge and spin "
            "multiplicity. Routing without ``add_chg_spin_ebd`` requires element weights."
        ),
    ]
