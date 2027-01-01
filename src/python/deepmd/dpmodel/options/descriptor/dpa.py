# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 and DPA3 representations and their update blocks."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.options.descriptor.fields import (
    DESCRIPTOR_FIELD_ALIASES,
    REPFLOW_FIELD_ALIASES,
)

from ..common import (
    ACTIVATION_CHOICES,
)
from . import (
    fields,
)

_ACTIVATION = f"Activation function. Supported values are {ACTIVATION_CHOICES}"
_THREE_BODY = "Used only when ``use_three_body`` is enabled. "


def _updates(style: str, residual: float, initialization: str) -> list[Argument]:
    """Declare how Repformer and RepFlow combine updates to each representation."""
    return [
        Argument(
            "update_style",
            str,
            optional=True,
            default=style,
            doc=(
                "For n updates, ``res_avg`` sums the representation and all updates "
                "and divides by ``sqrt(n + 1)``. ``res_incr`` divides the sum of the "
                "updates by ``sqrt(n)`` before adding it to the representation. "
                "``res_residual`` adds updates with learned residual weights."
            ),
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=residual,
            doc="Initial weight scale in ``res_residual`` mode. See ``update_residual_init``.",
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default=initialization,
            doc=(
                "In ``res_residual`` mode, ``norm`` draws residual weights from a "
                "zero-mean normal distribution with standard deviation ``update_residual``. "
                "With ``const``, each weight starts at ``update_residual``. "
                "Frozen projections start with zero residual weights."
            ),
        ),
    ]


def descrpt_dpa2_args() -> list[Argument]:
    return [
        Argument(
            "repinit",
            dict,
            dpa2_repinit_args(),
            doc="Build initial atom features from distances, directions and atom types.",
        ),
        Argument(
            "repformer",
            dict,
            dpa2_repformer_args(),
            doc="Refine the initial atom features by exchanging messages over a shorter range.",
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=fields.CONCAT_TEBD,
        ),
        fields.precision(),
        Argument(
            "smooth",
            bool,
            optional=True,
            default=True,
            doc=(
                "Apply the smooth cutoff to attention weights and to neighbor sums "
                "used to build rotational invariants."
            ),
        ),
        *fields.environment(),
        *fields.initialization(),
        Argument(
            "add_tebd_to_repinit_out",
            bool,
            optional=True,
            default=False,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa2"]["add_tebd_to_repinit_out"]],
            doc="Add the type embedding to the output of ``repinit`` before ``repformer``.",
        ),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=fields.USE_ECONF
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=False, doc=fields.TEBD_BIAS
        ),
    ]


def dpa2_repinit_args() -> list[Argument]:
    return [
        Argument("rcut", float, doc="Cutoff radius in Å for initialization."),
        Argument("rcut_smth", float, doc=fields.RCUT_SMTH),
        Argument(
            "nsel",
            [int, str],
            doc=fields.MIXED_SEL
            + " Set both ``rcut`` and ``nsel`` above the corresponding Repformer values.",
        ),
        Argument(
            "neuron", list[int], optional=True, default=[25, 50, 100], doc=fields.NEURON
        ),
        Argument("axis_neuron", int, optional=True, default=16, doc=fields.AXIS_NEURON),
        Argument("tebd_dim", int, optional=True, default=8, doc=fields.TEBD_DIM),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=fields.TEBD_INPUT_MODE,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=fields.SET_DAVG_ZERO
            + " Keep this enabled with ``concat`` or an unsmoothed type gate. "
            "Otherwise vacant slots can depend on the first atom's type, and "
            "reordering atoms or crossing the cutoff can change the energy abruptly.",
        ),
        Argument(
            "activation_function", str, optional=True, default="tanh", doc=_ACTIVATION
        ),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=fields.TYPE_ONE_SIDE,
        ),
        Argument(
            "resnet_dt",
            bool,
            optional=True,
            default=False,
            doc=fields.RESNET_DT + " Leave this disabled for DPA2 compression.",
        ),
        Argument(
            "use_three_body",
            bool,
            optional=True,
            default=False,
            doc="Append a three-body representation to the initial atom features.",
        ),
        Argument(
            "three_body_neuron",
            list[int],
            optional=True,
            default=[2, 4, 8],
            doc=_THREE_BODY + fields.NEURON,
        ),
        Argument(
            "three_body_rcut",
            float,
            optional=True,
            default=4.0,
            doc=_THREE_BODY + "Three-body cutoff radius in Å.",
        ),
        Argument(
            "three_body_rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc=(
                _THREE_BODY
                + "Distance in Å where smoothing begins. The switch reaches zero "
                "at ``three_body_rcut``."
            ),
        ),
        Argument(
            "three_body_sel",
            [int, str],
            optional=True,
            default=40,
            doc=(
                _THREE_BODY
                + fields.MIXED_SEL
                + " Across all three neighborhoods, larger cutoffs require equal "
                "or larger capacities."
            ),
        ),
    ]


def dpa2_repformer_args() -> list[Argument]:
    return [
        Argument("rcut", float, doc="Cutoff radius in Å for message passing."),
        Argument("rcut_smth", float, doc=fields.RCUT_SMTH),
        Argument(
            "nsel",
            [int, str],
            doc=(
                fields.MIXED_SEL
                + " This limits bounded neighborhoods. Full neighborhoods retain "
                "all eligible neighbors. With ``smooth`` enabled, Repformer uses "
                "``nsel`` to normalize neighbor sums. Otherwise it uses the valid "
                "neighbor count, and the energy can jump at the cutoff."
            ),
        ),
        Argument(
            "nlayers", int, optional=True, default=3, doc="Number of Repformer layers."
        ),
        Argument(
            "g1_dim",
            int,
            optional=True,
            default=128,
            doc="Width of the invariant atom features ``g1``.",
        ),
        Argument(
            "g2_dim",
            int,
            optional=True,
            default=16,
            doc="Width of the invariant pair features ``g2``.",
        ),
        Argument("axis_neuron", int, optional=True, default=4, doc=fields.AXIS_NEURON),
        Argument(
            "direct_dist",
            bool,
            optional=True,
            default=False,
            doc=(
                "Initialize ``g2`` from pair distances and ``h2`` from displacement "
                "vectors, both divided by ``rcut``. Otherwise use the smoothed "
                "environment matrix."
            ),
        ),
        Argument(
            "update_g1_has_conv",
            bool,
            optional=True,
            default=True,
            doc="Update ``g1`` by convolution.",
        ),
        Argument(
            "update_g1_has_drrd",
            bool,
            optional=True,
            default=True,
            doc="Build rotational invariants from neighbor features ``g1`` and pair vectors ``h2``.",
        ),
        Argument(
            "update_g1_has_grrg",
            bool,
            optional=True,
            default=True,
            doc="Build rotational invariants from pair features ``g2`` and pair vectors ``h2``.",
        ),
        Argument(
            "update_g1_has_attn",
            bool,
            optional=True,
            default=True,
            doc="Include local self-attention in the ``g1`` update.",
        ),
        Argument(
            "update_g2_has_g1g1",
            bool,
            optional=True,
            default=True,
            doc="Update ``g2`` using the product of the two atoms' ``g1`` features.",
        ),
        Argument(
            "update_g2_has_attn",
            bool,
            optional=True,
            default=True,
            doc="Include gated self-attention in the ``g2`` update.",
        ),
        Argument(
            "use_sqrt_nnei",
            bool,
            optional=True,
            default=True,
            doc=(
                "Divide the neighbor sums for rotational invariants by the square "
                "root of the count. Otherwise divide by the count itself. With "
                "``smooth``, the count is ``nsel``. Without it, the count is the "
                "number of valid neighbors."
            ),
        ),
        Argument(
            "g1_out_conv",
            bool,
            optional=True,
            default=True,
            doc="Keep the convolution separate from the combined ``g1`` network update.",
        ),
        Argument(
            "g1_out_mlp",
            bool,
            optional=True,
            default=True,
            doc="Keep the atom's own network update separate from the combined ``g1`` update.",
        ),
        Argument(
            "update_h2",
            bool,
            optional=True,
            default=False,
            doc="Update the equivariant pair vectors ``h2``.",
        ),
        Argument(
            "attn1_hidden",
            int,
            optional=True,
            default=64,
            doc="Hidden width of local attention for ``g1``.",
        ),
        Argument(
            "attn1_nhead",
            int,
            optional=True,
            default=4,
            doc="Number of local attention heads for ``g1``.",
        ),
        Argument(
            "attn2_hidden",
            int,
            optional=True,
            default=16,
            doc="Hidden width of pair attention for ``g2`` and ``h2``.",
        ),
        Argument(
            "attn2_nhead",
            int,
            optional=True,
            default=4,
            doc="Number of pair attention heads for ``g2`` and ``h2``.",
        ),
        Argument(
            "attn2_has_gate",
            bool,
            optional=True,
            default=False,
            doc=(
                "Multiply pair attention logits by the dot product of the two "
                "``h2`` vectors before softmax. This dot product always weights the output."
            ),
        ),
        Argument(
            "activation_function", str, optional=True, default="tanh", doc=_ACTIVATION
        ),
        *_updates("res_avg", 0.001, "norm"),
        Argument(
            "set_davg_zero", bool, optional=True, default=True, doc=fields.SET_DAVG_ZERO
        ),
        Argument(
            "trainable_ln",
            bool,
            optional=True,
            default=True,
            doc="Train the layer normalization shift and scale.",
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc="Regularization constant for layer normalization. A null value selects 1e-5.",
        ),
    ]


def descrpt_dpa3_args() -> list[Argument]:
    return [
        Argument(
            "repflow",
            dict,
            dpa3_repflow_args(),
            doc="Update node, edge and angle features with RepFlow.",
        ),
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=False,
            doc=fields.CONCAT_TEBD,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc="Add the frame condition to the type embedding. " + fields.CHARGE_SPIN,
        ),
        fields.default_chg_spin(),
        Argument(
            "activation_function", str, optional=True, default="silu", doc=_ACTIVATION
        ),
        fields.precision(),
        *fields.environment(),
        *fields.initialization(
            trainable_doc=(
                "Train type and electronic state embeddings and RepFlow projections. "
                "Residual scales in ``res_residual`` mode remain trainable. When "
                "these projections are frozen, the scales are initialized to zero."
            ),
        ),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=fields.USE_ECONF
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=False, doc=fields.TEBD_BIAS
        ),
        Argument(
            "use_loc_mapping",
            bool,
            optional=True,
            default=True,
            doc=(
                "Use each periodic image's local atom index to look up its features. "
                "Disable this option when exchanging atom features across ranks."
            ),
        ),
    ]


def dpa3_repflow_args() -> list[Argument]:
    return [
        Argument(
            "n_dim",
            int,
            optional=True,
            default=128,
            doc="Width of the node (atom) features.",
        ),
        Argument(
            "e_dim",
            int,
            optional=True,
            default=64,
            doc="Width of the edge (pair) features.",
        ),
        Argument(
            "a_dim",
            int,
            optional=True,
            default=64,
            doc="Width of the angle (three-body) features.",
        ),
        Argument(
            "nlayers", int, optional=True, default=6, doc="Number of RepFlow layers."
        ),
        Argument("e_rcut", float, doc="Edge cutoff radius in Å."),
        Argument(
            "e_rcut_smth",
            float,
            doc=(
                "Distance in Å where the polynomial edge switch begins to decrease. "
                "With ``use_exp_switch``, this sets the exponential decay scale."
            ),
        ),
        Argument("e_sel", [int, str], doc=fields.MIXED_SEL + " Must be positive."),
        Argument("a_rcut", float, doc="Angle cutoff radius in Å, at most ``e_rcut``."),
        Argument(
            "a_rcut_smth",
            float,
            doc=(
                "Distance in Å where the polynomial angle switch begins to decrease. "
                "With ``use_exp_switch``, this sets the exponential decay scale."
            ),
        ),
        Argument(
            "a_sel",
            [int, str],
            doc=fields.MIXED_SEL + " The first ``a_sel`` edge slots are eligible for "
            "angle updates. Use a value from zero through ``e_sel``.",
        ),
        Argument(
            "a_compress_rate",
            int,
            optional=True,
            default=0,
            doc=(
                "Zero disables compression of angular messages. For a positive "
                "rate c, the node width is ``k = a_dim // c``. Each of the two "
                "edges receives ``k * a_compress_e_rate / 2`` channels. Both "
                "``k * a_compress_e_rate`` and ``a_dim * a_compress_e_rate / c`` "
                "must be even integers."
            ),
        ),
        Argument(
            "a_compress_e_rate",
            int,
            optional=True,
            default=1,
            doc="Multiplier for the compressed edge width in angular messages.",
        ),
        Argument(
            "a_compress_use_split",
            bool,
            optional=True,
            default=False,
            doc=(
                "Keep leading channels for angle compression. Each compressed "
                "width must fit its input. When disabled, use learned projections."
            ),
        ),
        Argument(
            "n_multi_edge_message",
            int,
            optional=True,
            default=1,
            doc="Number of edge message heads in the node update.",
        ),
        Argument("axis_neuron", int, optional=True, default=4, doc=fields.AXIS_NEURON),
        Argument(
            "fix_stat_std",
            float,
            optional=True,
            default=0.3,
            doc="Use this fixed standard deviation for normalization. Set zero to estimate it from data.",
        ),
        Argument(
            "skip_stat",
            bool,
            optional=True,
            default=False,
            doc="Use a standard deviation of 0.3, overriding ``fix_stat_std``.",
        ),
        Argument(
            "update_angle",
            bool,
            optional=True,
            default=True,
            doc="Include angle messages in edge and angle updates.",
        ),
        *_updates("res_residual", 0.1, "const"),
        Argument(
            "optim_update",
            bool,
            optional=True,
            default=True,
            doc="Project each input separately and sum the projections for edge and angle messages.",
        ),
        Argument(
            "smooth_edge_update",
            bool,
            optional=True,
            default=False,
            doc=(
                "Project a zero vector outside the angular neighborhood. Enable this "
                "for a continuous angular contribution at ``a_rcut`` with a polynomial "
                "switch. The exponential switch only approaches zero. When disabled, "
                "the projection uses the edge features outside the neighborhood and "
                "the energy can jump at the cutoff."
            ),
        ),
        Argument(
            "edge_init_use_dist",
            bool,
            optional=True,
            default=False,
            alias=[REPFLOW_FIELD_ALIASES["edge_init_use_dist"]],
            doc=(
                "Initialize edge features from distances without an activation. "
                "Otherwise apply the activation to the embedding of smoothed inverse distances."
            ),
        ),
        Argument(
            "use_exp_switch",
            bool,
            optional=True,
            default=False,
            alias=[REPFLOW_FIELD_ALIASES["use_exp_switch"]],
            doc=(
                "Use an exponential switch for edge and angle updates. Choose "
                "``e_rcut_smth`` and ``a_rcut_smth`` so the weights are negligible at "
                "``e_rcut`` and ``a_rcut``, respectively. For example, use an edge "
                "smoothing scale of 5.3 Å for a 6.0 Å cutoff and an angle smoothing "
                "scale of 3.5 Å for a 4.0 Å cutoff."
            ),
        ),
        Argument(
            "use_dynamic_sel",
            bool,
            optional=True,
            default=False,
            doc=(
                "Skip empty slots in fixed-width neighbor lists and adjust message "
                "normalization with ``sel_reduce_factor``. The capacity limits still "
                "apply. Choose ``e_sel`` and ``a_sel`` to cover the largest neighborhoods "
                "in your data. Requires ``smooth_edge_update``."
            ),
        ),
        Argument(
            "sel_reduce_factor",
            float,
            optional=True,
            default=10.0,
            doc=(
                "With ``use_dynamic_sel``, use ``e_sel / sel_reduce_factor`` and "
                "``a_sel / sel_reduce_factor`` as the neighbor counts for normalization. "
                "The factor must be positive."
            ),
        ),
        Argument(
            "sequential_update",
            bool,
            optional=True,
            default=False,
            doc=(
                "Within each layer, update edges, then angles, then edges from "
                "angles, then nodes. Each stage uses the latest features. Otherwise "
                "all updates use the layer inputs. Requires ``update_angle`` and "
                "``update_style`` set to ``res_residual``."
            ),
        ),
    ]
