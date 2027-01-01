# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 and DPA3 representations and their update blocks."""

from collections.abc import (
    Callable,
)

from dargs import (
    Argument,
)

from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
    REPFLOW_FIELD_ALIASES,
)
from deepmd.dpmodel.descriptor.dpa2 import (
    DescrptDPA2,
    RepformerArgs,
    RepinitArgs,
)
from deepmd.dpmodel.descriptor.dpa3 import (
    DescrptDPA3,
    RepFlowArgs,
)

from ..common import (
    ACTIVATION_CHOICES,
    component_field,
)
from . import (
    fields,
)

_ACTIVATION = f"Activation function. Supported values are {ACTIVATION_CHOICES}"
_THREE_BODY = "Used only when ``use_three_body`` is enabled. "


def _updates(field: Callable[..., Argument]) -> list[Argument]:
    """Declare how Repformer and RepFlow combine updates to each representation."""
    return [
        field(
            "update_style",
            str,
            doc=(
                "For n updates, ``res_avg`` sums the representation and all updates "
                "and divides by ``sqrt(n + 1)``. ``res_incr`` divides the sum of the "
                "updates by ``sqrt(n)`` before adding it to the representation. "
                "``res_residual`` adds updates with learned residual weights."
            ),
        ),
        field(
            "update_residual",
            float,
            doc="Initial weight scale in ``res_residual`` mode. See ``update_residual_init``.",
        ),
        field(
            "update_residual_init",
            str,
            doc=(
                "In ``res_residual`` mode, ``norm`` draws residual weights from a "
                "zero-mean normal distribution with standard deviation ``update_residual``. "
                "With ``const``, each weight starts at ``update_residual``. "
                "Frozen projections start with zero residual weights."
            ),
        ),
    ]


def descrpt_dpa2_args() -> list[Argument]:
    field = component_field(DescrptDPA2)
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
        field("concat_output_tebd", bool, doc=fields.CONCAT_TEBD),
        fields.precision(),
        field(
            "smooth",
            bool,
            doc=(
                "Apply the smooth cutoff to attention weights and to neighbor sums "
                "used to build rotational invariants."
            ),
        ),
        *fields.environment(field),
        *fields.initialization(field),
        field(
            "add_tebd_to_repinit_out",
            bool,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa2"]["add_tebd_to_repinit_out"]],
            doc="Add the type embedding to the output of ``repinit`` before ``repformer``.",
        ),
        field("use_econf_tebd", bool, doc=fields.USE_ECONF),
        field("use_tebd_bias", bool, doc=fields.TEBD_BIAS),
    ]


def dpa2_repinit_args() -> list[Argument]:
    field = component_field(RepinitArgs)
    return [
        Argument("rcut", float, doc="Cutoff radius in Å for initialization."),
        Argument("rcut_smth", float, doc=fields.RCUT_SMTH),
        Argument(
            "nsel",
            [int, str],
            doc=fields.MIXED_SEL
            + " Set both ``rcut`` and ``nsel`` above the corresponding Repformer values.",
        ),
        field("neuron", list[int], doc=fields.NEURON),
        field("axis_neuron", int, doc=fields.AXIS_NEURON),
        field("tebd_dim", int, doc=fields.TEBD_DIM),
        field("tebd_input_mode", str, doc=fields.TEBD_INPUT_MODE),
        field(
            "set_davg_zero",
            bool,
            doc=fields.SET_DAVG_ZERO
            + " Keep this enabled with ``concat`` or an unsmoothed type gate. "
            "Otherwise vacant slots can depend on the first atom's type, and "
            "reordering atoms or crossing the cutoff can change the energy abruptly.",
        ),
        field("activation_function", str, doc=_ACTIVATION),
        field("type_one_side", bool, doc=fields.TYPE_ONE_SIDE),
        field(
            "resnet_dt",
            bool,
            doc=fields.RESNET_DT + " Leave this disabled for DPA2 compression.",
        ),
        field(
            "use_three_body",
            bool,
            doc="Append a three-body representation to the initial atom features.",
        ),
        field("three_body_neuron", list[int], doc=_THREE_BODY + fields.NEURON),
        field(
            "three_body_rcut",
            float,
            doc=_THREE_BODY + "Three-body cutoff radius in Å.",
        ),
        field(
            "three_body_rcut_smth",
            float,
            doc=(
                _THREE_BODY
                + "Distance in Å where smoothing begins. The switch reaches zero "
                "at ``three_body_rcut``."
            ),
        ),
        field(
            "three_body_sel",
            [int, str],
            doc=(
                _THREE_BODY
                + fields.MIXED_SEL
                + " Across all three neighborhoods, larger cutoffs require equal "
                "or larger capacities."
            ),
        ),
    ]


def dpa2_repformer_args() -> list[Argument]:
    field = component_field(RepformerArgs)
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
        field("nlayers", int, doc="Number of Repformer layers."),
        field("g1_dim", int, doc="Width of the invariant atom features ``g1``."),
        field("g2_dim", int, doc="Width of the invariant pair features ``g2``."),
        field("axis_neuron", int, doc=fields.AXIS_NEURON),
        field(
            "direct_dist",
            bool,
            doc=(
                "Initialize ``g2`` from pair distances and ``h2`` from displacement "
                "vectors, both divided by ``rcut``. Otherwise use the smoothed "
                "environment matrix."
            ),
        ),
        field("update_g1_has_conv", bool, doc="Update ``g1`` by convolution."),
        field(
            "update_g1_has_drrd",
            bool,
            doc="Build rotational invariants from neighbor features ``g1`` and pair vectors ``h2``.",
        ),
        field(
            "update_g1_has_grrg",
            bool,
            doc="Build rotational invariants from pair features ``g2`` and pair vectors ``h2``.",
        ),
        field(
            "update_g1_has_attn",
            bool,
            doc="Include local self-attention in the ``g1`` update.",
        ),
        field(
            "update_g2_has_g1g1",
            bool,
            doc="Update ``g2`` using the product of the two atoms' ``g1`` features.",
        ),
        field(
            "update_g2_has_attn",
            bool,
            doc="Include gated self-attention in the ``g2`` update.",
        ),
        field(
            "use_sqrt_nnei",
            bool,
            doc=(
                "Divide the neighbor sums for rotational invariants by the square "
                "root of the count. Otherwise divide by the count itself. With "
                "``smooth``, the count is ``nsel``. Without it, the count is the "
                "number of valid neighbors."
            ),
        ),
        field(
            "g1_out_conv",
            bool,
            doc="Keep the convolution separate from the combined ``g1`` network update.",
        ),
        field(
            "g1_out_mlp",
            bool,
            doc="Keep the atom's own network update separate from the combined ``g1`` update.",
        ),
        field("update_h2", bool, doc="Update the equivariant pair vectors ``h2``."),
        field("attn1_hidden", int, doc="Hidden width of local attention for ``g1``."),
        field("attn1_nhead", int, doc="Number of local attention heads for ``g1``."),
        field(
            "attn2_hidden",
            int,
            doc="Hidden width of pair attention for ``g2`` and ``h2``.",
        ),
        field(
            "attn2_nhead",
            int,
            doc="Number of pair attention heads for ``g2`` and ``h2``.",
        ),
        field(
            "attn2_has_gate",
            bool,
            doc=(
                "Multiply pair attention logits by the dot product of the two "
                "``h2`` vectors before softmax. This dot product always weights the output."
            ),
        ),
        field("activation_function", str, doc=_ACTIVATION),
        *_updates(field),
        field("set_davg_zero", bool, doc=fields.SET_DAVG_ZERO),
        field(
            "trainable_ln", bool, doc="Train the layer normalization shift and scale."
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
    field = component_field(DescrptDPA3)
    return [
        Argument(
            "repflow",
            dict,
            dpa3_repflow_args(),
            doc="Update node, edge and angle features with RepFlow.",
        ),
        field("concat_output_tebd", bool, doc=fields.CONCAT_TEBD),
        field(
            "add_chg_spin_ebd",
            bool,
            doc="Add the frame condition to the type embedding. " + fields.CHARGE_SPIN,
        ),
        fields.default_chg_spin(field),
        field("activation_function", str, doc=_ACTIVATION),
        fields.precision(),
        *fields.environment(field),
        *fields.initialization(
            field,
            trainable_doc=(
                "Train type and electronic state embeddings and RepFlow projections. "
                "Residual scales in ``res_residual`` mode remain trainable. When "
                "these projections are frozen, the scales are initialized to zero."
            ),
        ),
        field("use_econf_tebd", bool, doc=fields.USE_ECONF),
        field("use_tebd_bias", bool, doc=fields.TEBD_BIAS),
        field(
            "use_loc_mapping",
            bool,
            doc=(
                "Use each periodic image's local atom index to look up its features. "
                "Disable this option when exchanging atom features across ranks."
            ),
        ),
    ]


def dpa3_repflow_args() -> list[Argument]:
    field = component_field(RepFlowArgs)
    return [
        field("n_dim", int, doc="Width of the node (atom) features."),
        field("e_dim", int, doc="Width of the edge (pair) features."),
        field("a_dim", int, doc="Width of the angle (three-body) features."),
        field("nlayers", int, doc="Number of RepFlow layers."),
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
        field(
            "a_compress_rate",
            int,
            doc=(
                "Zero disables compression of angular messages. For a positive "
                "rate c, the node width is ``k = a_dim // c``. Each of the two "
                "edges receives ``k * a_compress_e_rate / 2`` channels. Both "
                "``k * a_compress_e_rate`` and ``a_dim * a_compress_e_rate / c`` "
                "must be even integers."
            ),
        ),
        field(
            "a_compress_e_rate",
            int,
            doc="Multiplier for the compressed edge width in angular messages.",
        ),
        field(
            "a_compress_use_split",
            bool,
            doc=(
                "Keep leading channels for angle compression. Each compressed "
                "width must fit its input. When disabled, use learned projections."
            ),
        ),
        field(
            "n_multi_edge_message",
            int,
            doc="Number of edge message heads in the node update.",
        ),
        field("axis_neuron", int, doc=fields.AXIS_NEURON),
        field(
            "fix_stat_std",
            float,
            doc="Use this fixed standard deviation for normalization. Set zero to estimate it from data.",
        ),
        field(
            "skip_stat",
            bool,
            doc="Use a standard deviation of 0.3, overriding ``fix_stat_std``.",
        ),
        field(
            "update_angle",
            bool,
            doc="Include angle messages in edge and angle updates.",
        ),
        *_updates(field),
        field(
            "optim_update",
            bool,
            doc="Project each input separately and sum the projections for edge and angle messages.",
        ),
        field(
            "smooth_edge_update",
            bool,
            doc=(
                "Project a zero vector outside the angular neighborhood. Enable this "
                "for a continuous angular contribution at ``a_rcut`` with a polynomial "
                "switch. The exponential switch only approaches zero. When disabled, "
                "the projection uses the edge features outside the neighborhood and "
                "the energy can jump at the cutoff."
            ),
        ),
        field(
            "edge_init_use_dist",
            bool,
            alias=[REPFLOW_FIELD_ALIASES["edge_init_use_dist"]],
            doc=(
                "Initialize edge features from distances without an activation. "
                "Otherwise apply the activation to the embedding of smoothed inverse distances."
            ),
        ),
        field(
            "use_exp_switch",
            bool,
            alias=[REPFLOW_FIELD_ALIASES["use_exp_switch"]],
            doc=(
                "Use an exponential switch for edge and angle updates. Choose "
                "``e_rcut_smth`` and ``a_rcut_smth`` so the weights are negligible at "
                "``e_rcut`` and ``a_rcut``, respectively. For example, use an edge "
                "smoothing scale of 5.3 Å for a 6.0 Å cutoff and an angle smoothing "
                "scale of 3.5 Å for a 4.0 Å cutoff."
            ),
        ),
        field(
            "use_dynamic_sel",
            bool,
            doc=(
                "Skip empty slots in fixed-width neighbor lists and adjust message "
                "normalization with ``sel_reduce_factor``. The capacity limits still "
                "apply. Choose ``e_sel`` and ``a_sel`` to cover the largest neighborhoods "
                "in your data. Requires ``smooth_edge_update``."
            ),
        ),
        field(
            "sel_reduce_factor",
            float,
            doc=(
                "With ``use_dynamic_sel``, use ``e_sel / sel_reduce_factor`` and "
                "``a_sel / sel_reduce_factor`` as the neighbor counts for normalization. "
                "The factor must be positive."
            ),
        ),
        field(
            "sequential_update",
            bool,
            doc=(
                "Within each layer, update edges, then angles, then edges from "
                "angles, then nodes. Each stage uses the latest features. Otherwise "
                "all updates use the layer inputs. Requires ``update_angle`` and "
                "``update_style`` set to ``res_residual``."
            ),
        ),
    ]
