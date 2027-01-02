# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 Repinit and Repformer settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_FIELD_ALIASES,
)
from deepmd.dpmodel.options.layers import (
    embedding,
    environment,
)
from deepmd.dpmodel.options.layers.residual import (
    _ACTIVATION,
    _updates,
)

_THREE_BODY = "Used only when ``use_three_body`` is enabled. "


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
            doc=embedding.CONCAT_TEBD,
        ),
        embedding.precision(),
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
        *environment.environment(),
        *embedding.initialization(),
        Argument(
            "add_tebd_to_repinit_out",
            bool,
            optional=True,
            default=False,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa2"]["add_tebd_to_repinit_out"]],
            doc="Add the type embedding to the output of ``repinit`` before ``repformer``.",
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=embedding.USE_ECONF,
        ),
        Argument(
            "use_tebd_bias", bool, optional=True, default=False, doc=embedding.TEBD_BIAS
        ),
    ]


def dpa2_repinit_args() -> list[Argument]:
    return [
        Argument("rcut", float, doc="Cutoff radius in Å for initialization."),
        Argument("rcut_smth", float, doc=environment.RCUT_SMTH),
        Argument(
            "nsel",
            [int, str],
            doc=environment.MIXED_SEL
            + " Set both ``rcut`` and ``nsel`` above the corresponding Repformer values.",
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[25, 50, 100],
            doc=embedding.NEURON,
        ),
        Argument(
            "axis_neuron", int, optional=True, default=16, doc=embedding.AXIS_NEURON
        ),
        Argument("tebd_dim", int, optional=True, default=8, doc=embedding.TEBD_DIM),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=embedding.TEBD_INPUT_MODE,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=environment.SET_DAVG_ZERO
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
            doc=embedding.TYPE_ONE_SIDE,
        ),
        Argument(
            "resnet_dt",
            bool,
            optional=True,
            default=False,
            doc=embedding.RESNET_DT + " Leave this disabled for DPA2 compression.",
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
            doc=_THREE_BODY + embedding.NEURON,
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
                + environment.MIXED_SEL
                + " Across all three neighborhoods, larger cutoffs require equal "
                "or larger capacities."
            ),
        ),
    ]


def dpa2_repformer_args() -> list[Argument]:
    return [
        Argument("rcut", float, doc="Cutoff radius in Å for message passing."),
        Argument("rcut_smth", float, doc=environment.RCUT_SMTH),
        Argument(
            "nsel",
            [int, str],
            doc=(
                environment.MIXED_SEL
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
        Argument(
            "axis_neuron", int, optional=True, default=4, doc=embedding.AXIS_NEURON
        ),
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
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=environment.SET_DAVG_ZERO,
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
