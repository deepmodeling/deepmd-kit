# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA3 RepFlow settings."""

from dargs import (
    Argument,
)

from deepmd.dpmodel.definition.names import (
    REPFLOW_FIELD_ALIASES,
)
from deepmd.dpmodel.options.layers import (
    embedding,
    environment,
)
from deepmd.dpmodel.options.layers.residual import (
    _ACTIVATION,
    _updates,
)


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
            doc=embedding.CONCAT_TEBD,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc="Add the frame condition to the type embedding. "
            + embedding.CHARGE_SPIN,
        ),
        embedding.default_chg_spin(),
        Argument(
            "activation_function", str, optional=True, default="silu", doc=_ACTIVATION
        ),
        embedding.precision(),
        *environment.environment(),
        *embedding.initialization(
            trainable_doc=(
                "Train type and electronic state embeddings and RepFlow projections. "
                "Residual scales in ``res_residual`` mode remain trainable. When "
                "these projections are frozen, the scales are initialized to zero."
            ),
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
        Argument("e_sel", [int, str], doc=environment.MIXED_SEL + " Must be positive."),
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
            doc=environment.MIXED_SEL
            + " The first ``a_sel`` edge slots are eligible for "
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
        Argument(
            "axis_neuron", int, optional=True, default=4, doc=embedding.AXIS_NEURON
        ),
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
