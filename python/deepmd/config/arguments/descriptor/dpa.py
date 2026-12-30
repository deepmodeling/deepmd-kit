# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 and DPA3 representations and their update blocks."""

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
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    component_field,
    list_to_doc,
)

_NEIGHBOR_CAPACITY = (
    "Maximum number of neighbors. Use an integer or ``auto:factor`` to estimate "
    "the capacity from the maximum training count, scaled by the factor and "
    "rounded up to a multiple of four. ``auto`` uses a factor of 1.1."
)
_UPDATE_STYLE = (
    "For n updates to a representation, `res_avg` sums the representation "
    "and all updates and divides by sqrt(n+1). `res_incr` divides the sum "
    "of the updates by sqrt(n) before adding it to the representation. "
    "`res_residual` adds updates with learned residual weights."
)
_RESIDUAL = "Initial scale of the residual weights in `res_residual` mode."
_RESIDUAL_INIT = "Initialize residual weights with `norm` or `const`."


def descrpt_dpa2_args() -> list[Argument]:
    field = component_field(DescrptDPA2)
    doc_repinit = "Arguments for the `repinit` block, which builds the initial atom-wise representations before `repformer`."
    doc_repformer = "Arguments for the `repformer` block, which refines the representations produced by `repinit`."
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_smooth = (
        "Whether to use smoothness in processes such as attention weights calculation."
    )
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_trainable = "Whether the parameters in the embedding net are trainable."
    doc_seed = "Random seed for parameter initialization."
    doc_add_tebd_to_repinit_out = "Whether to add the type embedding to the output of `repinit` before passing it to `repformer`."
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    return [
        Argument("repinit", dict, dpa2_repinit_args(), doc=doc_repinit),
        Argument("repformer", dict, dpa2_repformer_args(), doc=doc_repformer),
        field("concat_output_tebd", bool, doc=doc_concat_output_tebd),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        field("smooth", bool, doc=doc_smooth),
        field("exclude_types", list[list[int]], doc=doc_exclude_types),
        field("env_protection", float, doc=doc_env_protection),
        field("trainable", bool, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        field(
            "add_tebd_to_repinit_out",
            bool,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa2"]["add_tebd_to_repinit_out"]],
            doc=doc_add_tebd_to_repinit_out,
        ),
        field("use_econf_tebd", bool, doc=doc_use_econf_tebd),
        field("use_tebd_bias", bool, doc=doc_use_tebd_bias),
    ]


def dpa2_repinit_args() -> list[Argument]:
    field = component_field(RepinitArgs)
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = (
        "Distance in Å where smoothing begins. The switch reaches zero at `rcut`."
    )
    doc_neuron = (
        "Number of neurons in each hidden layer of the embedding net. "
        "When two layers are of the same size or one layer is twice as large as the previous layer, "
        "a skip connection is built."
    )
    doc_axis_neuron = "Size of the submatrix of `G` (the embedding matrix) used to build the descriptor."
    doc_tebd_dim = "Dimension of the atom-type embedding (`tebd`)."
    doc_tebd_input_mode = (
        "How the atom-type embedding (`tebd`) is fed into the descriptor. Supported modes are ['concat', 'strip'].\n\n"
        "- 'concat': Concatenate the type embedding with the smoothed radial information as the combined input to the embedding network. "
        "When `type_one_side` is False, the input is `input_ij = concat([r_ij, tebd_j, tebd_i])`. When `type_one_side` is True, the input is `input_ij = concat([r_ij, tebd_j])`. "
        "The output is `out_ij = embedding(input_ij)` for the pair-wise representation of atom i with neighbor j.\n"
        "- 'strip': Use a separate embedding network for the type embedding and combine its output with the radial embedding-network output. "
        "When `type_one_side` is False, the input is `input_t = concat([tebd_j, tebd_i])`. When `type_one_side` is True, the input is `input_t = tebd_j`. "
        "The output is `out_ij = embedding_t(input_t) * embedding_s(r_ij) + embedding_s(r_ij)` for the pair-wise representation of atom i with neighbor j."
    )
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT)}"
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection.'
    doc_use_three_body = "Whether to concatenate an additional three-body representation to the `repinit` output descriptor."
    doc_three_body_neuron = (
        "Number of neurons in each hidden layer of the three-body embedding net. "
        "When two layers are of the same size or one layer is twice as large as the previous layer, "
        "a skip connection is built."
    )
    doc_three_body_rcut = "The cut-off radius in the three-body representation."
    doc_three_body_rcut_smth = "Distance in Å where the three-body switch starts to decrease to zero at `three_body_rcut`."

    return [
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=_NEIGHBOR_CAPACITY),
        field("neuron", list, doc=doc_neuron),
        field("axis_neuron", int, doc=doc_axis_neuron),
        field("tebd_dim", int, doc=doc_tebd_dim),
        field("tebd_input_mode", str, doc=doc_tebd_input_mode),
        field("set_davg_zero", bool, doc=doc_set_davg_zero),
        field("activation_function", str, doc=doc_activation_function),
        field("type_one_side", bool, doc=doc_type_one_side),
        field("resnet_dt", bool, doc=doc_resnet_dt),
        field("use_three_body", bool, doc=doc_use_three_body),
        field("three_body_neuron", list, doc=doc_three_body_neuron),
        field("three_body_rcut", float, doc=doc_three_body_rcut),
        field("three_body_rcut_smth", float, doc=doc_three_body_rcut_smth),
        field("three_body_sel", [int, str], doc=_NEIGHBOR_CAPACITY),
    ]


def dpa2_repformer_args() -> list[Argument]:
    field = component_field(RepformerArgs)
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = (
        "Distance in Å where smoothing begins. The switch reaches zero at `rcut`."
    )
    doc_nlayers = "Number of `repformer` layers."
    doc_g1_dim = "Dimension of the `g1` representation, i.e., the rotationally invariant single-atom representation."
    doc_g2_dim = "Dimension of the `g2` representation, i.e., the rotationally invariant pair-atom representation."
    doc_axis_neuron = "Size of the submatrix used in the symmetrization operations."
    doc_direct_dist = "Whether to use the direct distance as input to the embedding net when building `g2`, instead of the smoothed `1/r`."
    doc_update_g1_has_conv = (
        "Whether to include the convolution term when updating `g1`."
    )
    doc_update_g1_has_drrd = "Whether to include the `drrd` term when updating `g1`."
    doc_update_g1_has_grrg = "Whether to include the `grrg` term when updating `g1`."
    doc_update_g1_has_attn = (
        "Whether to include localized self-attention when updating `g1`."
    )
    doc_update_g2_has_g1g1 = "Whether to include the `g1 x g1` term when updating `g2`."
    doc_update_g2_has_attn = (
        "Whether to include gated self-attention when updating `g2`."
    )
    doc_use_sqrt_nnei = "Whether to normalize `symmetrization_op` by the square root of the number of neighbors instead of by the number of neighbors itself."
    doc_g1_out_conv = "Whether to keep the convolutional update of `g1` as a separate branch outside the concatenated MLP update."
    doc_g1_out_mlp = "Whether to keep the self-MLP update of `g1` as a separate branch outside the concatenated MLP update."
    doc_update_h2 = "Whether to update the `h2` representation, i.e., the rotationally equivariant pair representation."
    doc_attn1_hidden = (
        "Hidden dimension of the localized self-attention used to update `g1`."
    )
    doc_attn1_nhead = (
        "Number of heads in the localized self-attention used to update `g1`."
    )
    doc_attn2_hidden = (
        "Hidden dimension of the gated self-attention used to update `g2`."
    )
    doc_attn2_nhead = "Number of heads in the gated self-attention used to update `g2`."
    doc_attn2_has_gate = (
        "Whether to use gating in the gated self-attention used to update `g2`."
    )
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT)}"
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_trainable_ln = (
        "Whether to use trainable shift and scale weights in layer normalization."
    )
    doc_ln_eps = "The epsilon value for layer normalization. The default is 1e-5."

    return [
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=_NEIGHBOR_CAPACITY),
        field("nlayers", int, doc=doc_nlayers),
        field("g1_dim", int, doc=doc_g1_dim),
        field("g2_dim", int, doc=doc_g2_dim),
        field("axis_neuron", int, doc=doc_axis_neuron),
        field("direct_dist", bool, doc=doc_direct_dist),
        field("update_g1_has_conv", bool, doc=doc_update_g1_has_conv),
        field("update_g1_has_drrd", bool, doc=doc_update_g1_has_drrd),
        field("update_g1_has_grrg", bool, doc=doc_update_g1_has_grrg),
        field("update_g1_has_attn", bool, doc=doc_update_g1_has_attn),
        field("update_g2_has_g1g1", bool, doc=doc_update_g2_has_g1g1),
        field("update_g2_has_attn", bool, doc=doc_update_g2_has_attn),
        field("use_sqrt_nnei", bool, doc=doc_use_sqrt_nnei),
        field("g1_out_conv", bool, doc=doc_g1_out_conv),
        field("g1_out_mlp", bool, doc=doc_g1_out_mlp),
        field("update_h2", bool, doc=doc_update_h2),
        field("attn1_hidden", int, doc=doc_attn1_hidden),
        field("attn1_nhead", int, doc=doc_attn1_nhead),
        field("attn2_hidden", int, doc=doc_attn2_hidden),
        field("attn2_nhead", int, doc=doc_attn2_nhead),
        field("attn2_has_gate", bool, doc=doc_attn2_has_gate),
        field("activation_function", str, doc=doc_activation_function),
        field("update_style", str, doc=_UPDATE_STYLE),
        field("update_residual", float, doc=_RESIDUAL),
        field("update_residual_init", str, doc=_RESIDUAL_INIT),
        field("set_davg_zero", bool, doc=doc_set_davg_zero),
        field("trainable_ln", bool, doc=doc_trainable_ln),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc=doc_ln_eps,
        ),
    ]


def descrpt_dpa3_args() -> list[Argument]:
    field = component_field(DescrptDPA3)
    doc_repflow = "Arguments for the `repflow` block, which updates node, edge, and angle representations in DPA3."
    doc_concat_output_tebd = (
        "Whether to concatenate the type embedding to the descriptor output."
    )
    doc_add_chg_spin_ebd = (
        "Whether to add charge and spin embedding to the descriptor. "
        "When enabled, the dedicated `charge_spin` input (shape [nframes, 2], "
        "[charge, spin]) is embedded and added to the type embedding. "
        "When `charge_spin` is missing in the input data, `default_chg_spin` "
        "is used as a fallback if provided."
    )
    doc_default_chg_spin = (
        "Default charge and spin values used as fallback when `charge_spin` "
        "is not provided in the input data. Must be a list of length 2 "
        "[charge, spin]. Only used when `add_chg_spin_ebd` is True."
    )
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT)}"
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_exclude_types = "The excluded pairs of types which have no interaction with each other. For example, `[[0, 1]]` means no interaction between type 0 and type 1."
    doc_env_protection = "Protection parameter to prevent division by zero errors during environment matrix calculations. For example, when using paddings, there may be zero distances of neighbors, which may make division by zero error during environment matrix calculations without protection."
    doc_trainable = "Whether the parameters in the embedding net are trainable."
    doc_seed = "Random seed for parameter initialization."
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."
    doc_use_loc_mapping = (
        "Whether to use local atom index mapping in training or non-parallel inference. "
        "When True, local indexing and mapping are applied to neighbor lists and embeddings during descriptor computation."
    )
    return [
        Argument("repflow", dict, dpa3_repflow_args(), doc=doc_repflow),
        field("concat_output_tebd", bool, doc=doc_concat_output_tebd),
        field("add_chg_spin_ebd", bool, doc=doc_add_chg_spin_ebd),
        field("default_chg_spin", list[float], doc=doc_default_chg_spin),
        field("activation_function", str, doc=doc_activation_function),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        field("exclude_types", list[list[int]], doc=doc_exclude_types),
        field("env_protection", float, doc=doc_env_protection),
        field("trainable", bool, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        field("use_econf_tebd", bool, doc=doc_use_econf_tebd),
        field("use_tebd_bias", bool, doc=doc_use_tebd_bias),
        field("use_loc_mapping", bool, doc=doc_use_loc_mapping),
    ]


def dpa3_repflow_args() -> list[Argument]:
    field = component_field(RepFlowArgs)
    doc_n_dim = "Dimension of the node (atom-wise) representation."
    doc_e_dim = "Dimension of the edge (pair-wise) representation."
    doc_a_dim = "Dimension of the angle (three-body/angular) representation."
    doc_nlayers = "Number of `repflow` layers."
    doc_e_rcut = "The edge cut-off radius."
    doc_e_rcut_smth = "Distance in Å where the edge switch starts to decrease to zero at `e_rcut`. With `use_exp_switch`, this sets the exponential decay scale."
    doc_a_rcut = "The angle cut-off radius."
    doc_a_rcut_smth = "Distance in Å where the angle switch starts to decrease to zero at `a_rcut`. With `use_exp_switch`, this sets the exponential decay scale."
    doc_a_compress_rate = (
        "The compression rate for angular messages. The default value is 0, indicating no compression. "
        " If a non-zero integer c is provided, the node and edge dimensions will be compressed "
        "to a_dim/c and a_dim/2c, respectively, within the angular message."
    )
    doc_a_compress_e_rate = (
        "The extra compression rate for edge in angular message compression. The default value is 1."
        "When using angular message compression with a_compress_rate c and a_compress_e_rate c_e, "
        "the edge dimension will be compressed to (c_e * a_dim / 2c) within the angular message. "
    )
    doc_a_compress_use_split = (
        "Whether to split first sub-vectors instead of linear mapping during angular message compression. "
        "The default value is False."
    )
    doc_n_multi_edge_message = (
        "Number of heads in the multi-edge-message update of node features. "
        "Default is 1, i.e., a single edge-message head."
    )
    doc_axis_neuron = "Size of the submatrix used in the symmetrization operations."
    doc_fix_stat_std = (
        "If non-zero (default is 0.3), use this constant as the normalization standard deviation "
        "instead of computing it from data statistics."
    )
    doc_skip_stat = "Use a fixed standard deviation of 0.3, overriding `fix_stat_std`."
    doc_update_angle = "Whether to update the angle representation. If False, only the node and edge representations are updated."
    doc_optim_update = (
        "Whether to enable the optimized update method. "
        "Uses a more efficient implementation when enabled. Default is True."
    )
    doc_smooth_edge_update = (
        "Whether to make edge update smooth. "
        "If True, the edge update from angle message will not use self as padding."
    )
    doc_edge_init_use_dist = (
        "Whether to use direct distance r to initialize the edge features instead of 1/r. "
        "Note that when using this option, the activation function will not be used when initializing edge features."
    )
    doc_use_exp_switch = (
        "Whether to use an exponential switch function instead of a polynomial one in the neighbor update. "
        "The exponential switch function ensures neighbor contributions smoothly diminish as the interatomic distance "
        "`r` approaches the cutoff radius `rcut`. Specifically, the function is defined as: "
        "s(r) = \\exp(-\\exp(20 * (r - rcut_smth) / rcut_smth)) for 0 < r \\leq rcut, and s(r) = 0 for r > rcut. "
        "Here, `rcut_smth` is an adjustable smoothing factor and should be chosen carefully according to `rcut`, "
        "ensuring s(r) approaches zero smoothly at the cutoff. "
        "Typical recommended values are `rcut_smth` = 5.3 for `rcut` = 6.0, and 3.5 for `rcut` = 4.0."
    )
    doc_use_dynamic_sel = (
        "Whether to dynamically select neighbors within the cutoff radius. "
        "If True, the exact number of neighbors within the cutoff radius is used "
        "without padding to a fixed selection numbers. "
        "When enabled, users can safely set larger values for `e_sel` or `a_sel` (e.g., 1200 or 300, respectively) "
        "to guarantee capturing all neighbors within the cutoff radius. "
        "Note that when using dynamic selection, the `smooth_edge_update` must be True. "
    )
    doc_sel_reduce_factor = (
        "Reduction factor applied to neighbor-scale normalization when `use_dynamic_sel` is True. "
        "In the dynamic selection case, neighbor-scale normalization will use `e_sel / sel_reduce_factor` "
        "or `a_sel / sel_reduce_factor` instead of the raw `e_sel` or `a_sel` values, "
        "accommodating larger selection numbers."
    )
    doc_sequential_update = (
        "Whether to use sequential update mode within each repflow layer. "
        "When True, updates are applied sequentially: edge self → angle self (using updated edge) "
        "→ edge angle (using updated angle) → node (using final edge), "
        "instead of the default parallel mode where all updates use original embeddings. "
        "Currently only supports update_style='res_residual' and requires update_angle=True."
    )

    return [
        field("n_dim", int, doc=doc_n_dim),
        field("e_dim", int, doc=doc_e_dim),
        field("a_dim", int, doc=doc_a_dim),
        field("nlayers", int, doc=doc_nlayers),
        Argument("e_rcut", float, doc=doc_e_rcut),
        Argument("e_rcut_smth", float, doc=doc_e_rcut_smth),
        Argument("e_sel", [int, str], doc=_NEIGHBOR_CAPACITY),
        Argument("a_rcut", float, doc=doc_a_rcut),
        Argument("a_rcut_smth", float, doc=doc_a_rcut_smth),
        Argument("a_sel", [int, str], doc=_NEIGHBOR_CAPACITY),
        field("a_compress_rate", int, doc=doc_a_compress_rate),
        field("a_compress_e_rate", int, doc=doc_a_compress_e_rate),
        field("a_compress_use_split", bool, doc=doc_a_compress_use_split),
        field("n_multi_edge_message", int, doc=doc_n_multi_edge_message),
        field("axis_neuron", int, doc=doc_axis_neuron),
        field("fix_stat_std", float, doc=doc_fix_stat_std),
        field("skip_stat", bool, doc=doc_skip_stat),
        field("update_angle", bool, doc=doc_update_angle),
        field("update_style", str, doc=_UPDATE_STYLE),
        field("update_residual", float, doc=_RESIDUAL),
        field("update_residual_init", str, doc=_RESIDUAL_INIT),
        field("optim_update", bool, doc=doc_optim_update),
        field("smooth_edge_update", bool, doc=doc_smooth_edge_update),
        field(
            "edge_init_use_dist",
            bool,
            alias=[REPFLOW_FIELD_ALIASES["edge_init_use_dist"]],
            doc=doc_edge_init_use_dist,
        ),
        field(
            "use_exp_switch",
            bool,
            alias=[REPFLOW_FIELD_ALIASES["use_exp_switch"]],
            doc=doc_use_exp_switch,
        ),
        field("use_dynamic_sel", bool, doc=doc_use_dynamic_sel),
        field("sel_reduce_factor", float, doc=doc_sel_reduce_factor),
        field("sequential_update", bool, doc=doc_sequential_update),
    ]
