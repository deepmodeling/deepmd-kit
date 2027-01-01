# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA2 and DPA3 representations and their update blocks."""

from dargs import (
    Argument,
)

from deepmd.config.model import (
    DESCRIPTOR_FIELD_ALIASES,
    REPFLOW_FIELD_ALIASES,
)

from ..common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    list_to_doc,
    supported_backends,
)


def descrpt_dpa2_args() -> list[Argument]:
    # repinit args
    doc_repinit = "Arguments for the `repinit` block, which builds the initial atom-wise representations before `repformer`."
    # repformer args
    doc_repformer = "Arguments for the `repformer` block, which refines the representations produced by `repinit`."
    # descriptor args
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
        # repinit args
        Argument("repinit", dict, dpa2_repinit_args(), doc=doc_repinit),
        # repformer args
        Argument("repformer", dict, dpa2_repformer_args(), doc=doc_repformer),
        # descriptor args
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=True,
            doc=doc_concat_output_tebd,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("smooth", bool, optional=True, default=True, doc=doc_smooth),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "add_tebd_to_repinit_out",
            bool,
            optional=True,
            default=False,
            alias=[DESCRIPTOR_FIELD_ALIASES["dpa2"]["add_tebd_to_repinit_out"]],
            doc=doc_add_tebd_to_repinit_out,
        ),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
    ]


# repinit for dpa2
def dpa2_repinit_args() -> list[Argument]:
    # repinit args
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_nsel = 'Maximally possible number of selected neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_neuron = (
        "Number of neurons in each hidden layer of the embedding net."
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
        f"When `type_one_side` is False, the input is `input_t = concat([tebd_j, tebd_i])`. {supported_backends('pt', 'jax', 'pd', 'pt_expt', 'tf2')}When `type_one_side` is True, the input is `input_t = tebd_j`. "
        "The output is `out_ij = embedding_t(input_t) * embedding_s(r_ij) + embedding_s(r_ij)` for the pair-wise representation of atom i with neighbor j."
    )
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
    doc_type_one_side = r"If true, the embedding network parameters vary by types of neighbor atoms only, so there will be $N_\text{types}$ sets of embedding network parameters. Otherwise, the embedding network parameters vary by types of centric atoms and types of neighbor atoms, so there will be $N_\text{types}^2$ sets of embedding network parameters."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection.'
    doc_use_three_body = "Whether to concatenate an additional three-body representation to the `repinit` output descriptor."
    doc_three_body_neuron = (
        "Number of neurons in each hidden layer of the three-body embedding net."
        "When two layers are of the same size or one layer is twice as large as the previous layer, "
        "a skip connection is built."
    )
    doc_three_body_sel = 'Maximally possible number of selected neighbors in the three-body representation. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_three_body_rcut = "The cut-off radius in the three-body representation."
    doc_three_body_rcut_smth = "Where to start smoothing in the three-body representation. For example the 1/r term is smoothed from `three_body_rcut` to `three_body_rcut_smth`."

    return [
        # repinit args
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=doc_nsel),
        Argument(
            "neuron",
            list,
            optional=True,
            default=[25, 50, 100],
            doc=doc_neuron,
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=16,
            doc=doc_axis_neuron,
        ),
        Argument(
            "tebd_dim",
            int,
            optional=True,
            default=8,
            doc=doc_tebd_dim,
        ),
        Argument(
            "tebd_input_mode",
            str,
            optional=True,
            default="concat",
            doc=doc_tebd_input_mode,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=doc_set_davg_zero,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument(
            "type_one_side",
            bool,
            optional=True,
            default=False,
            doc=doc_type_one_side,
        ),
        Argument(
            "resnet_dt",
            bool,
            optional=True,
            default=False,
            doc=doc_resnet_dt,
        ),
        Argument(
            "use_three_body",
            bool,
            optional=True,
            default=False,
            doc=doc_use_three_body,
        ),
        Argument(
            "three_body_neuron",
            list,
            optional=True,
            default=[2, 4, 8],
            doc=doc_three_body_neuron,
        ),
        Argument(
            "three_body_rcut",
            float,
            optional=True,
            default=4.0,
            doc=doc_three_body_rcut,
        ),
        Argument(
            "three_body_rcut_smth",
            float,
            optional=True,
            default=0.5,
            doc=doc_three_body_rcut_smth,
        ),
        Argument(
            "three_body_sel",
            [int, str],
            optional=True,
            default=40,
            doc=doc_three_body_sel,
        ),
    ]


# repformer for dpa2
def dpa2_repformer_args() -> list[Argument]:
    # repformer args
    doc_rcut = "The cut-off radius."
    doc_rcut_smth = "Where to start smoothing. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_nsel = 'Maximally possible number of selected neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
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
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
    doc_update_style = (
        "Style to update a representation. "
        "Supported options are: "
        "-'res_avg': Updates a rep `u` with: u = 1/\\sqrt{n+1} (u + u_1 + u_2 + ... + u_n) "
        "-'res_incr': Updates a rep `u` with: u = u + 1/\\sqrt{n} (u_1 + u_2 + ... + u_n)"
        "-'res_residual': Updates a rep `u` with: u = u + (r1*u_1 + r2*u_2 + ... + r3*u_n) "
        "where `r1`, `r2` ... `r3` are residual weights defined by `update_residual` "
        "and `update_residual_init`."
    )
    doc_update_residual = (
        "When update using residual mode, the initial std of residual vector weights."
    )
    doc_update_residual_init = "When update using residual mode, the initialization mode of residual vector weights.Supported modes are: ['norm', 'const']."
    doc_set_davg_zero = "Set the normalization average to zero. This option should be set when `atom_ener` in the energy fitting is used."
    doc_trainable_ln = (
        "Whether to use trainable shift and scale weights in layer normalization."
    )
    doc_ln_eps = "The epsilon value for layer normalization. The default value for TensorFlow is set to 1e-3 to keep consistent with keras while set to 1e-5 in PyTorch and DP implementation."

    return [
        # repformer args
        Argument("rcut", float, doc=doc_rcut),
        Argument("rcut_smth", float, doc=doc_rcut_smth),
        Argument("nsel", [int, str], doc=doc_nsel),
        Argument(
            "nlayers",
            int,
            optional=True,
            default=3,
            doc=doc_nlayers,
        ),
        Argument(
            "g1_dim",
            int,
            optional=True,
            default=128,
            doc=doc_g1_dim,
        ),
        Argument("g2_dim", int, optional=True, default=16, doc=doc_g2_dim),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            doc=doc_axis_neuron,
        ),
        Argument(
            "direct_dist",
            bool,
            optional=True,
            default=False,
            doc=doc_direct_dist,
        ),
        Argument(
            "update_g1_has_conv",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_conv,
        ),
        Argument(
            "update_g1_has_drrd",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_drrd,
        ),
        Argument(
            "update_g1_has_grrg",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_grrg,
        ),
        Argument(
            "update_g1_has_attn",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g1_has_attn,
        ),
        Argument(
            "update_g2_has_g1g1",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g2_has_g1g1,
        ),
        Argument(
            "update_g2_has_attn",
            bool,
            optional=True,
            default=True,
            doc=doc_update_g2_has_attn,
        ),
        Argument(
            "use_sqrt_nnei",
            bool,
            optional=True,
            default=True,
            doc=doc_use_sqrt_nnei,
        ),
        Argument(
            "g1_out_conv",
            bool,
            optional=True,
            default=True,
            doc=doc_g1_out_conv,
        ),
        Argument(
            "g1_out_mlp",
            bool,
            optional=True,
            default=True,
            doc=doc_g1_out_mlp,
        ),
        Argument(
            "update_h2",
            bool,
            optional=True,
            default=False,
            doc=doc_update_h2,
        ),
        Argument(
            "attn1_hidden",
            int,
            optional=True,
            default=64,
            doc=doc_attn1_hidden,
        ),
        Argument(
            "attn1_nhead",
            int,
            optional=True,
            default=4,
            doc=doc_attn1_nhead,
        ),
        Argument(
            "attn2_hidden",
            int,
            optional=True,
            default=16,
            doc=doc_attn2_hidden,
        ),
        Argument(
            "attn2_nhead",
            int,
            optional=True,
            default=4,
            doc=doc_attn2_nhead,
        ),
        Argument(
            "attn2_has_gate",
            bool,
            optional=True,
            default=False,
            doc=doc_attn2_has_gate,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument(
            "update_style",
            str,
            optional=True,
            default="res_avg",
            doc=doc_update_style,
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=0.001,
            doc=doc_update_residual,
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default="norm",
            doc=doc_update_residual_init,
        ),
        Argument(
            "set_davg_zero",
            bool,
            optional=True,
            default=True,
            doc=doc_set_davg_zero,
        ),
        Argument(
            "trainable_ln",
            bool,
            optional=True,
            default=True,
            doc=doc_trainable_ln,
        ),
        Argument(
            "ln_eps",
            float,
            optional=True,
            default=None,
            doc=doc_ln_eps,
        ),
    ]


def descrpt_dpa3_args() -> list[Argument]:
    # repflow args
    doc_repflow = "Arguments for the `repflow` block, which updates node, edge, and angle representations in DPA3."
    # descriptor args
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
    doc_activation_function = f"The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())}."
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
        # doc_repflow args
        Argument("repflow", dict, dpa3_repflow_args(), doc=doc_repflow),
        # descriptor args
        Argument(
            "concat_output_tebd",
            bool,
            optional=True,
            default=False,
            doc=doc_concat_output_tebd,
        ),
        Argument(
            "add_chg_spin_ebd",
            bool,
            optional=True,
            default=False,
            doc=doc_add_chg_spin_ebd,
        ),
        Argument(
            "default_chg_spin",
            list[float],
            optional=True,
            default=None,
            doc=doc_default_chg_spin,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument(
            "exclude_types",
            list[list[int]],
            optional=True,
            default=[],
            doc=doc_exclude_types,
        ),
        Argument(
            "env_protection",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_env_protection,
        ),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "use_econf_tebd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_use_econf_tebd,
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
        Argument(
            "use_loc_mapping",
            bool,
            optional=True,
            default=True,
            doc=doc_use_loc_mapping,
        ),
    ]


# repflow for dpa3
def dpa3_repflow_args() -> list[Argument]:
    # repflow args
    doc_n_dim = "Dimension of the node (atom-wise) representation."
    doc_e_dim = "Dimension of the edge (pair-wise) representation."
    doc_a_dim = "Dimension of the angle (three-body/angular) representation."
    doc_nlayers = "Number of `repflow` layers."
    doc_e_rcut = "The edge cut-off radius."
    doc_e_rcut_smth = "Where to start smoothing for edge. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_e_sel = 'Maximally possible number of selected edge neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    doc_a_rcut = "The angle cut-off radius."
    doc_a_rcut_smth = "Where to start smoothing for angle. For example the 1/r term is smoothed from `rcut` to `rcut_smth`."
    doc_a_sel = 'Maximally possible number of selected angle neighbors. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1". \n\n\
    For JAX export, DPA3 uses static shapes and materializes angle-pair work arrays with size proportional to `nf * nloc * a_sel^2`. Keep `a_sel` no larger than needed, including when `use_dynamic_sel` is enabled.'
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
    doc_skip_stat = (
        "(Deprecated, kept only for compatibility.) This parameter is obsolete and will be removed. "
        "If set to True, it forces fix_stat_std=0.3 for backward compatibility. "
        "Transition to fix_stat_std parameter immediately."
    )
    doc_update_angle = "Whether to update the angle representation. If False, only the node and edge representations are updated."
    doc_update_style = (
        "Style to update a representation. "
        "Supported options are: "
        "-'res_avg': Updates a rep `u` with: u = 1/\\sqrt{n+1} (u + u_1 + u_2 + ... + u_n) "
        "-'res_incr': Updates a rep `u` with: u = u + 1/\\sqrt{n} (u_1 + u_2 + ... + u_n)"
        "-'res_residual': Updates a rep `u` with: u = u + (r1*u_1 + r2*u_2 + ... + r3*u_n) "
        "where `r1`, `r2` ... `r3` are residual weights defined by `update_residual` "
        "and `update_residual_init`."
    )
    doc_update_residual = (
        "When update using residual mode, the initial std of residual vector weights."
    )
    doc_update_residual_init = (
        "When update using residual mode, "
        "the initialization mode of residual vector weights."
        "Supported modes are: ['norm', 'const']."
    )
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
        "For JAX export, the static upper bound still controls memory use; in particular, angle-pair work arrays "
        "scale as `nf * nloc * a_sel^2`. "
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
        # repflow args
        Argument("n_dim", int, optional=True, default=128, doc=doc_n_dim),
        Argument("e_dim", int, optional=True, default=64, doc=doc_e_dim),
        Argument("a_dim", int, optional=True, default=64, doc=doc_a_dim),
        Argument("nlayers", int, optional=True, default=6, doc=doc_nlayers),
        Argument("e_rcut", float, doc=doc_e_rcut),
        Argument("e_rcut_smth", float, doc=doc_e_rcut_smth),
        Argument("e_sel", [int, str], doc=doc_e_sel),
        Argument("a_rcut", float, doc=doc_a_rcut),
        Argument("a_rcut_smth", float, doc=doc_a_rcut_smth),
        Argument("a_sel", [int, str], doc=doc_a_sel),
        Argument(
            "a_compress_rate", int, optional=True, default=0, doc=doc_a_compress_rate
        ),
        Argument(
            "a_compress_e_rate",
            int,
            optional=True,
            default=1,
            doc=doc_a_compress_e_rate,
        ),
        Argument(
            "a_compress_use_split",
            bool,
            optional=True,
            default=False,
            doc=doc_a_compress_use_split,
        ),
        Argument(
            "n_multi_edge_message",
            int,
            optional=True,
            default=1,
            doc=doc_n_multi_edge_message,
        ),
        Argument(
            "axis_neuron",
            int,
            optional=True,
            default=4,
            doc=doc_axis_neuron,
        ),
        Argument(
            "fix_stat_std",
            float,
            optional=True,
            default=0.3,
            doc=doc_fix_stat_std,
        ),
        Argument(
            "skip_stat",
            bool,
            optional=True,
            default=False,
            doc=doc_skip_stat,
        ),
        Argument(
            "update_angle",
            bool,
            optional=True,
            default=True,
            doc=doc_update_angle,
        ),
        Argument(
            "update_style",
            str,
            optional=True,
            default="res_residual",
            doc=doc_update_style,
        ),
        Argument(
            "update_residual",
            float,
            optional=True,
            default=0.1,
            doc=doc_update_residual,
        ),
        Argument(
            "update_residual_init",
            str,
            optional=True,
            default="const",
            doc=doc_update_residual_init,
        ),
        Argument(
            "optim_update",
            bool,
            optional=True,
            default=True,
            doc=doc_optim_update,
        ),
        Argument(
            "smooth_edge_update",
            bool,
            optional=True,
            default=False,
            doc=doc_smooth_edge_update,
        ),
        Argument(
            "edge_init_use_dist",
            bool,
            optional=True,
            default=False,
            alias=[REPFLOW_FIELD_ALIASES["edge_init_use_dist"]],
            doc=doc_edge_init_use_dist,
        ),
        Argument(
            "use_exp_switch",
            bool,
            optional=True,
            default=False,
            alias=[REPFLOW_FIELD_ALIASES["use_exp_switch"]],
            doc=doc_use_exp_switch,
        ),
        Argument(
            "use_dynamic_sel",
            bool,
            optional=True,
            default=False,
            doc=doc_use_dynamic_sel,
        ),
        Argument(
            "sel_reduce_factor",
            float,
            optional=True,
            default=10.0,
            doc=doc_sel_reduce_factor,
        ),
        Argument(
            "sequential_update",
            bool,
            optional=True,
            default=False,
            doc=doc_sequential_update,
        ),
    ]
