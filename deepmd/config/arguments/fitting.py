# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting network variants for the supported prediction tasks."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.model import (
    DEFAULT_PROPERTY_NEURON,
    FITTING_FIELD_ALIASES,
    FITTING_TYPE_ALIASES,
)

from .common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    list_to_doc,
    supported_backends,
)
from .experts import (
    moe_argument,
)
from .plugin import (
    ArgsPlugin,
)

doc_vacuum_ref = (
    "Reference the fitting network output of every atom to the output the same network gives "
    "an isolated atom of the same type under the same frame parameters, atomic parameters and "
    "case embedding, so that the energy of an atom without neighbors is exactly its output bias. "
    "The reference applies to an output whose bias `preset_out_bias` fixes, which makes the preset value "
    "the isolated-atom energy of every element; an output whose bias is fitted from the data keeps the "
    "plain network output. It cannot be combined with `atom_ener`."
)
doc_ener = "Fit an energy model (potential energy surface)."
doc_dos = "Fit a density of states model. The total density of states / site-projected density of states labels should be provided by `dos.npy` or `atom_dos.npy` in each data system. The file has a number of frames (rows) and a number of energy-grid columns (multiplied by the number of atoms in `atom_dos.npy`). See `loss` parameter."
doc_dipole = "Fit an atomic dipole model. Global dipole labels or atomic dipole labels for all selected atoms (see `sel_type`) should be provided by `dipole.npy` in each data system. The file should have shape `(n_frames, 3*n_selected)` for atomic dipole labels, or shape `(n_frames, 3)` for global dipole labels. See `loss` parameter."
doc_polar = "Fit an atomic polarizability model. Global polarizability labels or atomic polarizability labels for all selected atoms (see `sel_type`) should be provided by `polarizability.npy` in each data system. The file should have shape `(n_frames, 9*n_selected)` for atomic polarizability labels, or shape `(n_frames, 9)` for global polarizability labels. See `loss` parameter."
doc_fitting_moe = (
    "Mixture of experts (MoE) of the fitting network: every atom is fitted "
    "with weights that depend on the task of the model and on its element. "
    "Every branch of a multi-task model is a task, and a single-task model is "
    "one task. A router mixes experts by the task and the element of the atom, "
    "so a positive `n_experts` requires `element`. Requires a mixed-type "
    "descriptor, with which all elements share one fitting network, and "
    "excludes `dim_case_embd`. Before freezing, `dp --pt-expt moe-merge` merges "
    "the experts into a fitting network without MoE, or into one that keeps "
    "the weights of chosen elements."
)
doc_fitting_unimol_pretrain = (
    "The three self-supervised heads of Uni-Mol v1 pretraining: element prediction, coordinate "
    "denoising and pairwise distance prediction."
)

fitting_args_plugin = ArgsPlugin()


@fitting_args_plugin.register("density", doc=supported_backends("pt"))
def fitting_density() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layers of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed by hidden layers followed by a output layer, the length of this list should be equal to len(`neuron`)+1."
    doc_seed = "Random seed for parameter initialization of the fitting net"

    # numb_aparam is deliberately not advertised: the fitting consumes
    # grid-point descriptor rows, which have no per-atom parameters.
    # rcond is deliberately not advertised: the per-type output shift it
    # would control is disabled for density models.
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=[FITTING_FIELD_ALIASES["density"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


@fitting_args_plugin.register(
    "ener",
    doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2") + doc_ener,
)
def fitting_ener() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = f"Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool {supported_backends('tf', 'jax', 'pt_expt', 'tf2').strip()}: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1.\n\n\
- list of bool {supported_backends('pt', 'pd').strip()}: The fitting net is trainable only when all values in the list are True."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_atom_ener = "Specify the atomic energy in vacuum for each type"
    doc_layer_name = (
        "The name of the each layer. The length of this list should be equal to n_neuron + 1. "
        "If two layers, either in the same fitting or different fittings, "
        "have the same name, they will share the same neural network parameters. "
        "The shape of these layers should be the same. "
        "If null is given for a layer, parameters will not be shared."
    )
    doc_use_aparam_as_mask = (
        "Whether to use the aparam as a mask in input."
        "If True, the aparam will not be used in fitting net for embedding."
        "When descrpt is se_a_mask, the aparam will be used as a mask to indicate the input atom is real/virtual. And use_aparam_as_mask should be set to True."
    )

    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
            + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=[FITTING_FIELD_ALIASES["ener"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "atom_ener",
            list[float | None],
            optional=True,
            default=[],
            doc=doc_atom_ener,
        ),
        Argument(
            "vacuum_ref",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt_expt") + doc_vacuum_ref,
        ),
        Argument("layer_name", list[str], optional=True, doc=doc_layer_name),
        Argument(
            "use_aparam_as_mask",
            bool,
            optional=True,
            default=False,
            doc=doc_use_aparam_as_mask,
        ),
        moe_argument(doc_fitting_moe),
    ]


@fitting_args_plugin.register(
    "dpa4_ener",
    alias=FITTING_TYPE_ALIASES["dpa4_ener"],
    doc=supported_backends("pt", "pt_expt") + doc_ener,
)
def fitting_sezm_ener() -> list[Argument]:
    doc_numb_fparam = "Dimension of frame parameters. If set to >0, each data system should provide `fparam.npy`."
    doc_numb_aparam = "Dimension of atomic parameters. If set to >0, each data system should provide `aparam.npy`."
    doc_default_fparam = "Default frame parameters used when a data system does not provide `fparam.npy`."
    doc_dim_case_embd = "Dimension of the case embedding. For multitask training or fine-tuning with case embeddings, set this value to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. Use 0 as an auto-width placeholder resolved from the descriptor width."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = f"Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool {supported_backends('pt', 'pt_expt').strip()}: The DPA4/SeZM fitting net is trainable only when all values in the list are True."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_atom_ener = "Specify the atomic energy in vacuum for each type"
    doc_layer_name = (
        "The name of the each layer. The length of this list should be equal to n_neuron + 1. "
        "If two layers, either in the same fitting or different fittings, "
        "have the same name, they will share the same neural network parameters. "
        "The shape of these layers should be the same. "
        "If null is given for a layer, parameters will not be shared."
    )
    doc_use_aparam_as_mask = (
        "Whether to use the aparam as a mask in input."
        "If True, the aparam will not be used in fitting net for embedding."
        "When descrpt is se_a_mask, the aparam will be used as a mask to indicate the input atom is real/virtual. And use_aparam_as_mask should be set to True."
    )
    doc_case_film_embd = "Whether to use case FiLM conditioning for shared DPA4/SeZM fitting. When enabled, the case embedding modulates fitting features instead of being concatenated to the fitting input."
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[0],
            alias=[FITTING_FIELD_ALIASES["dpa4_ener"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="silu",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="float32", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        Argument(
            "atom_ener",
            list[float | None],
            optional=True,
            default=[],
            doc=doc_atom_ener,
        ),
        Argument(
            "vacuum_ref",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_vacuum_ref,
        ),
        Argument("layer_name", list[str], optional=True, doc=doc_layer_name),
        Argument(
            "use_aparam_as_mask",
            bool,
            optional=True,
            default=False,
            doc=doc_use_aparam_as_mask,
        ),
        moe_argument(doc_fitting_moe),
        Argument(
            "case_film_embd",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_case_film_embd,
        ),
    ]


@fitting_args_plugin.register(
    "dos", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_dos
)
def fitting_dos() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1."
    doc_rcond = "The condition number used to determine the initial energy shift for each type of atoms. See `rcond` in :py:meth:`numpy.linalg.lstsq` for more details."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_numb_dos = (
        "The number of gridpoints on which the DOS is evaluated (NEDOS in VASP)"
    )

    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron", list[int], optional=True, default=[120, 120, 120], doc=doc_neuron
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("precision", str, optional=True, default="float64", doc=doc_precision),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
        Argument(
            "rcond", [float, type(None)], optional=True, default=None, doc=doc_rcond
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument("numb_dos", int, optional=True, default=300, doc=doc_numb_dos),
    ]


@fitting_args_plugin.register("population", doc=supported_backends("pt"))
def fitting_population() -> list[Argument]:
    """Return the argument list for the population fitting network."""
    return [
        Argument("numb_fparam", int, optional=True, default=0),
        Argument("numb_aparam", int, optional=True, default=0),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt"),
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[128, 128, 128],
            alias=[FITTING_FIELD_ALIASES["population"]["neuron"]],
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
        ),
        Argument("resnet_dt", bool, optional=True, default=True),
        Argument("precision", str, optional=True, default="default"),
        Argument("seed", [int, None], optional=True),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
        ),
    ]


@fitting_args_plugin.register(
    "property", doc=supported_backends("pt", "pt_expt", "tf2")
)
def fitting_property() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built"
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    doc_task_dim = "The dimension of outputs of fitting net"
    doc_intensive = "Whether the fitting property is intensive"
    doc_distinguish_types = (
        "Whether to distinguish atom types when computing output statistics."
    )
    doc_property_name = "The names of fitting property, which should be consistent with the property name in the dataset."
    doc_trainable = "Whether the parameters in the fitting net are trainable. This option can be\n\n\
- bool: True if all parameters of the fitting net are trainable, False otherwise.\n\n\
- list of bool: Specifies if each layer is trainable. Since the fitting net is composed of hidden layers followed by an output layer, the length of this list should be equal to len(`neuron`)+1."
    return [
        Argument("numb_fparam", int, optional=True, default=0, doc=doc_numb_fparam),
        Argument("numb_aparam", int, optional=True, default=0, doc=doc_numb_aparam),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=list(DEFAULT_PROPERTY_NEURON),
            alias=[FITTING_FIELD_ALIASES["property"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument("task_dim", int, optional=True, default=1, doc=doc_task_dim),
        Argument("intensive", bool, optional=True, default=False, doc=doc_intensive),
        Argument(
            "distinguish_types",
            bool,
            optional=True,
            default=True,
            doc=doc_distinguish_types,
        ),
        Argument(
            "property_name",
            str,
            optional=False,
            doc=doc_property_name,
        ),
        Argument(
            "trainable",
            [list[bool], bool],
            optional=True,
            default=True,
            doc=doc_trainable,
        ),
    ]


@fitting_args_plugin.register(
    "polar", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_polar
)
def fitting_polar() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_scale = "The output of the fitting net (polarizability matrix) will be scaled by ``scale``"
    # doc_diag_shift = 'The diagonal part of the polarizability matrix  will be shifted by ``diag_shift``. The shift operation is carried out after ``scale``.'
    doc_fit_diag = "Fit the diagonal part of the rotational invariant polarizability matrix, which will be converted to normal polarizability matrix by contracting with the rotation matrix."
    doc_sel_type = "The atom types for which the atomic polarizability will be provided. If not set, all types will be selected."
    doc_seed = "Random seed for parameter initialization of the fitting net"

    # YWolfeee: user can decide whether to use shift diag
    doc_shift_diag = "Whether to shift the diagonal of polar, which is beneficial to training. Default is true."

    return [
        Argument(
            "numb_fparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_fparam,
        ),
        Argument(
            "numb_aparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_aparam,
        ),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=[FITTING_FIELD_ALIASES["polar"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("fit_diag", bool, optional=True, default=True, doc=doc_fit_diag),
        Argument(
            "scale", [list[float], float], optional=True, default=1.0, doc=doc_scale
        ),
        # Argument("diag_shift", [list,float], optional = True, default = 0.0, doc = doc_diag_shift),
        Argument("shift_diag", bool, optional=True, default=True, doc=doc_shift_diag),
        Argument(
            "sel_type",
            [list[int], int, None],
            optional=True,
            alias=[FITTING_FIELD_ALIASES["polar"]["sel_type"]],
            doc=supported_backends("tf") + doc_sel_type,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


@fitting_args_plugin.register(
    "dipole", doc=supported_backends("tf", "pt", "pt_expt", "tf2") + doc_dipole
)
def fitting_dipole() -> list[Argument]:
    doc_numb_fparam = "The dimension of the frame parameter. If set to >0, file `fparam.npy` should be included to provided the input fparams."
    doc_numb_aparam = "The dimension of the atomic parameter. If set to >0, file `aparam.npy` should be included to provided the input aparams."
    doc_default_fparam = "The default frame parameter. If set, when `fparam.npy` files are not included in the data system, this value will be used as the default value for the frame parameter in the fitting net."
    doc_dim_case_embd = "The dimension of the case embedding embedding. When training or fine-tuning a multitask model with case embedding embeddings, this number should be set to the number of model branches."
    doc_neuron = "The number of neurons in each hidden layer of the fitting net. When two hidden layers are of the same size, a skip connection is built."
    doc_activation_function = f'The activation function in the fitting net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_precision = f"The precision of the fitting net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_sel_type = "The atom types for which the atomic dipole will be provided. If not set, all types will be selected."
    doc_seed = "Random seed for parameter initialization of the fitting net"
    return [
        Argument(
            "numb_fparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_fparam,
        ),
        Argument(
            "numb_aparam",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_numb_aparam,
        ),
        Argument(
            "default_fparam",
            list[float],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_default_fparam,
        ),
        Argument(
            "dim_case_embd",
            int,
            optional=True,
            default=0,
            doc=supported_backends("pt", "pt_expt", "tf2") + doc_dim_case_embd,
        ),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[120, 120, 120],
            alias=[FITTING_FIELD_ALIASES["dipole"]["neuron"]],
            doc=doc_neuron,
        ),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=True, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument(
            "sel_type",
            [list[int], int, None],
            optional=True,
            alias=[FITTING_FIELD_ALIASES["dipole"]["sel_type"]],
            doc=supported_backends("tf") + doc_sel_type,
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
    ]


@fitting_args_plugin.register(
    "unimol_pretrain", doc=supported_backends("pt_expt") + doc_fitting_unimol_pretrain
)
def fitting_unimol_pretrain() -> list[Argument]:
    doc_seed = "Random seed for parameter initialization"
    doc_precision = f"The precision of the parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_n_token = (
        "Size of the Uni-Mol vocabulary, which is the width of the element head."
    )
    doc_attention_heads = (
        "Width of the pair channel, which the two pair-reading heads consume."
    )
    doc_max_atoms = (
        "Largest molecule accepted, which fixes the distance head's column count."
    )
    doc_activation_function = f"The activation function of the heads. Supported: {list_to_doc(ACTIVATION_FN_DICT.keys())}"
    doc_mask_token_head = "Build the element-prediction head."
    doc_coord_head = "Build the coordinate-denoising head."
    doc_dist_head = "Build the distance-prediction head."
    return [
        Argument("n_token", int, optional=True, default=31, doc=doc_n_token),
        Argument(
            "attention_heads", int, optional=True, default=64, doc=doc_attention_heads
        ),
        Argument("max_atoms", int, optional=True, default=256, doc=doc_max_atoms),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="gelu_erf",
            doc=doc_activation_function,
        ),
        Argument(
            "mask_token_head",
            bool,
            optional=True,
            default=True,
            doc=doc_mask_token_head,
        ),
        Argument("coord_head", bool, optional=True, default=True, doc=doc_coord_head),
        Argument("dist_head", bool, optional=True, default=True, doc=doc_dist_head),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("seed", [int, list, None], optional=True, doc=doc_seed),
    ]


def fitting_variant_type_args() -> Variant:
    doc_descrpt_type = "The type of the fitting."

    return Variant(
        "type",
        fitting_args_plugin.get_all_argument(),
        optional=True,
        default_tag="ener",
        doc=doc_descrpt_type,
    )
