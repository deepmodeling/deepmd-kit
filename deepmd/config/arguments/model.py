# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model components, standard variants and nested model compositions."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.bridging import (
    DEFAULT_CLAMP,
    DEFAULT_SUPPORT,
    DEFAULT_TRUNCATION,
)
from deepmd.config.model import (
    DESCRIPTOR_TYPE_ALIASES,
    learned_model_defaults,
)

from .common import (
    ACTIVATION_FN_DICT,
    PRECISION_DICT,
    list_to_doc,
    make_link,
    supported_backends,
)
from .descriptor import (
    descrpt_args_plugin,
    descrpt_variant_type_args,
)
from .fitting import (
    fitting_args_plugin,
    fitting_variant_type_args,
)
from .long_range import (
    long_range_args,
)
from .plugin import (
    ArgsPlugin,
    argument_scope,
)


def type_embedding_args() -> list[Argument]:
    doc_neuron = "Number of neurons in each hidden layer of the embedding net. When two layers are of the same size or one layer is twice as large as the previous layer, a skip connection is built."
    doc_resnet_dt = 'Whether to use a "Timestep" in the skip connection'
    doc_seed = "Random seed for parameter initialization"
    doc_activation_function = f'The activation function in the embedding net. Supported activation functions are {list_to_doc(ACTIVATION_FN_DICT.keys())} Note that "gelu" denotes the custom operator version, and "gelu_tf" denotes the TF standard version. If you set "None" or "none" here, no activation function will be used.'
    doc_precision = f"The precision of the embedding net parameters, supported options are {list_to_doc(PRECISION_DICT.keys())} Default follows the interface precision."
    doc_trainable = "Whether the parameters in the embedding net are trainable"
    doc_use_econf_tebd = (
        "Whether to use an electronic-configuration-based type embedding."
    )
    doc_use_tebd_bias = "Whether to use a bias term in the type-embedding layer."

    return [
        Argument("neuron", list[int], optional=True, default=[8], doc=doc_neuron),
        Argument(
            "activation_function",
            str,
            optional=True,
            default="tanh",
            doc=doc_activation_function,
        ),
        Argument("resnet_dt", bool, optional=True, default=False, doc=doc_resnet_dt),
        Argument("precision", str, optional=True, default="default", doc=doc_precision),
        Argument("trainable", bool, optional=True, default=True, doc=doc_trainable),
        Argument("seed", [int, None], optional=True, default=None, doc=doc_seed),
        Argument(
            "use_econf_tebd", bool, optional=True, default=False, doc=doc_use_econf_tebd
        ),
        Argument(
            "use_tebd_bias",
            bool,
            optional=True,
            default=False,
            doc=doc_use_tebd_bias,
        ),
    ]


def spin_args() -> list[Argument]:
    doc_use_spin = (
        "Whether to use atomic spin model for each atom type. "
        "List of boolean values with the shape of [ntypes] to specify which types use spin, "
        f"or {supported_backends('pt', 'pt_expt')}a list of the magnetic types given either as type "
        'indices or as element symbols (e.g. `["Fe"]`), which is expanded against '
        "`type_map` so that a large type map only needs its magnetic species named."
    )
    doc_spin_norm = "The magnitude of atomic spin for each atom type with spin"
    doc_virtual_len = "The distance between virtual atom representing spin and its corresponding real atom for each atom type with spin"
    doc_virtual_scale = (
        "The scaling factor to determine the virtual distance between a virtual atom "
        "representing spin and its corresponding real atom for each atom type with spin. "
        "This factor is defined as the virtual distance divided by the magnitude of atomic spin "
        "for each atom type with spin. The virtual coordinate is defined as the real coordinate "
        "plus spin * virtual_scale. List of float values with shape of [ntypes] or [ntypes_spin] "
        "or one single float value for all types, only used when use_spin is True for each atom type. "
        "Required for the `deepspin` scheme; ignored by the `native` scheme."
    )
    doc_scheme = (
        "For DPA4/SeZM and DPA4C, choose the scheme from the DFT training labels: "
        "use `native:soc` if spin-orbit coupling (SOC) was enabled in the DFT "
        "calculations, or `native:nonsoc` if it was not. "
        "`native:soc` is equivalent to `native` and `native:orbit`; "
        "`native:nonsoc` is equivalent to `native:exchange`. "
        "The non-SOC scheme preserves invariance under independent global spin "
        "rotations. Native schemes derive the magnetic force from the negative "
        "spin gradient of the energy without virtual atoms. "
        "Other models use the default `deepspin` virtual-atom representation."
    )
    doc_allow_missing_label = (
        "Whether to admit training systems that lack a `spin` data file, filling their "
        "per-atom spin with zeros instead of raising. Supported only by the native "
        "spin models (SeZM/DPA4 and DPA4C); defaults to false."
    )

    return [
        Argument("use_spin", [list[bool], list[int], list[str]], doc=doc_use_spin),
        Argument(
            "spin_norm",
            list[float],
            optional=True,
            doc=supported_backends("tf") + doc_spin_norm,
        ),
        Argument(
            "virtual_len",
            list[float],
            optional=True,
            doc=supported_backends("tf") + doc_virtual_len,
        ),
        Argument(
            "virtual_scale",
            [list[float], float],
            optional=True,
            doc=supported_backends("pt", "pt_expt") + doc_virtual_scale,
        ),
        Argument(
            "scheme",
            str,
            optional=True,
            default="deepspin",
            doc=supported_backends("pt", "pt_expt", "jax") + doc_scheme,
        ),
        Argument(
            "allow_missing_label",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_allow_missing_label,
        ),
    ]


doc_dipole_charge = "Use WFCC to model the electronic structure of the system. Correct the long-range interaction."


modifier_args_plugin = ArgsPlugin()


@modifier_args_plugin.register("dipole_charge", doc=doc_dipole_charge)
def modifier_dipole_charge() -> list[Argument]:
    doc_model_name = "The name of the frozen dipole model file."
    doc_model_charge_map = f"The charge of the WFCC. The list length should be the same as the {make_link('sel_type', 'model[standard]/fitting_net[dipole]/sel_type')}. "
    doc_sys_charge_map = f"The charge of real atoms. The list length should be the same as the {make_link('type_map', 'model/type_map')}"
    doc_ewald_h = "The grid spacing of the FFT grid. Unit is A"
    doc_ewald_beta = f"The splitting parameter of Ewald sum. Unit is A^{-1}"

    return [
        Argument("model_name", str, optional=False, doc=doc_model_name),
        Argument(
            "model_charge_map", list[float], optional=False, doc=doc_model_charge_map
        ),
        Argument("sys_charge_map", list[float], optional=False, doc=doc_sys_charge_map),
        Argument("ewald_beta", float, optional=True, default=0.4, doc=doc_ewald_beta),
        Argument("ewald_h", float, optional=True, default=1.0, doc=doc_ewald_h),
    ]


def modifier_variant_type_args() -> Variant:
    doc_modifier_type = "The type of modifier."
    return Variant(
        "type",
        modifier_args_plugin.get_all_argument(),
        optional=False,
        doc=doc_modifier_type,
    )


def model_compression() -> list[Argument]:
    doc_model_file = "The input model file, which will be compressed by the DeePMD-kit."
    doc_table_config = "The arguments of model compression, including extrapolate(scale of model extrapolation), stride(uniform stride of tabulation's first and second table), and frequency(frequency of tabulation overflow check)."
    doc_min_nbor_dist = (
        "The nearest distance between neighbor atoms saved in the frozen model."
    )

    return [
        Argument("model_file", str, optional=False, doc=doc_model_file),
        Argument("table_config", list[float], optional=False, doc=doc_table_config),
        Argument("min_nbor_dist", float, optional=False, doc=doc_min_nbor_dist),
    ]


def model_compression_type_args() -> Variant:
    doc_compress_type = "The type of model compression, which should be consistent with the descriptor type."

    return Variant(
        "type",
        [Argument("se_e2_a", dict, model_compression(), alias=["se_a"])],
        optional=True,
        default_tag="se_e2_a",
        doc=doc_compress_type,
    )


model_args_plugin = ArgsPlugin()
# for models that require another model as input
hybrid_model_args_plugin = ArgsPlugin()


@argument_scope()
def model_args(
    exclude_hybrid: bool = False,
    extra_model_types: list[Argument] | None = None,
) -> Argument:
    defaults = learned_model_defaults()
    doc_type_map = "A list of strings. Give the name to each type of atoms. It is noted that the number of atom type of training system must be less than 128 in a GPU environment. If not given, type.raw in each system should use the same type indexes, and type_map.raw will take no effect."
    doc_data_stat_nbatch = "Maximum number of batches sampled per system for normalization statistics in PyTorch."
    doc_data_stat_protect = "Protect parameter for atomic energy regression."
    doc_data_stat_full = (
        "Scan every frame of the training data to compute the output statistics "
        "(bias and standard deviation of the fitting target) exactly, instead of "
        "estimating them from `data_stat_nbatch` batches per system. Recommended "
        "for datasets containing rare elements, whose bias is otherwise fitted "
        "from too few frames. In PyTorch fine-tuning, the per-type bias correction "
        "uses the residuals of the current model on all eligible frames. "
        "Input statistics still use `data_stat_nbatch`. PyTorch virtual-atom spin models require sampled statistics."
    )
    doc_data_bias_nsample = "The number of training samples in a system to compute and change the energy bias."
    doc_type_embedding = "The type embedding. In other backends, the type embedding is already included in the descriptor."
    doc_modifier = "The modifier of model output."
    doc_use_srtab = "The table for the short-range pairwise interaction added on top of DP. The table is a text data file with (N_t + 1) * N_t / 2 + 1 columes. The first colume is the distance between atoms. The second to the last columes are energies for pairs of certain types. For example we have two atom types, 0 and 1. The columes from 2nd to 4th are for 0-0, 0-1 and 1-1 correspondingly."
    doc_smin_alpha = "The short-range tabulated interaction will be switched according to the distance of the nearest neighbor. This distance is calculated by softmin. This parameter is the decaying parameter in the softmin. It is only required when `use_srtab` is provided."
    doc_sw_rmin = "The lower boundary of the interpolation between short-range tabulated interaction and DP. It is only required when `use_srtab` is provided."
    doc_sw_rmax = "The upper boundary of the interpolation between short-range tabulated interaction and DP. It is only required when `use_srtab` is provided."
    doc_srtab_add_bias = "Whether add energy bias from the statistics of the data to short-range tabulated atomic energy. It only takes effect when `use_srtab` is provided."
    doc_compress_config = "Model compression configurations"
    doc_spin = "The settings for systems with spin."
    doc_atom_exclude_types = "Exclude the atomic contribution of the listed atom types"
    doc_pair_exclude_types = (
        "Exclude these pairs from the entire model, including ZBL. "
        "By default, no pairs are excluded."
    )
    doc_preset_out_bias = (
        "Fix the atomic output bias of chosen elements instead of fitting it from the data, keyed by output name. "
        "For an energy model it is the energy of an isolated atom, so with `vacuum_ref` in the fitting net an atom "
        "without neighbors gives exactly this energy. Four forms are accepted: a dict keyed by element symbol, "
        "e.g. `{'energy': {'O': -430.1, 'H': -13.6}}`; the name of a bundled table of isolated-atom energies, e.g. "
        "`{'energy': 'omat24'}`, one of `mptraj`, `omat24`, `omol25`, `omc25`, `odac25`, `openmd` and `domain_cluster`, which takes precedence "
        "over a file of the same name; "
        "the path of a JSON file holding such a dict, e.g. `{'energy': 'e0.json'}`, relative to the working directory; "
        "or a list with one entry per type of the `type_map` (`null` leaves a type unassigned), which is also the form "
        "for tensor outputs, e.g. `{'dipole': [null, [0., 1., 2.]]}`. "
        "An entry may also name the isolated atom the value belongs to. `spin` gives the magnitude of its spin "
        "moment, e.g. `{'energy': {'Fe': {'value': -3.4, 'spin': 3.0}}}`, in the units of the spin input; a "
        "native-spin model with `vacuum_ref` then gives exactly this energy to an atom without neighbors that "
        "carries this moment, and an element without it takes the number of unpaired electrons of its neutral "
        "ground-state atom. `charge` and `multiplicity` give the charge and spin condition of the atom, e.g. "
        "`{'energy': {'H': {'value': -13.4, 'charge': 0, 'multiplicity': 2}}}`; a model with `add_chg_spin_ebd` "
        "and `vacuum_ref` then references the element to this condition, so an atom without neighbors in it has "
        "exactly this energy. An element whose entry names no condition is referenced to `default_chg_spin`. "
        "Elements outside the `type_map` are ignored and every element that occurs in the data must be assigned. "
        "A table is resolved once when the input is processed and its values are stored in the model. An assigned "
        "output is taken from the preset without statistics, both when a model is initialized and when its bias is "
        "changed by fine-tuning. `dp change-bias` fits from its input data without reapplying the model's stored "
        "preset; explicit `--bias-value` values override the bias directly. "
        "Dipole models apply no output bias and take no preset."
    )
    doc_task = (
        "The name of the task of a single-task model. Fine-tuning identifies a "
        "task by its name: in a multi-task model the branch key names the "
        "task. A multi-task fine-tuning from a single-task model continues it "
        "in the branch of the same name, and starts other branches from it "
        "when their `finetune_head` is that name. Without a name the task is "
        "`Default`."
    )
    doc_finetune_head = (
        "The chosen fitting net to fine-tune on, when doing multi-task fine-tuning. "
        "If not set or set to 'RANDOM', the fitting net will be randomly initialized."
    )

    hybrid_models = (
        [] if exclude_hybrid else hybrid_model_args_plugin.get_all_argument()
    )
    return Argument(
        "model",
        dict,
        [
            Argument("type_map", list[str], optional=True, doc=doc_type_map),
            Argument(
                "data_stat_nbatch",
                int,
                optional=True,
                default=defaults["data_stat_nbatch"],
                doc=doc_data_stat_nbatch,
            ),
            Argument(
                "data_stat_protect",
                float,
                optional=True,
                default=defaults["data_stat_protect"],
                doc=doc_data_stat_protect,
            ),
            Argument(
                "data_stat_full",
                bool,
                optional=True,
                default=defaults["data_stat_full"],
                doc=supported_backends("pt", "pd") + doc_data_stat_full,
            ),
            Argument(
                "data_bias_nsample",
                int,
                optional=True,
                default=defaults["data_bias_nsample"],
                doc=doc_data_bias_nsample,
            ),
            Argument(
                "use_srtab",
                str,
                optional=True,
                doc=doc_use_srtab,
            ),
            Argument(
                "smin_alpha",
                float,
                optional=True,
                doc=doc_smin_alpha,
            ),
            Argument("sw_rmin", float, optional=True, doc=doc_sw_rmin),
            Argument("sw_rmax", float, optional=True, doc=doc_sw_rmax),
            Argument(
                "pair_exclude_types",
                list,
                optional=True,
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_pair_exclude_types,
            ),
            Argument(
                "atom_exclude_types",
                list,
                optional=True,
                default=[],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_atom_exclude_types,
            ),
            Argument(
                "preset_out_bias",
                dict[
                    str,
                    list[float | list | dict | None]
                    | dict[str, float | list | dict]
                    | str,
                ],
                optional=True,
                default=defaults["preset_out_bias"],
                doc=supported_backends("pt", "pd", "pt_expt", "jax")
                + doc_preset_out_bias,
            ),
            Argument(
                "srtab_add_bias",
                bool,
                optional=True,
                default=defaults["srtab_add_bias"],
                doc=supported_backends("tf") + doc_srtab_add_bias,
            ),
            Argument(
                "type_embedding",
                dict,
                type_embedding_args(),
                [],
                optional=True,
                doc=supported_backends("tf") + doc_type_embedding,
            ),
            Argument(
                "modifier",
                dict,
                [],
                [modifier_variant_type_args()],
                optional=True,
                doc=supported_backends("tf") + doc_modifier,
            ),
            Argument(
                "compress",
                dict,
                [],
                [model_compression_type_args()],
                optional=True,
                doc=supported_backends("tf") + doc_compress_config,
                fold_subdoc=True,
            ),
            Argument(
                "spin",
                dict,
                spin_args(),
                [],
                optional=True,
                doc=supported_backends("tf", "pt", "pt_expt") + doc_spin,
            ),
            Argument(
                "finetune_head",
                str,
                optional=True,
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_finetune_head,
            ),
            Argument(
                "task",
                str,
                optional=True,
                default=defaults["task"],
                doc=supported_backends("pt_expt") + doc_task,
            ),
        ],
        [
            Variant(
                "type",
                [
                    *model_args_plugin.get_all_argument(),
                    *hybrid_models,
                    *(extra_model_types or []),
                ],
                optional=True,
                default_tag="standard",
            ),
        ],
    )


@model_args_plugin.register("standard")
def standard_model_args() -> Argument:
    defaults = learned_model_defaults()
    doc_descrpt = "The descriptor of atomic environment."
    doc_fitting = "The fitting of physical properties."
    doc_model_branch_alias = (
        "List of aliases for this model branch. "
        "Multiple aliases can be defined, and any alias can reference this branch throughout the model usage. "
        "Used only in multi-task models."
    )
    doc_info = (
        "Dictionary of metadata for this model or model branch. "
        "Store arbitrary key-value pairs with model- or branch-specific information. "
        "Used in both single- and multi-task models."
    )

    return Argument(
        "standard",
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [descrpt_variant_type_args()],
                doc=doc_descrpt,
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [fitting_variant_type_args()],
                doc=doc_fitting,
            ),
            Argument(
                "model_branch_alias",
                list[str],
                optional=True,
                default=defaults["model_branch_alias"],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2")
                + doc_model_branch_alias,
            ),
            Argument(
                "info",
                dict,
                optional=True,
                default=defaults["info"],
                doc=supported_backends("pt", "jax", "pd", "pt_expt", "tf2") + doc_info,
            ),
            long_range_args(),
            *_bridging_method_args(),
        ],
        doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
        + "Standard model, which contains a descriptor and a fitting.",
    )


def _bridging_method_args() -> list[Argument]:
    """The concise analytical-bridging arguments, shared by the model types
    that accept the ``bridging_method`` sugar (``dpa4`` and ``standard``, the
    latter with a DPA4C descriptor).
    """
    doc_bridging_method = (
        "Short-range bridging method. Supports 'ZBL' and 'NLH'. "
        "The value is case-insensitive; set it to 'None' to disable bridging. "
        "This concise form is the recommended interface; it expands to the "
        "equivalent explicit `linear_ener` composition over the learned "
        "model and an `inner_potential` sub-model."
    )
    doc_bridging_truncation = (
        "Radius at which the analytical potential ends, as a fraction of the "
        "covalent bond length of each atom pair. Below it the screened Coulomb "
        "series minus its cubic Taylor polynomial at the end radius is added to "
        "the learned energy, without any switching function: the term is "
        "non-negative, decreasing, convex and C^3, and exactly zero beyond the "
        "end radius. The default 1.1 reaches just beyond first-neighbor bonds, "
        "so the term carries the pressure of every uniform compression."
    )
    doc_bridging_clamp = (
        "Fraction of each atom pair's data edge (the separation set by "
        "`bridging_support` from the training contacts) at and below "
        "which the separation the learned descriptor reads is frozen; between it "
        "and the data edge the read separation rises smoothly to the true one. "
        "The data edges are recorded from the training batches and stored with "
        "the model, so the clamp is the identity on every training contact "
        "except those of the fewer frames below an edge, and below the data the "
        "analytical potential alone carries the repulsion. Set it to null to let "
        "the descriptor read every separation unchanged."
    )
    doc_bridging_support = (
        "Rank, counted from the smallest, of the per-frame shortest separation "
        "of an atom pair that becomes its data edge, capped at the pair's "
        "covalent bond length; separations in the same 1e-6 Å bin count once. "
        "1 takes the shortest contact of any frame; a larger value keeps a "
        "single unusual frame from moving the edge into a range that no other "
        "frame covers, where the learned part would be fitted to that one frame "
        "alone."
    )
    return [
        Argument(
            "bridging_method",
            str,
            optional=True,
            default="None",
            doc=supported_backends("pt", "pt_expt") + doc_bridging_method,
        ),
        Argument(
            "bridging_truncation",
            float,
            optional=True,
            default=DEFAULT_TRUNCATION,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_truncation,
        ),
        Argument(
            "bridging_clamp",
            [float, None],
            optional=True,
            default=DEFAULT_CLAMP,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_clamp,
        ),
        Argument(
            "bridging_support",
            int,
            optional=True,
            default=DEFAULT_SUPPORT,
            doc=supported_backends("pt", "pt_expt") + doc_bridging_support,
        ),
    ]


@model_args_plugin.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
)
def sezm_model_args() -> Argument:
    defaults = learned_model_defaults()
    doc_descrpt = "Descriptor configuration for atomic environments. DPA4/SeZM uses the SeZM descriptor."
    doc_fitting = (
        "Fitting network configuration. DPA4/SeZM uses the `dpa4_ener` GLU "
        "energy fitting by default. The PyTorch backend also supports invariant "
        "`property` fitting; PyTorch Exportable currently accepts only "
        "`dpa4_ener`."
    )
    doc_model_branch_alias = (
        "List of aliases for this model branch. "
        "Multiple aliases can be defined, and any alias can reference this branch throughout the model usage. "
        "Used only in multitask models."
    )
    doc_info = (
        "Dictionary of metadata for this model branch. "
        "Store arbitrary key-value pairs with branch-specific information. "
        "Used only in multitask models."
    )
    doc_use_compile = (
        "Experimental feature. If True, use compact sparse edges together with "
        "symbolic make_fx and torch.compile in the DPA4/SeZM model. "
        "This path may still expose PyTorch compiler bugs, but can improve "
        "training speed by roughly 2-3x on supported workloads. "
        "Requires a PyTorch release listed in "
        ":data:`deepmd.pt_expt.execution.compat.SUPPORTED_COMPILE_TORCH` "
        "(currently 2.11.x, 2.12.x, and 2.13.x). "
        "NVIDIA GPUs require CUDA >= 12.6. "
        "Apple Silicon Macs are also supported. Tested with Python 3.13."
    )
    doc_enable_tf32 = (
        "If True, enable TF32 matmul precision for CUDA training forwards. "
        "This training-time setting is independent of `use_compile`; eval-time "
        "TF32 is controlled separately by `validating.tf32_infer` or "
        "`DP_TF32_INFER`."
    )
    doc_lora_rank = "LoRA rank; adapters are injected on every SO3Linear and SO2Linear."
    doc_lora_alpha = (
        "LoRA scaling numerator; effective scaling is alpha / rank. "
        "When omitted, alpha defaults to rank (scaling = 1.0)."
    )
    doc_lora = (
        "Low-rank adaptation for fine-tuning. Single-task only; "
        "setting this in a multi-task input (top-level or per-branch) "
        "raises an error in `preprocess_shared_params` because "
        "`share_params` links descriptor modules across branches to "
        "the same object, which would collapse per-branch LoRA into "
        "one shared adapter. "
        "When set, backbone SO3Linear and SO2Linear weights are frozen and "
        "low-rank A/B adapters are injected alongside them (the adapters share "
        "the base shape family so HybridMuon's slice route applies identically). "
        "fitting_net, env_seed_embedding, radial_embedding, and small parameters "
        "(norm scales, LayerScale, FiLM strength, attention projections, bias terms) "
        "stay fully trainable; type embeddings, radial frequencies, and "
        "GatedActivation gate projections are frozen. mid-train latest checkpoints "
        "include LoRA parameters for resume; best checkpoints from full validation "
        "are saved with LoRA deltas folded into base weights, producing plain "
        "DPA4/SeZM checkpoints suitable for deployment."
    )
    doc_model = (
        "DPA4/SeZM model scaffold with the SeZM descriptor. It supports energy "
        "fitting in PyTorch, PyTorch Exportable and JAX, plus invariant-property "
        "fitting in PyTorch and JAX."
    )

    dpa4_property_fitting = fitting_args_plugin.get_argument("property")
    dpa4_property_fitting.doc = supported_backends("pt", "jax")

    return Argument(
        "dpa4",
        dict,
        [
            Argument(
                "descriptor",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [descrpt_args_plugin.get_argument("dpa4")],
                        optional=True,
                        default_tag="dpa4",
                        doc="The type of the descriptor.",
                    )
                ],
                doc=supported_backends("pt", "jax", "pt_expt") + doc_descrpt,
            ),
            Argument(
                "fitting_net",
                dict,
                [],
                [
                    Variant(
                        "type",
                        [
                            fitting_args_plugin.get_argument("dpa4_ener"),
                            dpa4_property_fitting,
                        ],
                        optional=True,
                        default_tag="dpa4_ener",
                        doc="The type of the fitting.",
                    )
                ],
                doc=supported_backends("pt", "jax", "pt_expt") + doc_fitting,
            ),
            Argument(
                "use_compile",
                bool,
                optional=True,
                default=defaults["use_compile"],
                doc=supported_backends("pt") + doc_use_compile,
            ),
            Argument(
                "enable_tf32",
                bool,
                optional=True,
                default=defaults["enable_tf32"],
                doc=supported_backends("pt") + doc_enable_tf32,
            ),
            Argument(
                "model_branch_alias",
                list[str],
                optional=True,
                default=defaults["model_branch_alias"],
                doc=supported_backends("pt", "pt_expt") + doc_model_branch_alias,
            ),
            Argument(
                "info",
                dict,
                optional=True,
                default=defaults["info"],
                doc=supported_backends("pt", "pt_expt") + doc_info,
            ),
            long_range_args(),
            *_bridging_method_args(),
            Argument(
                "lora",
                dict,
                [
                    Argument(
                        "rank",
                        int,
                        doc=supported_backends("jax", "pt") + doc_lora_rank,
                    ),
                    Argument(
                        "alpha",
                        float,
                        optional=True,
                        default=None,
                        doc=supported_backends("jax", "pt") + doc_lora_alpha,
                    ),
                ],
                optional=True,
                default=None,
                doc=supported_backends("jax", "pt") + doc_lora,
            ),
        ],
        alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
        doc=supported_backends("jax", "pt", "pt_expt") + doc_model,
    )


@hybrid_model_args_plugin.register("pairwise_dprc")
def pairwise_dprc() -> Argument:
    qm_model_args = model_args(exclude_hybrid=True)
    qm_model_args.name = "qm_model"
    qm_model_args.fold_subdoc = True
    qmmm_model_args = model_args(exclude_hybrid=True)
    qmmm_model_args.name = "qmmm_model"
    qmmm_model_args.fold_subdoc = True
    return Argument(
        "pairwise_dprc",
        dict,
        [
            qm_model_args,
            qmmm_model_args,
        ],
        doc=supported_backends("tf"),
    )


@model_args_plugin.register("frozen")
def frozen_model_args() -> Argument:
    doc_model_file = "Path to the frozen model file."
    return Argument(
        "frozen",
        dict,
        [
            Argument("model_file", str, optional=False, doc=doc_model_file),
        ],
        doc=supported_backends("tf", "pt", "pd", "pt_expt"),
    )


@model_args_plugin.register("pairtab")
def pairtab_model_args() -> Argument:
    doc_tab_file = "Path to the tabulation file."
    doc_rcut = "The cut-off radius."
    doc_sel = 'This parameter sets the number of selected neighbors. Note that this parameter is a little different from that in other descriptors. Instead of separating each type of atoms, only the summation matters. And this number is highly related with the efficiency, thus one should not make it too large. Usually 200 or less is enough, far away from the GPU limitation 4096. It can be:\n\n\
    - `int`. The maximum number of neighbor atoms to be considered. We recommend it to be less than 200. \n\n\
    - `list[int]`. The length of the list should be the same as the number of atom types in the system. `sel[i]` gives the selected number of type-i neighbors. Only the summation of `sel[i]` matters, and it is recommended to be less than 200.\
    - `str`. Can be "auto:factor" or "auto". "factor" is a float number larger than 1. This option will automatically determine the `sel`. In detail it counts the maximal number of neighbors within the cutoff radius for each type of neighbor, then multiply the maximum by the "factor". Finally, the number is rounded up to a multiple of 4. The option "auto" is equivalent to "auto:1.1".'
    return Argument(
        "pairtab",
        dict,
        [
            Argument("tab_file", str, optional=False, doc=doc_tab_file),
            Argument("rcut", float, optional=False, doc=doc_rcut),
            Argument("sel", [int, list[int], str], optional=False, doc=doc_sel),
        ],
        doc=supported_backends("tf") + "Pairwise tabulation energy model.",
    )


def inner_potential_model_args() -> Argument:
    """Child-only model type: NOT registered in ``model_args_plugin``, so
    ``model.type: "inner_potential"`` is rejected at the top level; it is
    injected only into the ``linear_ener`` ``models`` variant.
    """
    doc_mode = (
        "The analytical pair-potential formula. Supports 'zbl', the ZBL "
        "universal screened repulsion, and 'nlh', a repulsion refitted to "
        "self-consistent density-functional pair energies (case-insensitive)."
    )
    doc_truncation = (
        "Radius at which the analytical potential ends, as a fraction of the "
        "covalent bond length of each atom pair. Below it the screened Coulomb "
        "series minus its cubic Taylor polynomial at the end radius is added to "
        "the learned energy, without any switching function: the term is "
        "non-negative, decreasing, convex and C^3, and exactly zero beyond the "
        "end radius. The default 1.1 reaches just beyond first-neighbor bonds, "
        "so the term carries the pressure of every uniform compression."
    )
    doc_clamp = (
        "Fraction of each atom pair's data edge (the separation set by "
        "`support` from the training contacts) at and below which the "
        "separation the descriptor of the learned sibling reads is frozen; "
        "between it and the data edge the read separation rises smoothly to the "
        "true one. The data edges are recorded from the training batches and "
        "stored with the model, so the clamp is the identity on every training "
        "contact except those of the fewer frames below an edge, and below the "
        "data the analytical potential alone carries the repulsion. Set it to "
        "null to let the descriptor read every separation unchanged."
    )
    doc_support = (
        "Rank, counted from the smallest, of the per-frame shortest separation "
        "of an atom pair that becomes the data edge of the clamp of the learned "
        "sibling, capped at the pair's covalent bond length; separations in the "
        "same 1e-6 Å bin count once."
    )
    return Argument(
        "inner_potential",
        dict,
        [
            Argument("mode", str, optional=True, default="zbl", doc=doc_mode),
            Argument(
                "truncation",
                float,
                optional=True,
                default=DEFAULT_TRUNCATION,
                doc=doc_truncation,
            ),
            Argument(
                "clamp",
                [float, None],
                optional=True,
                default=DEFAULT_CLAMP,
                doc=doc_clamp,
            ),
            Argument(
                "support",
                int,
                optional=True,
                default=DEFAULT_SUPPORT,
                doc=doc_support,
            ),
        ],
        doc=supported_backends("pt", "pt_expt")
        + "Analytical close-contact pair potential (e.g. ZBL), usable only as a "
        "sub-model of a `linear_ener` composition over one DPA4 or DPA4C model; "
        "its `clamp` and `support` are derived onto the learned sibling's "
        "descriptor at build time.",
    )


@hybrid_model_args_plugin.register("linear_ener")
def linear_ener_model_args() -> Argument:
    doc_weights = (
        "If the type is list of float, a list of weights for each model. "
        'If "mean", the weights are set to be 1 / len(models). '
        'If "sum", the weights are set to be 1.'
    )
    doc_shared_dict = "The definition of the shared parameters used in the `models` within linear model."
    models_args = model_args(
        exclude_hybrid=True,
        # child-only model type: valid inside `models`, rejected at top level
        extra_model_types=[inner_potential_model_args()],
    )
    models_args.name = "models"
    models_args.fold_subdoc = True
    models_args.set_dtype(list)
    models_args.set_repeat(True)
    models_args.doc = "The sub-models."
    return Argument(
        "linear_ener",
        dict,
        [
            models_args,
            Argument(
                "weights",
                [list, str],
                optional=False,
                doc=doc_weights,
            ),
            Argument(
                "shared_dict", dict, optional=True, default={}, doc=doc_shared_dict
            ),
        ],
        doc=supported_backends("tf", "pt", "pt_expt"),
    )
