# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model components, standard variants and nested model compositions."""

from dargs import (
    Argument,
    Variant,
)

from deepmd.components import (
    DESCRIPTOR_TYPE_ALIASES,
)
from deepmd.config.model import (
    learned_model_defaults,
)
from deepmd.dpmodel.neighbor.short_range import (
    DEFAULT_CLAMP,
    DEFAULT_INNER_MODE,
    DEFAULT_SMIN_ALPHA,
    DEFAULT_SUPPORT,
    DEFAULT_TRUNCATION,
)
from deepmd.dpmodel.spin import (
    DEFAULT_SPIN_SCHEME,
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
    ComponentVariant,
    argument_scope,
)


def spin_args() -> list[Argument]:
    doc_use_spin = (
        "Whether to use atomic spin model for each atom type. "
        "List of boolean values with the shape of [ntypes] to specify which types use spin, "
        "or a list of the magnetic types given either as type "
        'indices or as element symbols (e.g. `["Fe"]`), which is expanded against '
        "`type_map` so that a large type map only needs its magnetic species named."
    )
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
            "virtual_scale",
            [list[float], float],
            optional=True,
            doc=doc_virtual_scale,
        ),
        Argument(
            "scheme",
            str,
            optional=True,
            default=DEFAULT_SPIN_SCHEME,
            doc=doc_scheme,
        ),
        Argument(
            "allow_missing_label",
            bool,
            optional=True,
            default=False,
            doc=doc_allow_missing_label,
        ),
    ]


model_args_plugin = ArgsPlugin()
# for models that require another model as input
hybrid_model_args_plugin = ArgsPlugin()


@argument_scope()
def model_args(
    exclude_hybrid: bool = False,
    extra_model_types: list[Argument] | None = None,
) -> Argument:
    defaults = learned_model_defaults()
    doc_type_map = "Atom names in type-index order. Each training task needs a type map, supplied directly or by its preset. Terms of a composition inherit the parent order unless they specify their own."
    doc_data_stat_nbatch = (
        "Maximum number of batches sampled per system for normalization statistics."
    )
    doc_data_stat_protect = (
        "Lower bound on the standard deviations used to normalize fitting inputs."
    )
    doc_data_bias_nsample = (
        "Accepted for input compatibility. Set `data_stat_nbatch` to control "
        "the number of batches sampled for model statistics."
    )
    doc_use_srtab = (
        "Path to a short-range pair potential table. The first column gives the "
        "separation in Å. Remaining columns give the energy in eV for each "
        "unordered pair of types, in type-index order. With two types, the "
        "column order is 0-0, 0-1, 1-1."
    )
    doc_smin_alpha = (
        "Length scale in Å of the smooth minimum over neighbor distances "
        f"used to switch the pair table. When omitted, it is {DEFAULT_SMIN_ALPHA} Å."
    )
    doc_sw_rmin = "Lower switching distance in Å. Required when using a pair table."
    doc_sw_rmax = "Upper switching distance in Å. Required when using a pair table."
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

    registries = (model_args_plugin,)
    if not exclude_hybrid:
        registries = (*registries, hybrid_model_args_plugin)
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
                doc=doc_pair_exclude_types,
            ),
            Argument(
                "atom_exclude_types",
                list,
                optional=True,
                default=[],
                doc=doc_atom_exclude_types,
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
                doc=doc_preset_out_bias,
            ),
            Argument(
                "spin",
                dict,
                spin_args(),
                [],
                optional=True,
                doc=doc_spin,
            ),
            Argument(
                "finetune_head",
                str,
                optional=True,
                doc=doc_finetune_head,
            ),
            Argument(
                "task",
                str,
                optional=True,
                default=defaults["task"],
                doc=doc_task,
            ),
        ],
        [
            ComponentVariant(
                *registries,
                default_tag="standard",
                extra_choices=extra_model_types or (),
            ),
        ],
    )


_DOC_INFO = (
    "Metadata for this model or task. The optional `observed_type` list "
    "specifies the elements present in the training data. When omitted, "
    "training records the elements found during statistics collection."
)


def _learned_model_metadata() -> list[Argument]:
    defaults = learned_model_defaults()
    return [
        Argument(
            "model_branch_alias",
            list[str],
            optional=True,
            default=defaults["model_branch_alias"],
            doc=(
                "Alternative names for this task. Exact matches take precedence. "
                "Case-insensitive matches must select a single task."
            ),
        ),
        Argument("info", dict, optional=True, default=defaults["info"], doc=_DOC_INFO),
    ]


@model_args_plugin.register("standard")
def standard_model_args() -> Argument:
    doc_descrpt = "The descriptor of atomic environment."
    doc_fitting = "The fitting of physical properties."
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
            *_learned_model_metadata(),
            long_range_args(),
            *_bridging_method_args(),
        ],
        doc="Standard model, which contains a descriptor and a fitting.",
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
            doc=doc_bridging_method,
        ),
        Argument(
            "bridging_truncation",
            float,
            optional=True,
            default=DEFAULT_TRUNCATION,
            doc=doc_bridging_truncation,
        ),
        Argument(
            "bridging_clamp",
            [float, None],
            optional=True,
            default=DEFAULT_CLAMP,
            doc=doc_bridging_clamp,
        ),
        Argument(
            "bridging_support",
            int,
            optional=True,
            default=DEFAULT_SUPPORT,
            doc=doc_bridging_support,
        ),
    ]


@model_args_plugin.register(
    "dpa4",
    alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
)
def sezm_model_args() -> Argument:
    doc_descrpt = "Descriptor configuration for DPA4/SeZM."
    doc_fitting = "DPA4/SeZM energy or invariant property fitting network."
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
                doc=doc_descrpt,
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
                            fitting_args_plugin.get_argument("property"),
                        ],
                        optional=True,
                        default_tag="dpa4_ener",
                        doc="The type of the fitting.",
                    )
                ],
                doc=doc_fitting,
            ),
            *_learned_model_metadata(),
            long_range_args(),
            *_bridging_method_args(),
        ],
        alias=DESCRIPTOR_TYPE_ALIASES["dpa4"],
        doc="DPA4/SeZM model with an energy or invariant property head.",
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
    )


def pairtab_model_args() -> Argument:
    """Define a pair table used as an additive term in a linear composition."""
    doc_tab_file = "Path to the tabulation file."
    doc_rcut = "The cut-off radius."
    doc_sel = 'This parameter sets the number of selected neighbors. Note that this parameter is a little different from that in other descriptors. Instead of separating each type of atoms, only the summation matters. And this number is highly related with the efficiency, thus one should not make it too large. Usually 200 or less is enough. It can be:\n\n\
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
        doc="Pairwise tabulation energy model.",
    )


def inner_potential_model_args() -> Argument:
    """Define an analytical interaction for a linear composition."""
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
            Argument(
                "mode", str, optional=True, default=DEFAULT_INNER_MODE, doc=doc_mode
            ),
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
        doc="Analytical close-contact pair potential (e.g. ZBL), usable only as a "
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
        extra_model_types=[pairtab_model_args(), inner_potential_model_args()],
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
            Argument("info", dict, optional=True, doc=_DOC_INFO),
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
    )
