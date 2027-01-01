# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model components, standard variants and nested model compositions."""

from functools import (
    cache,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.task_names import (
    RANDOM_HEAD_DOC,
)
from deepmd.dpmodel.definition.constraints import (
    LINEAR_MODEL_TYPES,
    learned_model_defaults,
)
from deepmd.dpmodel.definition.names import (
    DESCRIPTOR_TYPE_ALIASES,
    DPA4_ENERGY_FITTINGS,
)
from deepmd.dpmodel.elements.output_bias import (
    bundled_preset_out_bias_tables,
)
from deepmd.dpmodel.options.descriptor.choices import (
    descriptor_fields,
    descrpt_variant_type_args,
    uses_mixed_neighbors,
)
from deepmd.dpmodel.options.layers.environment import (
    AUTO_SEL,
    valid_pairs,
)
from deepmd.dpmodel.options.layers.variants import (
    ComponentFields,
    ComponentVariant,
    argument_scope,
)
from deepmd.dpmodel.options.model.fitting import (
    fitting_fields,
    fitting_output_kind,
    fitting_variant_type_args,
)
from deepmd.dpmodel.options.model.long_range import (
    long_range_args,
)
from deepmd.dpmodel.options.model.short_range import (
    CONTACT_RESOLUTION,
    DEFAULT_CLAMP,
    DEFAULT_INNER_MODE,
    DEFAULT_SMIN_ALPHA,
    DEFAULT_SUPPORT,
    DEFAULT_TRUNCATION,
)
from deepmd.dpmodel.options.model.spin import (
    DEFAULT_SPIN_SCHEME,
)


def spin_args() -> list[Argument]:
    doc_use_spin = (
        "List magnetic types by symbol or zero-based index, or supply one "
        "Boolean per entry in ``type_map``."
    )
    doc_virtual_scale = (
        "DeepSpin requires ``virtual_scale`` and places each virtual site at "
        "``r + virtual_scale * spin``. Supply a single value, one per type or "
        "one per magnetic type in ``type_map`` order. Native spin ignores this setting."
    )
    doc_scheme = (
        "For DPA4 and DPA4C, choose ``native:soc`` if the reference calculations "
        "include spin-orbit coupling, or ``native:nonsoc`` otherwise. The latter "
        "preserves invariance under independent global spin rotations. "
        "Native spin computes magnetic forces from the negative spin gradient of the "
        "energy. Other models use the default ``deepspin`` virtual sites."
    )
    doc_allow_missing_label = (
        "For native spin only, fill missing spin inputs with zeros. "
        "This option supplies no magnetic force labels."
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


model_fields = ComponentFields("model")
_TABLE_DOC = (
    "The first column gives the separation in Å. The remaining columns give "
    "energies in eV for unordered pairs in type-index order. With two types, "
    "the pair columns are 0-0, 0-1 and 1-1."
)


@cache
def _bias_doc() -> str:
    tables = ", ".join(
        f"``{name}``" for name in sorted(bundled_preset_out_bias_tables())
    )
    return (
        "Set atomic biases by output name. For each output, supply one of the "
        "following values.\n\n"
        f"- A bundled table of atomic energies in eV. Available names are {tables}. "
        "A bundled name takes precedence over a file with the same name.\n"
        "- A path to a JSON object keyed by element, relative to the working directory "
        "or absolute. The model stores the resolved values.\n"
        '- An element mapping, for example ``{"energy": {"O": -430.1, "H": -13.6}}``.\n'
        '- A list in ``type_map`` order. In ``{"energy": [-430.1, null]}``, '
        "the second type must be absent from the data or excluded.\n\n"
        "Omit an output to fit its bias. Naming an output reserves it for the "
        "preset even when the table is empty. Supply a value for every contributing "
        "element used in training or validation. Zero is a value. A null entry "
        "leaves that element unassigned. Elements outside ``type_map`` are ignored. "
        "Dipole models take no bias.\n\n"
        "With ``vacuum_ref``, the bias fixes the output for an isolated atom in "
        "its reference state. An element entry can specify ``value`` and the "
        'state, for example ``{"value": -3.4, "spin": 3.0}``. For native spin, '
        "``spin`` is the moment magnitude in spin input units. Its default is the "
        "number of unpaired electrons in the neutral ground state. With "
        "``add_chg_spin_ebd``, supply ``charge`` and ``multiplicity`` together or "
        "use the descriptor's ``default_chg_spin``."
    )


def _term_fields() -> list[Argument]:
    """Element order, exclusions and calibration apply to each atomic model."""
    defaults = learned_model_defaults()
    return [
        Argument(
            "type_map",
            list[str],
            optional=True,
            doc=(
                "List distinct type names in type-index order. All tasks must resolve "
                "to the same nonempty list, supplied directly, by a preset or through "
                "``shared_dict``. A linear term inherits the parent order by default. "
                "A custom list must cover every parent type."
            ),
        ),
        Argument(
            "pair_exclude_types",
            list[list[int]],
            extra_check=valid_pairs,
            extra_check_errmsg="each pair must contain two type indices",
            optional=True,
            doc="Exclude these type pairs from the entire model, including analytical terms.",
        ),
        Argument(
            "atom_exclude_types",
            list[int],
            optional=True,
            default=[],
            doc="Exclude the atomic contributions of the listed types.",
        ),
        Argument(
            "preset_out_bias",
            dict[
                str,
                list[float | list | dict | None]
                | dict[str, float | list | dict | None]
                | str,
            ],
            optional=True,
            default=defaults["preset_out_bias"],
            doc=_bias_doc(),
        ),
    ]


def _stat_protection(*, default: float | None = None) -> Argument:
    # A missing component value inherits the task setting. An explicit value
    # can equal the global default even when the task uses another floor.
    return Argument(
        "data_stat_protect",
        float,
        optional=True,
        doc=(
            "Finite, nonnegative lower bound on the standard deviations used to "
            "normalize fitting inputs. Zero disables the lower bound. The resulting "
            "standard deviations must be positive and their reciprocals must be "
            "finite and nonzero in the fitting precision. "
            "A learned term in a linear model inherits the model setting by default. "
            "For an analytical bridge, the two levels must agree if both specify "
            "non-default values."
        ),
        **({} if default is None else {"default": default}),
    )


def _model_fields(*, multi_task: bool) -> list[Argument]:
    """A task owns sampling, fine-tuning, spin and switching options."""
    defaults = learned_model_defaults()
    return [
        *_term_fields(),
        Argument(
            "data_stat_nbatch",
            int,
            optional=True,
            default=defaults["data_stat_nbatch"],
            doc=(
                "Sample up to this many nonempty batches per system for input "
                "statistics. LMDB systems use a separate quota for each stored "
                "atom count. For an output with no labels in the sample, bias "
                "fitting can use its first labeled batch from the remaining frames."
            ),
        ),
        _stat_protection(default=defaults["data_stat_protect"]),
        Argument(
            "use_srtab",
            str,
            optional=True,
            doc=(
                "Path to a short-range pair potential table. Requires an ``ener`` "
                "fitting without spin, analytical bridging or long-range terms. "
                + _TABLE_DOC
            ),
        ),
        Argument(
            "smin_alpha",
            float,
            optional=True,
            doc=(
                "Length scale in Å of the smooth minimum over neighbor distances "
                f"used to switch the pair table. Defaults to {DEFAULT_SMIN_ALPHA} Å."
            ),
        ),
        Argument(
            "sw_rmin",
            float,
            optional=True,
            doc="Lower switching distance in Å. Required with ``use_srtab``.",
        ),
        Argument(
            "sw_rmax",
            float,
            optional=True,
            doc="Upper switching distance in Å. Required with ``use_srtab``.",
        ),
        Argument(
            "spin",
            dict,
            spin_args(),
            optional=True,
            doc="Select magnetic elements and their spin representation.",
        ),
        Argument(
            "finetune_head",
            str,
            optional=True,
            extra_check=lambda name: bool(name.strip()),
            extra_check_errmsg="Expected a nonempty source task name or alias.",
            doc=(
                "Set the source for each multi-task fine-tuning branch. When omitted, "
                "a same-name task retains its fitting head and bias. Other tasks use "
                "RANDOM. An explicit source transfers its head and recalibrates "
                "fitted biases. Conversion to native spin also recalibrates a "
                "same-name task. " + RANDOM_HEAD_DOC
            ),
        ),
        Argument(
            "model_branch_alias",
            list[str],
            optional=True,
            default=defaults["model_branch_alias"],
            extra_check=lambda aliases: all(name.strip() for name in aliases),
            extra_check_errmsg="Expected nonempty task aliases.",
            doc=(
                "Alternative names for this task. Exact matches take precedence. "
                "Case-insensitive matches must select a single task. "
                "All spellings of ``RANDOM`` are reserved for fine-tuning."
            ),
        )
        if multi_task
        else Argument(
            "task",
            str,
            optional=True,
            default=defaults["task"],
            extra_check=lambda name: name is None or bool(name.strip()),
            extra_check_errmsg="Expected a nonempty task name.",
            doc=(
                "Name of the single-task source for fine-tuning. "
                "The name ``Default`` also selects this model. "
                "All spellings of ``RANDOM`` are reserved for fine-tuning."
            ),
        ),
    ]


@argument_scope()
def model_args(*, multi_task: bool = False) -> Argument:
    return Argument(
        "model",
        dict,
        _model_fields(multi_task=multi_task),
        [ComponentVariant(model_fields, default_tag="standard")],
    )


_DOC_INFO = (
    "Metadata for this model or task. The optional `observed_type` list "
    "specifies the elements present in the training data. When omitted, "
    "training records the elements found during statistics collection."
)


def _contact_args(prefix: str = "") -> list[Argument]:
    """Declare the same geometry for the shorthand and explicit bridge."""
    return [
        Argument(
            f"{prefix}truncation",
            float,
            optional=True,
            default=DEFAULT_TRUNCATION,
            doc=(
                "Cutoff as a fraction of each pair's covalent bond length. "
                "Subtracting the cubic Taylor polynomial at the cutoff makes "
                "the analytical term C³ and zero at and beyond the cutoff."
            ),
        ),
        Argument(
            f"{prefix}clamp",
            [float, None],
            optional=True,
            default=DEFAULT_CLAMP,
            doc=(
                f"Let d be the pair threshold set by ``{prefix}support``. "
                f"At distances up to ``{prefix}clamp * d`` the descriptor reads a "
                "constant distance. It recovers the actual distance smoothly at d. "
                "Set to ``null`` to read the actual distance everywhere."
            ),
        ),
        Argument(
            f"{prefix}support",
            int,
            optional=True,
            default=DEFAULT_SUPPORT,
            doc=(
                "For each element pair, take its shortest separation per sampled "
                f"frame and count each {CONTACT_RESOLUTION:g} Å bin once. This "
                "one-based rank from the smallest separation selects the threshold "
                "d. Use the covalent bond length if fewer bins lie below it."
            ),
        ),
    ]


def _bridging_method_args() -> list[Argument]:
    return [
        Argument(
            "bridging_method",
            str,
            optional=True,
            default="None",
            doc=(
                "Choose ZBL or NLH for analytical short-range repulsion with "
                "DPA4 or DPA4C. Names are case-insensitive. Use ``None`` to "
                "disable bridging. Property heads use only the contact geometry."
            ),
        ),
        *_contact_args("bridging_"),
    ]


def _learned_model_args(kind: str, *, linear: bool = False) -> Argument:
    """Limit linear terms to energy heads with mixed-type environments."""
    if kind == "dpa4":
        descriptor = Variant(
            "type",
            [descriptor_fields.get_argument("dpa4")],
            optional=True,
            default_tag="dpa4",
        )
        fitting = ComponentVariant(
            fitting_fields,
            default_tag="dpa4_ener",
            allowed=lambda head: (
                head in DPA4_ENERGY_FITTINGS
                or (not linear and fitting_output_kind(head) == "property")
            ),
            doc=""
            if linear
            else (
                "Choose ``dpa4_ener`` for energies and forces or ``property`` "
                "for an invariant target."
            ),
        )
        doc = "DPA4 (SeZM) with an equivariant message-passing descriptor."
    elif linear:
        descriptor = ComponentVariant(descriptor_fields, allowed=uses_mixed_neighbors)
        fitting = ComponentVariant(
            fitting_fields,
            default_tag="ener",
            allowed=lambda head: fitting_output_kind(head) in (None, "ener"),
        )
        doc = "Predict a differentiable scalar energy for a mixed-type environment."
    else:
        descriptor = descrpt_variant_type_args()
        fitting = fitting_variant_type_args()
        doc = (
            "The descriptor encodes each atomic environment. The fitting network "
            "maps these features to the requested property."
        )
    fields = [
        Argument("descriptor", dict, sub_variants=[descriptor]),
        Argument("fitting_net", dict, sub_variants=[fitting]),
        Argument("info", dict, optional=True, default={}, doc=_DOC_INFO),
        long_range_args(),
    ]
    if not linear:
        fields.extend(_bridging_method_args())
    else:
        fields.append(_stat_protection())
    return Argument(
        kind, dict, fields, alias=DESCRIPTOR_TYPE_ALIASES.get(kind, ()), doc=doc
    )


@model_fields.register("standard")
def standard_model_args() -> Argument:
    return _learned_model_args("standard")


@model_fields.register("dpa4", alias=DESCRIPTOR_TYPE_ALIASES["dpa4"])
def sezm_model_args() -> Argument:
    return _learned_model_args("dpa4")


def pairtab_model_args() -> Argument:
    """Define a pair table used as an additive term in a linear composition."""
    return Argument(
        "pairtab",
        dict,
        [
            Argument("tab_file", str, doc="Path to the pair table. " + _TABLE_DOC),
            Argument("rcut", float, doc="Cutoff radius in Å."),
            Argument(
                "sel",
                [int, list[int], str],
                doc=(
                    "Set a total neighbor capacity or supply a list whose entries "
                    "are summed. " + AUTO_SEL
                ),
            ),
        ],
        doc="Add a tabulated pair energy.",
    )


def inner_potential_model_args() -> Argument:
    """Define an analytical interaction for a linear composition."""
    return Argument(
        "inner_potential",
        dict,
        [
            Argument(
                "mode",
                str,
                optional=True,
                default=DEFAULT_INNER_MODE,
                doc=(
                    "Choose the universal ZBL screened repulsion or NLH, refitted "
                    "to density-functional pair energies. Names are case-insensitive."
                ),
            ),
            *_contact_args(),
        ],
        doc="Add analytical repulsion to one DPA4 or DPA4C energy model.",
    )


@model_fields.register("linear_ener")
def linear_ener_model_args() -> Argument:
    """Declare the composition and its supported inline components."""
    analytical = {
        "pairtab": pairtab_model_args,
        "inner_potential": inner_potential_model_args,
    }
    choices = [
        analytical[name]()
        if name in analytical
        else _learned_model_args(name, linear=True)
        for name in LINEAR_MODEL_TYPES
    ]
    terms = Argument(
        "models",
        list,
        sub_fields=_term_fields(),
        sub_variants=[Variant("type", choices, optional=True, default_tag="standard")],
        repeat=True,
        fold_subdoc=True,
        doc=(
            "Define each term inline. Learned terms require mixed atom types and a "
            "differentiable scalar energy. Specify native spin on the parent. "
            "``pairtab`` requires ``tab_file``, ``rcut`` and ``sel``.\n\n"
            "For analytical bridging, combine one ``inner_potential`` with one DPA4 "
            "or DPA4C energy model and set ``weights`` to ``sum``. Both terms inherit "
            "the parent ``type_map`` and any explicit list must match it exactly. "
            "See :doc:`Combine energy predictions </model/interactions/linear>`."
        ),
    )
    return Argument(
        "linear_ener",
        dict,
        [
            terms,
            Argument("info", dict, optional=True, doc=_DOC_INFO),
            Argument(
                "weights",
                [list[float], str],
                doc=(
                    "Supply one numeric weight per model in ``models`` order. "
                    "Use ``sum`` for unit weights or ``mean`` for equal weights "
                    "summing to one."
                ),
            ),
        ],
        doc="Combine atomic energies with fixed weights.",
    )
