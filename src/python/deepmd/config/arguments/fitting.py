# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fitting network variants for the supported prediction tasks."""

from collections.abc import (
    Callable,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.components import (
    FITTING_TYPE_ALIASES,
)
from deepmd.config.model import (
    FITTING_FIELD_ALIASES,
)
from deepmd.dpmodel.fitting import (
    BaseFitting,
    DipoleFitting,
    DOSFittingNet,
    EnergyFittingNet,
    InvarFitting,
    PolarFitting,
    PropertyFittingNet,
    SeZMEnergyFittingNet,
    UniMolPretrainFitting,
)
from deepmd.dpmodel.fitting.general_fitting import (
    valid_hidden_widths,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    valid_output_width,
)

from .common import (
    ACTIVATION_CHOICES,
    PRECISION_CHOICES,
    component_field,
)
from .experts import (
    moe_argument,
)
from .plugin import (
    ArgsPlugin,
    ComponentVariant,
)

doc_vacuum_ref = (
    "For outputs with a preset bias, subtract the network prediction for an "
    "isolated atom of the same type before adding the bias. Use the same frame "
    "parameters, atomic parameters and task embedding. See ``preset_out_bias`` "
    "for the isolated state. Outputs with fitted biases are unchanged. "
    "Incompatible with ``atom_ener``."
)
doc_ener = "Fit an energy model (potential energy surface)."
doc_dos = (
    "Predict a density of states. Use ``dos.npy`` for total spectra with shape "
    "(frames, bins) and ``atom_dos.npy`` for site spectra with shape "
    "(frames, atoms, bins). Set ``numb_dos`` to the number of bins. "
    "The default DOS loss uses site spectra."
)
doc_dipole = (
    "Fit atomic dipoles. Supply `atomic_dipole.npy` with shape `(n_frames, 3 * n_atoms)` "
    "or `dipole.npy` with shape `(n_frames, 3)`."
)
doc_polar = (
    "Fit atomic polarizabilities. Supply `atomic_polarizability.npy` with shape "
    "`(n_frames, 9 * n_atoms)` or `polarizability.npy` with shape `(n_frames, 9)`."
)
doc_fitting_moe = (
    "Route fitting experts by task and element. A positive ``n_experts`` "
    "requires element-specific weights. Use a mixed-type descriptor and "
    "leave ``dim_case_embd`` at zero. The task increments and router are "
    "trainable only when all fitting layers are trainable."
)
doc_fitting_unimol_pretrain = (
    "The three self-supervised heads of Uni-Mol v1 pretraining: element prediction, coordinate "
    "denoising and pairwise distance prediction."
)

fitting_args_plugin = ArgsPlugin(BaseFitting)


_ACTIVATION = (
    f"Activation of each hidden layer. Supported values are {ACTIVATION_CHOICES}"
)
_PRECISION = (
    f"Parameter precision. Supported values are {PRECISION_CHOICES} "
    "The value ``default`` follows the interface precision."
)
_RESNET_DT = "Use a trainable step size for skip connections."
_TRAINABLE = (
    "A boolean controls the whole network. A list controls the hidden layers "
    "and the output layer in order and must have length len(`neuron`) + 1."
)
_RCOND = (
    "Stored with the fitting network. The least-squares fit of atomic output "
    "shifts uses the atomic model's ``rcond``."
)
_SEED = "Parameter initialization seed."


def _conditioning(
    field: Callable[..., Argument], *, atomic: bool = True
) -> list[Argument]:
    """Declare the frame, atom and task inputs accepted by a fitting."""
    inputs = [
        field("numb_fparam", int, doc="Number of frame parameters in `fparam.npy`."),
    ]
    if atomic:
        inputs.append(
            field(
                "numb_aparam", int, doc="Number of parameters per atom in `aparam.npy`."
            )
        )
    inputs.append(
        field(
            "default_fparam",
            list[float],
            doc=(
                "Defaults for systems without ``fparam.npy``. Supply one value per "
                "frame parameter in file column order. Each value must be finite "
                "in the precision of every network that uses it."
            ),
        )
    )
    inputs.append(
        field(
            "dim_case_embd",
            int,
            doc="Task embedding width. For a task indicator use the number of branches.",
        )
    )
    return inputs


def fitting_widths(
    kind: str, field: Callable[..., Argument] = Argument, **options: object
) -> Argument:
    """Declare ordinary fitting layers, including the latent charge readout."""
    alias = FITTING_FIELD_ALIASES.get(kind, {}).get("neuron")
    return field(
        "neuron",
        list[int],
        alias=[alias] if alias else (),
        extra_check=valid_hidden_widths,
        extra_check_errmsg="each hidden width must be a positive integer",
        doc=(
            "Positive hidden layer widths. Equal widths allow a skip connection. "
            "Use an empty list for a linear readout."
        ),
        **options,
    )


def _precision() -> Argument:
    return Argument("precision", str, optional=True, default="default", doc=_PRECISION)


def _seed() -> Argument:
    return Argument("seed", [int, None], optional=True, doc=_SEED)


def _trainable(doc: str = _TRAINABLE) -> Argument:
    return Argument(
        "trainable", [list[bool], bool], optional=True, default=True, doc=doc
    )


def _energy_reference() -> list[Argument]:
    field = component_field(InvarFitting)
    return [
        Argument(
            "atom_ener",
            list[float | None],
            optional=True,
            default=[],
            doc="A non-null entry enables subtraction of the network prediction at "
            "zero descriptor for that type. The entry's value is ignored. With "
            "any non-null entry, subtraction also applies to omitted trailing "
            "types and to all types in a shared network. To prescribe isolated-atom "
            "energies, use ``model.preset_out_bias`` with ``vacuum_ref``.",
        ),
        field("vacuum_ref", bool, doc=doc_vacuum_ref),
        field(
            "use_aparam_as_mask",
            bool,
            doc="Omit atomic parameters from the fitting input. This option does "
            "not exclude atoms from the prediction.",
        ),
        moe_argument(doc_fitting_moe),
    ]


@fitting_args_plugin.register(
    "density", doc="Electron density at grid points with the `grid_density` objective."
)
def fitting_density() -> list[Argument]:
    # Grid points have no atomic parameters or per-element output shifts.
    field = component_field(InvarFitting)
    return [
        *_conditioning(field, atomic=False),
        fitting_widths("density", optional=True, default=[120, 120, 120]),
        field("activation_function", str, doc=_ACTIVATION),
        _precision(),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _trainable(),
        _seed(),
    ]


@fitting_args_plugin.register("ener", doc=doc_ener)
def fitting_ener() -> list[Argument]:
    field = component_field(EnergyFittingNet)
    return [
        *_conditioning(field),
        fitting_widths("ener", field),
        field("activation_function", str, doc=_ACTIVATION),
        _precision(),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _trainable(),
        field("rcond", [float, None], doc=_RCOND),
        _seed(),
        *_energy_reference(),
    ]


@fitting_args_plugin.register(
    "dpa4_ener",
    alias=FITTING_TYPE_ALIASES["dpa4_ener"],
    doc=(
        "Fit atomic energies with gated hidden layers. This is the default "
        "energy head for ``model.type = dpa4``."
    ),
)
def fitting_sezm_ener() -> list[Argument]:
    field = component_field(SeZMEnergyFittingNet)
    return [
        *_conditioning(field),
        Argument(
            "neuron",
            list[int],
            optional=True,
            default=[0],
            alias=[FITTING_FIELD_ALIASES["dpa4_ener"]["neuron"]],
            extra_check=lambda widths: valid_hidden_widths(widths, allow_auto=True),
            extra_check_errmsg="each hidden width must be a non-negative integer",
            doc=(
                "Supply nonnegative hidden layer widths or an empty list for a linear "
                "readout. A zero sets that width to 8/3 of the fitting input width, "
                "rounded up to a multiple of 32. The input includes concatenated "
                "frame parameters, atomic parameters and task embeddings."
            ),
        ),
        field("activation_function", str, doc=_ACTIVATION),
        field("precision", str, doc=_PRECISION),
        field(
            "resnet_dt",
            bool,
            doc=(
                "GLU layers do not use a residual step size. The latent charge "
                "network inherits this setting unless overridden in ``charge_net``."
            ),
        ),
        _trainable(
            "A list enables training of the network only if every entry is true."
        ),
        component_field(InvarFitting)("rcond", [float, None], doc=_RCOND),
        field("seed", [int, None], doc=_SEED),
        *_energy_reference(),
        field(
            "case_film_embd",
            bool,
            doc=(
                "When ``dim_case_embd`` is positive, use the task embedding to "
                "scale and shift hidden features. The embedding then contributes "
                "no columns to the fitting input."
            ),
        ),
    ]


@fitting_args_plugin.register("dos", doc=doc_dos)
def fitting_dos() -> list[Argument]:
    field = component_field(DOSFittingNet)
    return [
        *_conditioning(field),
        fitting_widths("dos", field),
        field("activation_function", str, doc=_ACTIVATION),
        field("precision", str, doc=_PRECISION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        field("trainable", [list[bool], bool], doc=_TRAINABLE),
        field("rcond", [float, None], doc=_RCOND),
        _seed(),
        field(
            "numb_dos",
            int,
            extra_check=valid_output_width,
            extra_check_errmsg="must be a positive integer",
            doc="Number of points on the density-of-states grid.",
        ),
    ]


@fitting_args_plugin.register(
    "population", doc="Spin-resolved atomic electron populations."
)
def fitting_population() -> list[Argument]:
    field = component_field(InvarFitting)
    return [
        *_conditioning(field),
        fitting_widths("population", optional=True, default=[128, 128, 128]),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _seed(),
        _trainable(),
    ]


@fitting_args_plugin.register(
    "property",
    doc="Predict an invariant property with ``task_dim`` components per frame.",
)
def fitting_property() -> list[Argument]:
    field = component_field(PropertyFittingNet)
    return [
        *_conditioning(field),
        fitting_widths("property", optional=True, default=[120, 120, 120]),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _seed(),
        field(
            "task_dim",
            int,
            extra_check=valid_output_width,
            extra_check_errmsg="must be a positive integer",
            doc="Number of output components per property.",
        ),
        field(
            "intensive",
            bool,
            doc="Average the atomic predictions over the frame. If false, sum them.",
        ),
        field(
            "distinguish_types",
            bool,
            doc="Compute output statistics separately for each atom type.",
        ),
        Argument(
            "property_name",
            str,
            doc="Label filename without the ``.npy`` extension, for example ``gap`` for ``gap.npy``.",
        ),
        field("trainable", [list[bool], bool], doc=_TRAINABLE),
    ]


@fitting_args_plugin.register("polar", doc=doc_polar)
def fitting_polar() -> list[Argument]:
    field = component_field(PolarFitting)
    return [
        *_conditioning(field),
        fitting_widths("polar", field),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _trainable(),
        field(
            "fit_diag",
            bool,
            doc="Fit only diagonal coefficients before rotation into the laboratory frame.",
        ),
        Argument(
            "scale",
            [list[float], float],
            optional=True,
            default=1.0,
            doc="Polarizability scale, shared or specified in type-map order.",
        ),
        field("shift_diag", bool, doc="Apply a shift to the diagonal polarizability."),
        _seed(),
    ]


@fitting_args_plugin.register("dipole", doc=doc_dipole)
def fitting_dipole() -> list[Argument]:
    field = component_field(DipoleFitting)
    return [
        *_conditioning(field),
        fitting_widths("dipole", field),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _trainable(),
        _seed(),
    ]


@fitting_args_plugin.register("unimol_pretrain", doc=doc_fitting_unimol_pretrain)
def fitting_unimol_pretrain() -> list[Argument]:
    field = component_field(UniMolPretrainFitting)
    return [
        field("n_token", int, doc="Vocabulary size of the element prediction head."),
        field(
            "attention_heads",
            int,
            doc=(
                "Number of attention channels per pair. For coordinate or distance "
                "prediction, match ``descriptor.encoder_attention_heads``."
            ),
        ),
        field(
            "max_atoms",
            int,
            doc=(
                "Maximum number of real atoms per molecule. For the distance head, "
                "use the same value as ``descriptor.max_atoms``."
            ),
        ),
        field("activation_function", str, doc=_ACTIVATION),
        field("mask_token_head", bool, doc="Predict masked elements."),
        field("coord_head", bool, doc="Predict denoised coordinates."),
        field("dist_head", bool, doc="Predict interatomic distances."),
        _precision(),
        Argument("seed", [int, list, None], optional=True, doc=_SEED),
    ]


def fitting_variant_type_args() -> Variant:
    return ComponentVariant(
        fitting_args_plugin, default_tag="ener", doc="Choose the quantity to predict."
    )
