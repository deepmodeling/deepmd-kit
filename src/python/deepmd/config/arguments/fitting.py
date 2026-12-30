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
    DipoleFitting,
    DOSFittingNet,
    EnergyFittingNet,
    InvarFitting,
    PolarFitting,
    PropertyFittingNet,
    SeZMEnergyFittingNet,
    UniMolPretrainFitting,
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
    "Reference the fitting network output of every atom to the output the same network gives "
    "an isolated atom of the same type under the same frame parameters, atomic parameters and "
    "case embedding, so that the energy of an atom without neighbors is exactly its output bias. "
    "The reference applies to an output whose bias `preset_out_bias` fixes, which makes the preset value "
    "the isolated-atom energy of every element; an output whose bias is fitted from the data keeps the "
    "plain network output. It cannot be combined with `atom_ener`."
)
doc_ener = "Fit an energy model (potential energy surface)."
doc_dos = "Fit a density of states model. The total density of states / site-projected density of states labels should be provided by `dos.npy` or `atom_dos.npy` in each data system. The file has a number of frames (rows) and a number of energy-grid columns (multiplied by the number of atoms in `atom_dos.npy`). See `loss` parameter."
doc_dipole = (
    "Fit atomic dipoles. Supply `atomic_dipole.npy` with shape `(n_frames, 3 * n_atoms)` "
    "or `dipole.npy` with shape `(n_frames, 3)`."
)
doc_polar = (
    "Fit atomic polarizabilities. Supply `atomic_polarizability.npy` with shape "
    "`(n_frames, 9 * n_atoms)` or `polarizability.npy` with shape `(n_frames, 9)`."
)
doc_fitting_moe = (
    "Mixture of experts (MoE) of the fitting network: every atom is fitted "
    "with weights that depend on the task of the model and on its element. "
    "Every branch of a multi-task model is a task, and a single-task model is "
    "one task. A router mixes experts by the task and the element of the atom, "
    "so a positive `n_experts` requires `element`. Requires a mixed-type "
    "descriptor, with which all elements share one fitting network, and "
    "excludes `dim_case_embd`. Before freezing, `dp moe-merge` merges "
    "the experts into a fitting network without MoE, or into one that keeps "
    "the weights of chosen elements."
)
doc_fitting_unimol_pretrain = (
    "The three self-supervised heads of Uni-Mol v1 pretraining: element prediction, coordinate "
    "denoising and pairwise distance prediction."
)

fitting_args_plugin = ArgsPlugin()


_ACTIVATION = (
    f"Activation of each hidden layer. Supported values are {ACTIVATION_CHOICES}"
)
_PRECISION = f"Parameter precision. Supported values are {PRECISION_CHOICES}"
_NEURON = "Widths of the hidden layers. Equal widths allow a skip connection."
_RESNET_DT = "Use a trainable step size for skip connections."
_TRAINABLE = (
    "A boolean controls the whole network. A list controls the hidden layers "
    "and the output layer in order and must have length len(`neuron`) + 1."
)
_RCOND = "Cutoff ratio for the least-squares fit of atomic output shifts."
_SEED = "Parameter initialization seed."


def _conditioning(
    field: Callable[..., Argument], *, atomic: bool = True, frame_default: bool = True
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
    if frame_default:
        inputs.append(
            field(
                "default_fparam",
                list[float],
                doc="Frame parameters to use when a system has no `fparam.npy`.",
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


def _widths(
    field: Callable[..., Argument], kind: str, default: list[int] | None = None
) -> Argument:
    aliases = [FITTING_FIELD_ALIASES[kind]["neuron"]]
    if default is None:
        return field("neuron", list[int], alias=aliases, doc=_NEURON)
    return Argument(
        "neuron", list[int], optional=True, default=default, alias=aliases, doc=_NEURON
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
            doc="Isolated-atom energies in eV, in type-map order.",
        ),
        field("vacuum_ref", bool, doc=doc_vacuum_ref),
        field(
            "use_aparam_as_mask",
            bool,
            doc="Use the atomic parameter as a mask and omit it from the embedding.",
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
        _widths(field, "density"),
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
        _widths(field, "ener"),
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
    doc=doc_ener,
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
            doc="Hidden layer widths. Use 0 to derive a width from the descriptor.",
        ),
        field("activation_function", str, doc=_ACTIVATION),
        field("precision", str, doc=_PRECISION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _trainable(
            "A list enables training of the network only if every entry is true."
        ),
        component_field(InvarFitting)("rcond", [float, None], doc=_RCOND),
        field("seed", [int, None], doc=_SEED),
        *_energy_reference(),
        field(
            "case_film_embd",
            bool,
            doc="Modulate features with the task embedding using FiLM in place of concatenation.",
        ),
    ]


@fitting_args_plugin.register("dos", doc=doc_dos)
def fitting_dos() -> list[Argument]:
    field = component_field(DOSFittingNet)
    return [
        *_conditioning(field),
        field("neuron", list[int], doc=_NEURON),
        field("activation_function", str, doc=_ACTIVATION),
        field("precision", str, doc=_PRECISION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        field("trainable", [list[bool], bool], doc=_TRAINABLE),
        field("rcond", [float, None], doc=_RCOND),
        _seed(),
        field("numb_dos", int, doc="Number of points on the density-of-states grid."),
    ]


@fitting_args_plugin.register(
    "population", doc="Spin-resolved atomic electron populations."
)
def fitting_population() -> list[Argument]:
    field = component_field(InvarFitting)
    return [
        *_conditioning(field, frame_default=False),
        _widths(field, "population", [128, 128, 128]),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _seed(),
        _trainable(),
    ]


@fitting_args_plugin.register("property")
def fitting_property() -> list[Argument]:
    field = component_field(PropertyFittingNet)
    return [
        *_conditioning(field),
        _widths(field, "property", [120, 120, 120]),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _seed(),
        field("task_dim", int, doc="Number of output components per property."),
        field("intensive", bool, doc="Average the atomic predictions over the frame."),
        field(
            "distinguish_types",
            bool,
            doc="Compute output statistics separately for each atom type.",
        ),
        Argument("property_name", str, doc="Name of the property in the data system."),
        field("trainable", [list[bool], bool], doc=_TRAINABLE),
    ]


@fitting_args_plugin.register("polar", doc=doc_polar)
def fitting_polar() -> list[Argument]:
    field = component_field(PolarFitting)
    return [
        *_conditioning(field),
        _widths(field, "polar"),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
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
        _widths(field, "dipole"),
        field("activation_function", str, doc=_ACTIVATION),
        field("resnet_dt", bool, doc=_RESNET_DT),
        _precision(),
        _seed(),
    ]


@fitting_args_plugin.register("unimol_pretrain", doc=doc_fitting_unimol_pretrain)
def fitting_unimol_pretrain() -> list[Argument]:
    field = component_field(UniMolPretrainFitting)
    return [
        field("n_token", int, doc="Vocabulary size of the element prediction head."),
        field("attention_heads", int, doc="Number of attention channels per pair."),
        field("max_atoms", int, doc="Maximum molecule size for the distance head."),
        field("activation_function", str, doc=_ACTIVATION),
        field("mask_token_head", bool, doc="Predict masked elements."),
        field("coord_head", bool, doc="Predict denoised coordinates."),
        field("dist_head", bool, doc="Predict interatomic distances."),
        _precision(),
        Argument("seed", [int, list, None], optional=True, doc=_SEED),
    ]


def fitting_variant_type_args() -> Variant:
    return ComponentVariant(
        fitting_args_plugin, default_tag="ener", doc="Type of the fitting network."
    )
