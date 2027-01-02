# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical outputs, derivative requests and their frame and node axes."""

import math
from collections.abc import (
    Iterator,
    Mapping,
)
from enum import (
    IntEnum,
)
from typing import (
    Any,
    NamedTuple,
)

from deepmd.atomistic.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
    QuantitySpec,
)


def check_var(var: Any, var_def: "OutputVariableDef") -> None:
    """Check fitting components after the frame and optional node axes."""
    offset = 2 if var_def.atomic else 1
    expected = var_def.shape
    if len(var.shape) != offset + len(expected):
        axes = "axes" if var_def.atomic else "axis"
        raise ValueError(
            f"Expected {offset} leading {axes} and component shape {expected} "
            f"for {var_def.name}, got shape {tuple(var.shape)}."
        )
    actual = list(var.shape[offset:])
    stop = -1 if expected and expected[-1] == -1 else None
    if actual[:stop] != expected[:stop]:
        raise ValueError(
            f"Expected component shape {expected} for {var_def.name}, got {actual}."
        )


class OutputVariableCategory(IntEnum):
    """Physical categories encoded in output metadata."""

    OUT = 0
    REDU = 1
    DERV_R = 2
    DERV_C = 4
    DERV_C_REDU = 5
    DERV_R_DERV_R = 10
    DERV_R_MAG = 18


# The appended components determine the position of a scalar fitting axis.
# Virials store the force index first. Each Hessian index also selects an atom.
_DERIVATIVES = {
    OutputVariableCategory.DERV_R: ("force", (3,)),
    OutputVariableCategory.DERV_R_MAG: ("force_mag", (3,)),
    OutputVariableCategory.DERV_C_REDU: ("virial", (9,)),
    OutputVariableCategory.DERV_C: ("atom_virial", (9,)),
    OutputVariableCategory.DERV_R_DERV_R: ("hessian", (3, 3)),
}


class OutputVariableDef:
    """Component shape, reduction and physical derivatives of one variable.

    The fitting shape excludes frame and node axes. A node can denote an
    atom or a query point. Reducible outputs sum over owned sites or take
    the mean over valid sites for intensive quantities. Forces are negative
    coordinate derivatives of a frame quantity. Virials are negative strain
    derivatives at fixed fractional coordinates. Magnetic forces differentiate
    the same quantity with respect to spin, with one cell response per frame.

    For energy in eV, the force, virial, magnetic force and Cartesian Hessian
    have units of eV/Å, eV, eV/μB and eV/Å² respectively. A Cartesian Hessian
    belongs to a frame because its two axes each enumerate all the atoms.
    """

    def __init__(
        self,
        name: str,
        shape: list[int],
        reducible: bool = False,
        r_differentiable: bool = False,
        c_differentiable: bool = False,
        atomic: bool = True,
        category: int = OutputVariableCategory.OUT.value,
        r_hessian: bool = False,
        magnetic: bool = False,
        intensive: bool = False,
        query: bool = False,
    ) -> None:
        self.name = name
        self.shape = list(shape)
        self.size = math.prod(self.shape)
        self.atomic = atomic
        if query and not atomic:
            raise ValueError("Query outputs require a node axis.")
        self.query = query
        self.reducible = reducible
        self.r_differentiable = r_differentiable
        self.c_differentiable = c_differentiable
        if self.c_differentiable and not self.r_differentiable:
            raise ValueError("c differentiable requires r_differentiable")
        if self.reducible and not self.atomic:
            raise ValueError("a reducible variable should be atomic")
        if intensive and not self.reducible:
            raise ValueError("an intensive variable should be reducible")
        self.category = OutputVariableCategory(category)
        self.r_hessian = r_hessian
        self.magnetic = magnetic
        self.intensive = intensive
        if self.r_hessian and not self.reducible:
            raise ValueError("A Hessian is defined only for reducible outputs")
        if self.r_hessian and not self.r_differentiable:
            raise ValueError("A Hessian requires r_differentiable=True")

    def is_reduced(self) -> bool:
        """Whether the field is a frame reduction, including a total virial."""
        return self.category in (
            OutputVariableCategory.REDU,
            OutputVariableCategory.DERV_C_REDU,
        )

    def is_frame_output(self) -> bool:
        """Whether a prediction without atomic contributions includes this field.

        Cartesian and magnetic forces retain their node axes in this request.
        A direct readout without a reduction has no separate atomic variant.
        """
        if self.category == OutputVariableCategory.OUT:
            return not self.reducible and self.name != "mask"
        return self.category != OutputVariableCategory.DERV_C

    def inference_shape(self, nframes: int, natoms: int, ngrid: int) -> list[int]:
        """Return the frame-major tensor shape before client-specific axis moves.

        A node precedes the fitting components and Cartesian axes. The two
        Cartesian axes of a Hessian each enumerate all atoms in the frame.
        """
        if self.query:
            components = [] if self.shape == [1] else self.shape
            return [nframes, ngrid, *components]
        if self.category == OutputVariableCategory.DERV_R_DERV_R:
            return [nframes, *self.shape[:-2], 3 * natoms, 3 * natoms]
        if self.atomic:
            return [nframes, natoms, *self.shape]
        return [nframes, *self.shape]

    def serialize(self) -> dict[str, Any]:
        """Return the independent constructor fields of this physical output."""
        return {
            "name": self.name,
            "shape": list(self.shape),
            "reducible": self.reducible,
            "r_differentiable": self.r_differentiable,
            "c_differentiable": self.c_differentiable,
            "atomic": self.atomic,
            "category": int(self.category),
            "r_hessian": self.r_hessian,
            "magnetic": self.magnetic,
            "intensive": self.intensive,
            "query": self.query,
        }

    def copy(self) -> "OutputVariableDef":
        """Return an independent variable definition, including its shape."""
        return OutputVariableDef(**self.serialize())

    def squeeze(self, dim: int) -> None:
        """Remove a singleton fitting axis from the public component shape."""
        if -len(self.shape) <= dim < len(self.shape) and self.shape[dim] == 1:
            self.shape.pop(dim)


class OutputRequest(NamedTuple):
    """Selected observables and the independent need for a second derivative.

    A Hessian or exact Hessian-vector product uses a differentiable force.
    A finite difference instead makes two independent force requests.
    """

    atomic: bool
    reduced: bool
    force: bool
    virial: bool
    atom_virial: bool
    magnetic: bool
    second: bool

    @property
    def spatial(self) -> bool:
        """Whether positions participate in the geometric pullback."""
        return self.force or self.virial or self.second

    @property
    def needs_derivatives(self) -> bool:
        """Whether the request needs a geometric or magnetic pullback."""
        return self.spatial or self.magnetic

    @property
    def needs_reduction(self) -> bool:
        """Whether to assemble the frame value for output or differentiation."""
        return self.reduced or self.needs_derivatives


ENERGY_OUTPUTS = {
    "energy": ENERGY,
    "atom_energy": QuantitySpec(("atom",), "eV"),
    "force": FORCE,
    "virial": VIRIAL,
    "atom_virial": QuantitySpec(("atom", "xyz", "xyz"), "eV"),
    "hessian": QuantitySpec(("atom", "xyz", "atom", "xyz"), "eV/Å²"),
    "hvp": QuantitySpec(("real_atom", "xyz", "probe"), "eV/Å²"),
}
ENERGY_COLUMNS = {
    "energy": "energy",
    "atom_energy": "atom_ener",
    "force": "force",
    "virial": "virial",
    "hessian": "hessian",
}
MAGNETIC_OUTPUTS = {**ENERGY_OUTPUTS, "force_mag": MAGNETIC_FORCE}
MAGNETIC_COLUMNS = {**ENERGY_COLUMNS, "force_mag": "force_mag"}

TENSOR_READOUTS = {"dipole": ("dipole", (3,)), "polar": ("polarizability", (3, 3))}
TENSOR_OUTPUT_KINDS = frozenset(TENSOR_READOUTS)


class OutputReadout(NamedTuple):
    """Physical fitting variable and public site and frame keys of a readout."""

    field: OutputVariableDef
    atomic: str
    frame: str


def readout_names(name: str, output_kind: str) -> tuple[str, str]:
    """Return node and frame names for one reduced fitting output."""
    if output_kind in TENSOR_OUTPUT_KINDS:
        return output_kind, f"global_{output_kind}"
    return f"atom_{name}", name


def readout_columns(
    kind: str, name: str, shape: list[int] | tuple[int, ...]
) -> tuple[dict[str, str], dict[str, QuantitySpec]]:
    """Declare storage keys and physical axes for a site and frame readout.

    Cartesian axes belong to the tensor task. An invariant property named
    dipole with three channels retains a single integer axis of length three.
    """
    atomic, frame = readout_names(name, kind)
    tensor = kind in TENSOR_OUTPUT_KINDS
    axes = ("xyz",) * len(shape) if tensor else tuple(shape)
    return (
        {atomic: f"atomic_{name}" if tensor else atomic, frame: name},
        {atomic: QuantitySpec(("atom", *axes)), frame: QuantitySpec(axes)},
    )


class _OutputDef(Mapping[str, OutputVariableDef]):
    """Read-only lookup of the fields in declaration order."""

    _fields: dict[str, OutputVariableDef]

    def __getitem__(self, key: str) -> OutputVariableDef:
        return self._fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def __len__(self) -> int:
        return len(self._fields)


class FittingOutputDef(_OutputDef):
    """Node readouts and their supported physical transformations."""

    def __init__(self, var_defs: list[OutputVariableDef]) -> None:
        self._fields = {field.name: field for field in var_defs}
        if len(self._fields) != len(var_defs):
            raise ValueError(
                f"Fitting output names must be unique, got {[f.name for f in var_defs]}."
            )

    def check_output(self, outputs: Mapping[str, Any]) -> None:
        """Validate rectangular fitting outputs before flattening the node axis."""
        for name, field in self.items():
            check_var(outputs[name], field)

    def is_energy(self, scalar: bool = True) -> bool:
        """Return whether the fitting predicts differentiable energy components."""
        energy = self.get("energy")
        return (
            energy is not None
            and energy.reducible
            and energy.r_differentiable
            and (not scalar or energy.shape == [1])
        )

    def readout(self) -> OutputVariableDef | None:
        """Identify the single frame quantity of a standard reduced head."""
        fields = [field for field in self.values() if field.reducible]
        if len(fields) > 1:
            raise ValueError(
                "A standard model supports at most one reducible fitting output. "
                f"Got {[field.name for field in fields]}."
            )
        return fields[0] if fields else None

    def request(
        self,
        request: frozenset[str] | None,
        output_kind: str,
        *,
        do_atomic_virial: bool = False,
        compute_virial: bool = True,
        magnetic: bool = False,
        second_derivatives: bool = False,
    ) -> OutputRequest:
        """Resolve public output names before binding geometry and kernels.

        The caller supplies the active spin and exact curvature inputs.
        In particular a finite-difference objective does not require an
        exact Hessian of the center frame.
        """
        if second_derivatives and not self.is_energy(scalar=False):
            raise ValueError("Coordinate curvature requires differentiable energy")
        field = self.readout()
        if field is None:
            atomic = request is None or any(name in request for name in self)
            return OutputRequest(atomic, False, False, False, False, False, False)

        def needs(category: OutputVariableCategory) -> bool:
            return request is None or _DERIVATIVES[category][0] in request

        atom_name, frame_name = readout_names(field.name, output_kind)
        cell = field.c_differentiable and compute_virial
        site_virial = cell and do_atomic_virial and needs(OutputVariableCategory.DERV_C)
        return OutputRequest(
            atomic=request is None or atom_name in request,
            reduced=request is None or frame_name in request,
            force=field.r_differentiable and needs(OutputVariableCategory.DERV_R),
            virial=cell and (site_virial or needs(OutputVariableCategory.DERV_C_REDU)),
            atom_virial=site_virial,
            magnetic=field.r_differentiable
            and magnetic
            and needs(OutputVariableCategory.DERV_R_MAG),
            second=second_derivatives,
        )

    def copy(self) -> "FittingOutputDef":
        """Return independent fitting variables for model-specific derivatives."""
        return FittingOutputDef([field.copy() for field in self.values()])


def scalar_energy_output_def() -> FittingOutputDef:
    """Define a scalar atomic energy with position and cell derivatives."""
    return FittingOutputDef(
        [
            OutputVariableDef(
                "energy",
                [1],
                reducible=True,
                r_differentiable=True,
                c_differentiable=True,
            )
        ]
    )


def get_reduce_name(name: str) -> str:
    return name + "_redu"


def get_deriv_name(name: str) -> tuple[str, str]:
    return name + "_derv_r", name + "_derv_c"


def get_deriv_name_mag(name: str) -> str:
    return name + "_derv_r_mag"


def get_hessian_name(name: str) -> str:
    return name + "_derv_r_derv_r"


def do_mask(fields: Mapping[str, OutputVariableDef]) -> dict[str, OutputVariableDef]:
    """Declare each validity mask on the sites to which it applies."""
    query = any(field.query for field in fields.values())
    masks = {"mask": OutputVariableDef("mask", [1], query=query)}
    if any(field.magnetic for field in fields.values()):
        masks["mask_mag"] = OutputVariableDef("mask_mag", [1])
    return masks


def check_deriv(var_def: OutputVariableDef) -> bool:
    """Return whether the field is a derivative of a fitting output."""
    return var_def.category in _DERIVATIVES


def _response(
    field: OutputVariableDef, name: str, category: OutputVariableCategory
) -> OutputVariableDef:
    """Append the physical components and assign the response to its sites."""
    _, components = _DERIVATIVES[category]
    return OutputVariableDef(
        name,
        [*field.shape, *components],
        category=category,
        atomic=category
        not in (
            OutputVariableCategory.DERV_C_REDU,
            OutputVariableCategory.DERV_R_DERV_R,
        ),
        reducible=category == OutputVariableCategory.DERV_C,
        magnetic=category == OutputVariableCategory.DERV_R_MAG,
    )


class ModelOutputDef(_OutputDef):
    """Derive the frame quantities and ordered responses of a fitted model.

    Internal names retain the fitted quantity. The public interface of a
    standard head selects one reducible field, with names determined by the
    physical kind of the head. A property can therefore share a name with
    a dipole or polar tensor without adopting its interface.
    """

    def __init__(self, fit_defs: FittingOutputDef) -> None:
        self.def_outp = fit_defs
        self._fields = dict(fit_defs)
        for field in fit_defs.values():
            if not field.reducible:
                continue
            name = field.name
            reduced = get_reduce_name(name)
            self._fields[reduced] = OutputVariableDef(
                reduced,
                field.shape,
                atomic=False,
                category=OutputVariableCategory.REDU,
            )
            if not field.r_differentiable:
                continue
            dr, dc = get_deriv_name(name)
            responses = {dr: OutputVariableCategory.DERV_R}
            if field.magnetic:
                responses[get_deriv_name_mag(name)] = OutputVariableCategory.DERV_R_MAG
            if field.c_differentiable:
                responses[get_reduce_name(dc)] = OutputVariableCategory.DERV_C_REDU
                responses[dc] = OutputVariableCategory.DERV_C
            if field.r_hessian:
                responses[get_hessian_name(name)] = OutputVariableCategory.DERV_R_DERV_R
            for key, category in responses.items():
                self._fields[key] = _response(field, key, category)
        self._fields.update(do_mask(fit_defs))

    def readout(self, output_kind: str) -> OutputReadout | None:
        """Return the reduced fitting variable with its public site and frame keys."""
        field = self.def_outp.readout()
        if field is None:
            return None
        atomic, frame = readout_names(field.name, output_kind)
        return OutputReadout(field, atomic, frame)

    def public_fields(
        self, output_kind: str, *, hessian: bool = False
    ) -> Iterator[tuple[OutputVariableDef, str, int]]:
        """Yield fields in prediction order with public names and fitting axes.

        Zero denotes an unchanged shape. A negative index denotes a fitting
        axis preceding the Cartesian components of a derivative.
        """
        readout = self.readout(output_kind)
        if readout is None:
            for name, direct in self.items():
                yield direct, name, 0
            return
        field, atomic, frame = readout
        yield field, atomic, 0
        yield self[get_reduce_name(field.name)], frame, 0
        if field.magnetic:
            yield self["mask_mag"], "mask_mag", 0
        for definition in self.values():
            if check_deriv(definition):
                target, components = _DERIVATIVES[definition.category]
                yield definition, target, -1 - len(components)
        # A live model can expose curvature for one call without changing
        # the default outputs recorded by the selected head.
        if hessian and not field.r_hessian:
            if not self.def_outp.is_energy(scalar=False):
                raise ValueError("A coordinate Hessian requires differentiable energy")
            category = OutputVariableCategory.DERV_R_DERV_R
            definition = _response(field, get_hessian_name(field.name), category)
            target, components = _DERIVATIVES[category]
            yield definition, target, -1 - len(components)
        yield self["mask"], "mask", 0

    def translated(
        self, output_kind: str, *, hessian: bool = False
    ) -> dict[str, OutputVariableDef]:
        """Describe public fields, optionally including live energy curvature."""
        result: dict[str, OutputVariableDef] = {}
        for field, target, axis in self.public_fields(output_kind, hessian=hessian):
            definition = field.copy()
            if axis:
                definition.squeeze(axis)
            result[target] = definition
        return result


def translate_output(
    output_def: ModelOutputDef,
    model_ret: dict[str, Any],
    output_kind: str,
    *,
    do_atomic_virial: bool = False,
    request: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Expose the requested outputs on the current node layout.

    Parameters
    ----------
    output_def
        Model definitions for the current head.
    model_ret
        Internal outputs with a rectangular or flat node axis.
    output_kind
        Physical model category, independent of user-defined names.
    do_atomic_virial
        Whether to include the site contributions to the virial.
    request
        Public local names, or None for all available outputs.
        Partial results include mask and n_node when available.
        A partial request must name mask_mag to include it.
    """
    result = {}
    hessian = output_kind == "ener" and get_hessian_name("energy") in model_ret
    for field, target, axis in output_def.public_fields(output_kind, hessian=hessian):
        source = field.name
        if request is not None and target not in request and source != "mask":
            continue
        if field.category == OutputVariableCategory.DERV_C and not do_atomic_virial:
            continue
        value = model_ret.get(source)
        if value is None:
            continue
        # The fitting axis precedes one Cartesian axis for first
        # derivatives and two for the Hessian.
        if axis != 0 and value.shape[axis] == 1:
            value = value[(..., 0) + (slice(None),) * (-axis - 1)]
        result[target] = value
    if output_kind == "ener" and "hvp" in model_ret:
        result["hvp"] = model_ret["hvp"]
    if "n_node" in model_ret:
        result["n_node"] = model_ret["n_node"]
    return result
