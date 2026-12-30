# SPDX-License-Identifier: LGPL-3.0-or-later
import functools
import math
from enum import (
    IntEnum,
)
from typing import (
    Any,
)

# Derivatives on periodic images are folded back onto their local owners.
EXTENDED_OUTPUT_NAMES = {
    "force": "extended_force",
    "force_mag": "extended_force_mag",
    "atom_virial": "extended_virial",
    "mask_mag": "extended_mask_mag",
}


def check_shape(
    shape: list[int],
    def_shape: list[int],
) -> None:
    """Check if the shape satisfies the defined shape."""
    assert len(shape) == len(def_shape)
    if def_shape[-1] == -1:
        if list(shape[:-1]) != def_shape[:-1]:
            raise ValueError(f"{shape[:-1]} shape not matching def {def_shape[:-1]}")
    else:
        if list(shape) != def_shape:
            raise ValueError(f"{shape} shape not matching def {def_shape}")


def check_var(var: Any, var_def: Any) -> None:
    if var_def.atomic:
        # var.shape == [nf, nloc, *var_def.shape]
        if len(var.shape) != len(var_def.shape) + 2:
            raise ValueError(f"{var.shape[2:]} length not matching def {var_def.shape}")
        check_shape(list(var.shape[2:]), var_def.shape)
    else:
        # var.shape == [nf, *var_def.shape]
        if len(var.shape) != len(var_def.shape) + 1:
            raise ValueError(f"{var.shape[1:]} length not matching def {var_def.shape}")
        check_shape(list(var.shape[1:]), var_def.shape)


def model_check_output(cls: type) -> type:
    """Validate a native model's outputs against its construction-time definition."""
    init = cls.__init__
    call = cls.__call__

    @functools.wraps(init)
    def initialize(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self.md = self.output_def()

    @functools.wraps(call)
    def checked_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        outputs = call(self, *args, **kwargs)
        for name in self.md.keys_outp():
            field = self.md[name]
            check_var(outputs[name], field)
            if field.reducible:
                reduced = get_reduce_name(name)
                check_var(outputs[reduced], self.md[reduced])
            if field.r_differentiable:
                dr, dc = get_deriv_name(name)
                check_var(outputs[dr], self.md[dr])
                if field.c_differentiable:
                    check_var(outputs[dc], self.md[dc])
        return outputs

    cls.__init__ = initialize
    cls.__call__ = checked_call
    return cls


def fitting_check_output(cls: type) -> type:
    """Validate the current native fitting outputs, including optional activations."""
    call = cls.__call__

    @functools.wraps(call)
    def checked_call(self: Any, *args: Any, **kwargs: Any) -> Any:
        outputs = call(self, *args, **kwargs)
        definition = self.output_def()
        for name in definition.keys():
            check_var(outputs[name], definition[name])
        return outputs

    cls.__call__ = checked_call
    return cls


class OutputVariableOperation(IntEnum):
    """Defines the operation of the output variable."""

    _NONE = 0
    """No operation."""
    REDU = 1
    """Reduce the output variable."""
    DERV_R = 2
    """Derivative w.r.t. coordinates."""
    DERV_C = 4
    """Derivative w.r.t. cell."""
    _SEC_DERV_R = 8
    """Second derivative w.r.t. coordinates."""
    MAG = 16
    """Magnetic output."""


class OutputVariableCategory(IntEnum):
    """Defines the category of the output variable."""

    OUT = OutputVariableOperation._NONE
    """Output variable. (e.g. atom energy)"""
    REDU = OutputVariableOperation.REDU
    """Reduced output variable. (e.g. system energy)"""
    DERV_R = OutputVariableOperation.DERV_R
    """Negative derivative w.r.t. coordinates. (e.g. force)"""
    DERV_C = OutputVariableOperation.DERV_C
    """Atomic component of the virial, see PRB 104, 224202 (2021)  """
    DERV_C_REDU = OutputVariableOperation.DERV_C | OutputVariableOperation.REDU
    """Virial, the transposed negative gradient with cell tensor times cell tensor, see eq 40 JCP 159, 054801 (2023). """
    DERV_R_DERV_R = OutputVariableOperation.DERV_R | OutputVariableOperation._SEC_DERV_R
    """Hession matrix, the second derivative w.r.t. coordinates."""
    DERV_R_MAG = OutputVariableOperation.DERV_R | OutputVariableOperation.MAG
    """Magnetic part of negative derivative w.r.t. coordinates. (e.g. magnetic force)"""
    DERV_C_MAG = OutputVariableOperation.DERV_C | OutputVariableOperation.MAG
    """Magnetic part of atomic component of the virial."""


class OutputVariableDef:
    """Defines the shape and other properties of the one output variable.

    It is assume that the fitting network output variables for each
    local atom. This class defines one output variable, including its
    name, shape, reducibility and differentiability.

    Parameters
    ----------
    name
          Name of the output variable. Notice that the xxxx_redu,
          xxxx_derv_c, xxxx_derv_r are reserved names that should
          not be used to define variables.
    shape
          The shape of the variable. e.g. energy should be [1],
          dipole should be [3], polarizabilty should be [3,3].
    reducible
          If the variable is reduced.
    r_differentiable
          If the variable is differentiated with respect to coordinates
          of atoms. Only reducible variable are differentiable.
          Negative derivative w.r.t. coordinates will be calculated. (e.g. force)
    c_differentiable
          If the variable is differentiated with respect to the
          cell tensor (pbc case). Only reducible variable
          are differentiable.
          Virial, the transposed negative gradient with cell tensor times
          cell tensor, will be calculated, see eq 40 JCP 159, 054801 (2023).
    atomic : bool
          If the variable is defined for each atom.
    category : int
          The category of the output variable.
    r_hessian : bool
          If hessian is required
    magnetic : bool
          If the derivatives of variable have magnetic parts.
    intensive : bool
          It indicates whether the fitting property is intensive or extensive.
    query : bool
          Each output row belongs to a query point in the frame. The graph
          stores query rows as nodes alongside the physical atoms.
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
        self.output_size = math.prod(self.shape)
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
        self.category = category
        self.r_hessian = r_hessian
        self.magnetic = magnetic
        self.intensive = intensive
        if self.r_hessian:
            if not self.reducible:
                raise ValueError("only reducible variable can calculate hessian")
            if not self.r_differentiable:
                raise ValueError("only r_differentiable variable can calculate hessian")

    @property
    def size(self) -> int:
        return self.output_size

    def is_query_output(self) -> bool:
        """Whether the public node axis enumerates query points."""
        return self.query

    def is_node_output(self) -> bool:
        """Whether one node index selects a complete output value.

        A Cartesian Hessian has two atom indices and is assembled per frame.
        """
        return (
            self.atomic and self.category != OutputVariableCategory.DERV_R_DERV_R.value
        )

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
        # squeeze the shape on given dimension
        if -len(self.shape) <= dim < len(self.shape) and self.shape[dim] == 1:
            self.shape.pop(dim)


class FittingOutputDef:
    """Defines the shapes and other properties of the fitting network outputs.

    It is assume that the fitting network output variables for each
    local atom. This class defines all the outputs.

    Parameters
    ----------
    var_defs
          List of output variable definitions.

    """

    def __init__(
        self,
        var_defs: list[OutputVariableDef],
    ) -> None:
        self.var_defs = {vv.name: vv for vv in var_defs}

    def __getitem__(
        self,
        key: str,
    ) -> OutputVariableDef:
        return self.var_defs[key]

    def get_data(self) -> dict[str, OutputVariableDef]:
        return self.var_defs

    def is_energy(self, scalar: bool = True) -> bool:
        """Return whether the fitting predicts differentiable energy components."""
        energy = self.var_defs.get("energy")
        return (
            energy is not None
            and energy.r_differentiable
            and (not scalar or energy.shape == [1])
        )

    def copy(self) -> "FittingOutputDef":
        """Return independent fitting variables for model-specific derivatives."""
        return FittingOutputDef([field.copy() for field in self.var_defs.values()])

    def keys(self):  # noqa: ANN201
        return self.var_defs.keys()


class ModelOutputDef:
    """Defines the shapes and other properties of the model outputs.

    The model reduce and differentiate fitting outputs if applicable.
    If a variable is named by foo, then the reduced variable is called
    foo_redu, the derivative w.r.t. coordinates is called foo_derv_r
    and the derivative w.r.t. cell is called foo_derv_c.

    Parameters
    ----------
    fit_defs
          Definition for the fitting net output

    """

    def __init__(
        self,
        fit_defs: FittingOutputDef,
    ) -> None:
        self.def_outp = fit_defs
        self.def_redu = do_reduce(self.def_outp.get_data())
        self.def_derv_r, self.def_derv_c = do_derivative(self.def_outp.get_data())
        self.def_hess_r, _ = do_derivative(self.def_derv_r)
        self.def_derv_c_redu = do_reduce(self.def_derv_c)
        self.def_mask = do_mask(self.def_outp.get_data())
        self.var_defs: dict[str, OutputVariableDef] = {}
        for ii in [
            self.def_outp.get_data(),
            self.def_redu,
            self.def_derv_c,
            self.def_derv_r,
            self.def_derv_c_redu,
            self.def_hess_r,
            self.def_mask,
        ]:
            self.var_defs.update(ii)

    def __getitem__(
        self,
        key: str,
    ) -> OutputVariableDef:
        return self.var_defs[key]

    def get_data(
        self,
    ) -> dict[str, OutputVariableDef]:
        return self.var_defs

    def public_keys(self, output_kind: str) -> dict[str, tuple[str, int | None]]:
        """Map internal fields to public names and scalar fitting axes.

        A standard head reduces one fitted quantity. Auxiliary outputs such
        as the validity mask or a hidden representation have no reduction.
        Dipole and polar tensor interfaces name the frame quantity with a
        global prefix. A property may share their names without adopting
        the tensor interface. The axis is zero for unchanged shapes and
        negative for a fitting dimension preceding Cartesian components.
        A request with no independent tensor has no axis.
        """
        if not self.def_redu:
            return {name: (name, 0) for name in self.var_defs}
        fields: list[str] = []
        for v in self.def_outp.get_data().values():
            if v.reducible:
                fields.append(v.name)
        if len(fields) != 1:
            raise ValueError("A standard model must reduce exactly one fitted output")
        field = self.def_outp[fields[0]]
        name = field.name
        if output_kind in ("dipole", "polar"):
            atomic, frame = output_kind, f"global_{output_kind}"
        else:
            atomic, frame = f"atom_{name}", name
        keys: dict[str, tuple[str, int | None]] = {
            name: (atomic, 0),
            get_reduce_name(name): (frame, 0),
        }
        if field.magnetic:
            keys["mask_mag"] = ("mask_mag", 0)
        if field.r_differentiable:
            dr, dc = get_deriv_name(name)
            keys[dr] = ("force", -2)
            if field.magnetic:
                dr_mag, dc_mag = get_deriv_name_mag(name)
                keys[dr_mag] = ("force_mag", -2)
                if field.c_differentiable:
                    # Spin models have one physical cell response. Inference
                    # recognizes separate magnetic requests as missing values.
                    keys[get_reduce_name(dc_mag)] = ("virial_mag", None)
                    keys[dc_mag] = ("atom_virial_mag", None)
            if field.c_differentiable:
                keys[get_reduce_name(dc)] = ("virial", -2)
                keys[dc] = ("atom_virial", -2)
            # An explicit Hessian request can differentiate a live model
            # without changing the default outputs of that model.
            keys[get_hessian_name(name)] = ("hessian", -3)
        keys["mask"] = ("mask", 0)
        return keys

    def translated(self, output_kind: str) -> dict[str, OutputVariableDef]:
        """Describe the public outputs, retaining their internal source names.

        A Cartesian Hessian retains its per-atom-pair component shape.
        """
        keys = self.public_keys(output_kind)
        result: dict[str, OutputVariableDef] = {}
        for source, (target, axis) in keys.items():
            if axis is None or source not in self.var_defs:
                continue
            definition = self.var_defs[source].copy()
            if axis != 0 and source not in self.def_hess_r:
                definition.squeeze(axis)
            result[target] = definition
        return result

    def keys(self):  # noqa: ANN201
        return self.var_defs.keys()

    def keys_outp(self):  # noqa: ANN201
        return self.def_outp.keys()

    def keys_redu(self):  # noqa: ANN201
        return self.def_redu.keys()

    def keys_derv_r(self):  # noqa: ANN201
        return self.def_derv_r.keys()

    def keys_hess_r(self):  # noqa: ANN201
        return self.def_hess_r.keys()

    def keys_derv_c(self):  # noqa: ANN201
        return self.def_derv_c.keys()

    def keys_derv_c_redu(self):  # noqa: ANN201
        return self.def_derv_c_redu.keys()


def get_reduce_name(name: str) -> str:
    return name + "_redu"


def get_deriv_name(name: str) -> tuple[str, str]:
    return name + "_derv_r", name + "_derv_c"


def get_deriv_name_mag(name: str) -> tuple[str, str]:
    return name + "_derv_r_mag", name + "_derv_c_mag"


def get_hessian_name(name: str) -> str:
    return name + "_derv_r_derv_r"


def translate_output(
    output_def: ModelOutputDef,
    model_ret: dict[str, Any],
    output_kind: str,
    *,
    local: bool = True,
    do_atomic_virial: bool = False,
    mask_mag: Any | None = None,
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
    local
        Whether derivatives already refer to local atoms.
    do_atomic_virial
        Whether to include the site contributions to the virial.
    mask_mag
        Native-spin activity mask on local atoms. A virtual-spin lower
        instead reports its mask on the extended axis in model_ret.
        Energy-only native spin exposes unavailable derivatives as None.
    request
        Public local names, or None for all available outputs.
        Node counts and validity masks accompany partial results.
    """
    result = {}
    for source, (target, axis) in output_def.public_keys(output_kind).items():
        if request is not None and target not in request and source != "mask":
            continue
        if axis is None:
            continue
        if axis == -2 and target == "atom_virial" and not do_atomic_virial:
            continue
        if not local:
            if axis == -3:
                continue
            if axis != 0 or (source == "mask_mag" and mask_mag is None):
                target = EXTENDED_OUTPUT_NAMES.get(target, target)
        value = model_ret.get(source)
        if source == "mask_mag" and mask_mag is not None:
            value = mask_mag
        if value is None:
            if mask_mag is not None and axis == -2:
                result[target] = None
            continue
        # The fitting axis precedes one Cartesian axis for first
        # derivatives and two for the Hessian.
        if axis != 0 and value.shape[axis] == 1:
            value = value[(..., 0) + (slice(None),) * (-axis - 1)]
        result[target] = value
    if "n_node" in model_ret:
        result["n_node"] = model_ret["n_node"]
    return result


def apply_operation(var_def: OutputVariableDef, op: OutputVariableOperation) -> int:
    """Apply an operation to the category of a variable definition.

    Parameters
    ----------
    var_def : OutputVariableDef
        The variable definition.
    op : OutputVariableOperation
        The operation to be applied.

    Returns
    -------
    int
        The new category of the variable definition.

    Raises
    ------
    ValueError
        If the operation has been applied to the variable definition,
        and exceed the maximum limitation.
    """
    if op == OutputVariableOperation.REDU or op == OutputVariableOperation.DERV_C:
        if check_operation_applied(var_def, op):
            raise ValueError(f"operation {op} has been applied")
    elif op == OutputVariableOperation.DERV_R:
        if check_operation_applied(var_def, OutputVariableOperation.DERV_R):
            op = OutputVariableOperation._SEC_DERV_R
            if check_operation_applied(var_def, OutputVariableOperation._SEC_DERV_R):
                raise ValueError(f"operation {op} has been applied twice")
    else:
        raise ValueError(f"operation {op} not supported")
    return var_def.category | op.value


def check_operation_applied(
    var_def: OutputVariableDef, op: OutputVariableOperation
) -> bool:
    """Check if a operation has been applied to a variable definition.

    Parameters
    ----------
    var_def : OutputVariableDef
        The variable definition.
    op : OutputVariableOperation
        The operation to be checked.

    Returns
    -------
    bool
        True if the operation has been applied, False otherwise.
    """
    return var_def.category & op.value == op.value


def check_deriv(var_def: OutputVariableDef) -> bool:
    """Check if a variable is obtained by derivative."""
    deriv = (
        check_operation_applied(var_def, OutputVariableOperation.DERV_R)
        or check_operation_applied(var_def, OutputVariableOperation._SEC_DERV_R)
        or check_operation_applied(var_def, OutputVariableOperation.DERV_C)
    )
    return deriv


def do_reduce(
    def_outp_data: dict[str, OutputVariableDef],
) -> dict[str, OutputVariableDef]:
    def_redu: dict[str, OutputVariableDef] = {}
    for kk, vv in def_outp_data.items():
        if vv.reducible:
            rk = get_reduce_name(kk)
            def_redu[rk] = OutputVariableDef(
                rk,
                vv.shape,
                reducible=False,
                r_differentiable=False,
                c_differentiable=False,
                atomic=False,
                category=apply_operation(vv, OutputVariableOperation.REDU),
            )
    return def_redu


def do_mask(
    def_outp_data: dict[str, OutputVariableDef],
) -> dict[str, OutputVariableDef]:
    def_mask: dict[str, OutputVariableDef] = {}
    # for deep eval when has atomic mask
    def_mask["mask"] = OutputVariableDef(
        name="mask",
        query=any(field.query for field in def_outp_data.values()),
        shape=[1],
        reducible=False,
        r_differentiable=False,
        c_differentiable=False,
    )
    for kk, vv in def_outp_data.items():
        if vv.magnetic:
            # for deep eval when has atomic mask for magnetic atoms
            def_mask["mask_mag"] = OutputVariableDef(
                name="mask_mag",
                shape=[1],
                reducible=False,
                r_differentiable=False,
                c_differentiable=False,
            )
    return def_mask


def do_derivative(
    def_outp_data: dict[str, OutputVariableDef],
) -> tuple[dict[str, OutputVariableDef], dict[str, OutputVariableDef]]:
    def_derv_r: dict[str, OutputVariableDef] = {}
    def_derv_c: dict[str, OutputVariableDef] = {}
    for kk, vv in def_outp_data.items():
        rkr, rkc = get_deriv_name(kk)
        rkrm, rkcm = get_deriv_name_mag(kk)
        if vv.r_differentiable:
            def_derv_r[rkr] = OutputVariableDef(
                rkr,
                vv.shape + [3],  # noqa: RUF005
                reducible=False,
                r_differentiable=(
                    vv.r_hessian and vv.category == OutputVariableCategory.OUT.value
                ),
                c_differentiable=False,
                atomic=True,
                category=apply_operation(vv, OutputVariableOperation.DERV_R),
            )
            if vv.magnetic:
                def_derv_r[rkrm] = OutputVariableDef(
                    rkrm,
                    vv.shape + [3],  # noqa: RUF005
                    reducible=False,
                    r_differentiable=(
                        vv.r_hessian and vv.category == OutputVariableCategory.OUT.value
                    ),
                    c_differentiable=False,
                    atomic=True,
                    category=apply_operation(vv, OutputVariableOperation.DERV_R),
                    magnetic=True,
                )

        if vv.c_differentiable:
            assert vv.r_differentiable
            def_derv_c[rkc] = OutputVariableDef(
                rkc,
                vv.shape + [9],  # noqa: RUF005
                reducible=True,
                r_differentiable=False,
                c_differentiable=False,
                atomic=True,
                category=apply_operation(vv, OutputVariableOperation.DERV_C),
            )
            if vv.magnetic:
                def_derv_c[rkcm] = OutputVariableDef(
                    rkcm,
                    vv.shape + [9],  # noqa: RUF005
                    reducible=True,
                    r_differentiable=False,
                    c_differentiable=False,
                    atomic=True,
                    category=apply_operation(vv, OutputVariableOperation.DERV_C),
                    magnetic=True,
                )
    return def_derv_r, def_derv_c
