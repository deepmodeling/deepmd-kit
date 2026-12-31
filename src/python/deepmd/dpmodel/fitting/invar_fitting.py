# SPDX-License-Identifier: LGPL-3.0-or-later
from numbers import (
    Integral,
)
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    cast_precision,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .general_fitting import (
    GeneralFitting,
)


def valid_output_width(width: object) -> bool:
    """Readout components occupy a nonempty output axis."""
    return isinstance(width, Integral) and not isinstance(width, bool) and width > 0


@GeneralFitting.register("invar")
class InvarFitting(GeneralFitting):
    r"""Predict energy or other rotationally invariant quantities.

    The descriptor width, hidden layers and optional conditioning inputs
    follow :class:`GeneralFitting`. Each atom predicts ``dim_out`` components
    under ``var_name``, with an optional ``bias_atom`` row per type.

    A prescribed ``atom_ener`` enables subtraction at the zero descriptor
    for the corresponding network. In a mixed-type fitting all elements
    share this reference. The descriptor should set ``set_davg_zero``.
    Alternatively, ``vacuum_ref`` subtracts the network prediction for an
    isolated atom of the same type under the same conditions.
    """

    output_kind: ClassVar[str] = "ener"

    def __init__(
        self,
        var_name: str,
        ntypes: int,
        dim_descrpt: int,
        dim_out: int,
        neuron: list[int] = [120, 120, 120],
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        bias_atom: Array | None = None,
        rcond: float | None = None,
        tot_ener_zero: bool = False,
        trainable: bool | list[bool] | None = None,
        atom_ener: list[float | None] | None = None,
        vacuum_ref: bool = False,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        layer_name: list[str | None] | None = None,
        use_aparam_as_mask: bool = False,
        spin: Any = None,
        mixed_types: bool = True,
        exclude_types: list[int] = [],
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list[float] | None = None,
        moe: dict[str, Any] | None = None,
        *,
        network_records: dict | None = None,
        bias_out: bool = True,
    ) -> None:
        if not valid_output_width(dim_out):
            raise ValueError(
                f"{var_name} output width must be a positive integer, got {dim_out!r}."
            )
        self.dim_out = dim_out
        self.atom_ener = None if atom_ener is None else list(atom_ener)
        prescribed = [value is not None for value in atom_ener or ()]
        references = None
        if any(prescribed):
            if vacuum_ref:
                raise ValueError(
                    "atom_ener and vacuum_ref are exclusive; vacuum_ref references "
                    "every atom to the isolated atom of its type by itself"
                )
            # A shared network uses one reference. Historical short lists
            # also subtract the zero-descriptor value for omitted networks.
            references = (
                [True]
                if mixed_types
                else prescribed[:ntypes] + [True] * (ntypes - len(prescribed))
            )
        super().__init__(
            var_name=var_name,
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            neuron=neuron,
            resnet_dt=resnet_dt,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            rcond=rcond,
            bias_atom_e=bias_atom,
            tot_ener_zero=tot_ener_zero,
            trainable=trainable,
            activation_function=activation_function,
            precision=precision,
            layer_name=layer_name,
            use_aparam_as_mask=use_aparam_as_mask,
            spin=spin,
            mixed_types=mixed_types,
            exclude_types=exclude_types,
            remove_vaccum_contribution=references,
            vacuum_ref=vacuum_ref,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
            network_records=network_records,
            bias_out=bias_out,
            moe=moe,
        )

    def serialize(self) -> dict:
        data = super().serialize()
        data["type"] = "invar"
        data["dim_out"] = self.dim_out
        data["atom_ener"] = self.atom_ener
        # A subset can omit every prescribed element while the shared
        # network still subtracts its output at the zero descriptor.
        if self.remove_vaccum_contribution is not None and not any(
            value is not None for value in self.atom_ener or ()
        ):
            data["@version"] = 6
            data["remove_vaccum_contribution"] = self.remove_vaccum_contribution
        return data

    @staticmethod
    def _drop_fixed_options(data: dict) -> None:
        """Discard options ignored by the DOS and property record formats."""
        for name in (
            "tot_ener_zero",
            "layer_name",
            "spin",
            "use_aparam_as_mask",
            "atom_ener",
        ):
            data.pop(name, None)

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        version = data.pop("@version", 1)
        check_version_compatibility(version, 6, 1)
        references = data.pop("remove_vaccum_contribution") if version == 6 else None
        obj = super().deserialize(data)
        if version == 6:
            if not obj.mixed_types or obj.vacuum_ref or references != [True]:
                raise ValueError(
                    "A shared zero descriptor reference requires a mixed-type "
                    "fitting with vacuum_ref disabled and reference mask [True]."
                )
            obj.remove_vaccum_contribution = references
        return obj

    def _net_out_dim(self) -> int:
        """Return the network width before projection."""
        return self.dim_out

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [self.dim_out],
                    reducible=True,
                    r_differentiable=True,
                    c_differentiable=True,
                ),
            ]
        )

    @cast_precision
    def call(
        self,
        descriptor: Array,
        atype: Array,
        gr: Array | None = None,
        g2: Array | None = None,
        h2: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        vacuum_descriptor: Array | None = None,
        return_middle_output: bool = False,
        condition: Any = None,
    ) -> dict[str, Array]:
        """Read invariant features with shape (nf, nloc, dim_descrpt).

        The reference descriptor has shape (ntypes, dim_descrpt) for a shared
        table or (nf, nloc, dim_descrpt) for atom-specific references.
        Expert weights may depend on the frame through ``condition``.
        Rotation and pair features do not enter this readout.
        """
        return self._call_common(
            descriptor,
            atype,
            fparam,
            aparam,
            vacuum_descriptor=vacuum_descriptor,
            return_middle_output=return_middle_output,
            condition=condition,
        )
