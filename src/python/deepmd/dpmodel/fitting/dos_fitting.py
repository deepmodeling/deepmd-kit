# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    TYPE_CHECKING,
    ClassVar,
)

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.fitting.general_fitting import (
        GeneralFitting,
    )

from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)


@InvarFitting.register("dos")
class DOSFittingNet(InvarFitting):
    """Predict a density-of-states vector per atom with :class:`InvarFitting`.

    Each vector has ``numb_dos`` energy bins, with an optional ``bias_dos``
    row for each type.
    """

    output_kind: ClassVar[str] = "dos"

    @property
    def bias_dos(self) -> Array:
        """Return the DOS bias in the current element order."""
        return self.bias_atom_e

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        numb_dos: int = 300,
        neuron: list[int] = [120, 120, 120],
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        bias_dos: Array | None = None,
        rcond: float | None = None,
        trainable: bool | list[bool] | None = True,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        mixed_types: bool = False,
        exclude_types: list[int] = [],
        vacuum_ref: bool = False,
        type_map: list[str] | None = None,
        seed: int | list[int] | None = None,
        default_fparam: list | None = None,
        *,
        network_records: dict | None = None,
    ) -> None:
        super().__init__(
            var_name="dos",
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=numb_dos,
            neuron=neuron,
            resnet_dt=resnet_dt,
            bias_atom=bias_dos,
            numb_fparam=numb_fparam,
            numb_aparam=numb_aparam,
            dim_case_embd=dim_case_embd,
            rcond=rcond,
            trainable=trainable,
            activation_function=activation_function,
            precision=precision,
            mixed_types=mixed_types,
            exclude_types=exclude_types,
            vacuum_ref=vacuum_ref,
            type_map=type_map,
            seed=seed,
            default_fparam=default_fparam,
            network_records=network_records,
        )

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [self.dim_out],
                    reducible=True,
                ),
            ]
        )

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 5, 1)
        data["numb_dos"] = data.pop("dim_out")
        data.pop("var_name", None)
        cls._drop_fixed_options(data)
        return super().deserialize(data)

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        return {**super().serialize(), "type": "dos"}
