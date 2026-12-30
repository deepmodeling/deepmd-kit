# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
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
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)


def check_property_name(name: str) -> None:
    """Reserve atom validity and frame counts for model metadata."""
    if name in {"mask", "n_node"}:
        raise ValueError(f"property_name {name!r} is reserved for model metadata.")


@InvarFitting.register("property")
class PropertyFittingNet(InvarFitting):
    """Predict a rotationally invariant property with :class:`InvarFitting`.

    Set ``property_name`` to the label file stem, for example ``gap`` for
    ``gap.npy``. Each atom predicts ``task_dim`` components. Set ``intensive=True``
    to average over contributing atoms or ``False`` to sum over them.

    Output statistics set the scale and offset of each component. With
    ``distinguish_types=False``, all elements share one set of statistics.
    """

    output_kind: ClassVar[str] = "property"
    uses_output_scale = True
    full_graph_head: ClassVar[bool] = True

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        task_dim: int = 1,
        neuron: list[int] = [128, 128, 128],
        bias_atom_p: Array | None = None,
        rcond: float | None = None,
        trainable: bool | list[bool] | None = True,
        intensive: bool = False,
        property_name: str = "property",
        resnet_dt: bool = True,
        numb_fparam: int = 0,
        numb_aparam: int = 0,
        dim_case_embd: int = 0,
        activation_function: str = "tanh",
        precision: str = DEFAULT_PRECISION,
        mixed_types: bool = True,
        exclude_types: list[int] = [],
        vacuum_ref: bool = False,
        type_map: list[str] | None = None,
        default_fparam: list | None = None,
        distinguish_types: bool = True,
        seed: int | None = None,
        *,
        network_records: dict | None = None,
    ) -> None:
        check_property_name(property_name)
        self.intensive = intensive
        self.distinguish_types = distinguish_types
        super().__init__(
            var_name=property_name,
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=task_dim,
            neuron=neuron,
            bias_atom=bias_atom_p,
            resnet_dt=resnet_dt,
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

    @property
    def task_dim(self) -> int:
        """Return the output width stored as both task_dim and dim_out in records."""
        return self.dim_out

    def calibrate_output(
        self, value: Array, atype: Array, bias: Array, std: Array
    ) -> Array:
        """Restore the property scale before adding its offset."""
        index = atype if self.distinguish_types else 0
        return value * std[index] + bias[index]

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [self.dim_out],
                    reducible=True,
                    intensive=self.intensive,
                ),
            ]
        )

    @classmethod
    def deserialize(cls, data: dict) -> "PropertyFittingNet":
        data = data.copy()
        check_version_compatibility(data.pop("@version"), 7, 1)
        data.setdefault("distinguish_types", False)
        # The task width takes precedence when a record contains both fields.
        data.pop("dim_out")
        data["property_name"] = data.pop("var_name")
        cls._drop_fixed_options(data)
        return super().deserialize(data)

    def serialize(self) -> dict:
        """Record the task width under both version 7 names."""
        return {
            **super().serialize(),
            "@version": 7,
            "type": "property",
            "task_dim": self.task_dim,
            "intensive": self.intensive,
            "distinguish_types": self.distinguish_types,
        }

    def get_distinguish_types(self) -> bool:
        """Whether to fit each element's statistics independently."""
        return self.distinguish_types
