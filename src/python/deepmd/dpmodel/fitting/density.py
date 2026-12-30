# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)
from deepmd.dpmodel.serialization import (
    check_version_compatibility,
)

from .general_fitting import (
    GeneralFitting,
)
from .invar_fitting import (
    InvarFitting,
)


@GeneralFitting.register("density")
class DensityFittingNet(InvarFitting):
    """Fit one scalar density per grid-point descriptor row."""

    output_kind: ClassVar[str] = "density"
    uses_output_statistics = False

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] = [128, 128, 128],
        numb_aparam: int = 0,
        **kwargs: Any,
    ) -> None:
        if numb_aparam:
            raise ValueError("density grid points do not support atomic parameters")
        super().__init__("density", ntypes, dim_descrpt, 1, neuron=neuron, **kwargs)

    def output_def(self) -> FittingOutputDef:
        middle = self._middle_output_def()
        for field in middle:
            field.query = True
        return FittingOutputDef(
            [
                OutputVariableDef(
                    self.var_name,
                    [self.dim_out],
                    reducible=False,
                    query=True,
                    r_differentiable=False,
                    c_differentiable=False,
                ),
                *middle,
            ]
        )

    @classmethod
    def deserialize(cls, data: dict) -> "GeneralFitting":
        data = data.copy()
        check_version_compatibility(data.pop("@version", 1), 5, 1)
        data.pop("var_name")
        data.pop("dim_out")
        return super().deserialize(data)

    def serialize(self) -> dict:
        """Serialize the fitting to dict."""
        return {
            **super().serialize(),
            "type": "density",
        }
