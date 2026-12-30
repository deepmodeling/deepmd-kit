# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.fitting.invar_fitting import (
    InvarFitting,
)
from deepmd.dpmodel.output_def import (
    FittingOutputDef,
    OutputVariableDef,
)


@InvarFitting.register("population")
class PopulationFitting(InvarFitting):
    """Predict atomic electron counts in alpha and beta spin channels.

    The network learns absolute populations. Element-wise shifts would
    change both the electron counts and the spin of a frame.
    """

    output_kind: ClassVar[str] = "population"
    full_graph_head: ClassVar[bool] = True
    uses_output_statistics = False

    def __init__(
        self,
        ntypes: int,
        dim_descrpt: int,
        neuron: list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            var_name="population",
            ntypes=ntypes,
            dim_descrpt=dim_descrpt,
            dim_out=2,
            neuron=[128, 128, 128] if neuron is None else neuron,
            **kwargs,
        )

    def output_def(self) -> FittingOutputDef:
        """Keep both populations on the atomic axis."""
        return FittingOutputDef(
            [
                OutputVariableDef(self.var_name, [self.dim_out]),
                *self._middle_output_def(),
            ]
        )

    def serialize(self) -> dict:
        """Serialize the fitting with its fixed output signature."""
        data = super().serialize()
        data["type"] = "population"
        data.pop("var_name")
        data.pop("dim_out")
        return data
