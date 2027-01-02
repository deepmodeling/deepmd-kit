# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    ClassVar,
)

from deepmd.dpmodel.fitting.projection.invariant import (
    InvarFitting,
)
from deepmd.dpmodel.fitting.projection.site_outputs import (
    FittingOutputDef,
    OutputVariableDef,
)


class LatentChargeFitting(InvarFitting):
    r"""Per-atom latent charges predicted from the invariant descriptor.

    The network maps the descriptor of an atom, together with the frame
    parameters, atomic parameters and case embedding of the energy fitting it
    accompanies, to ``dim_out`` latent charge channels in units of the
    elementary charge :math:`e`. The charges are an intermediate field of a
    long-range module rather than a model output: the module constrains and
    pairs them, and the potential energy is the only quantity they are
    trained through.

    :meth:`LatentChargeLongRange.from_config` constructs this head with
    ``var_name="latent_charge"`` and the inputs of :class:`InvarFitting`.
    """

    output_kind: ClassVar[str] = "latent_charge"

    def output_def(self) -> FittingOutputDef:
        return FittingOutputDef([OutputVariableDef(self.var_name, [self.dim_out])])

    def serialize(self) -> dict:
        data = super().serialize()
        data["type"] = "latent_charge"
        return data
