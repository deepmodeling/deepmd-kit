# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)

from deepmd.dpmodel.atomic_model.linear_atomic_model import (
    LinearEnergyAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
)


@BaseModel.register("linear_ener")
@BaseModel.register("linear")
class LinearEnergyModel(DPModel):
    r"""Energy model over a linear combination of atomic models.

    The atomic energy is the weighted sum of the children's atomic
    energies; on the NeighborGraph route every child consumes the same
    graph, so the summed energy differentiates through one shared edge
    backward. Used e.g. for analytical bridging compositions
    (learned model + :class:`~deepmd.dpmodel.atomic_model.inner_potential.InnerPotentialAtomicModel`).
    """

    output_kind = "ener"
    atomic_model_cls = LinearEnergyAtomicModel

    def compute_fitting_input_stats(
        self, sampled_func: Callable[[], list[dict]]
    ) -> None:
        """Recompute the input statistics of every learned sub-model's fitting net."""
        self.atomic_model.compute_fitting_input_stats(sampled_func)
