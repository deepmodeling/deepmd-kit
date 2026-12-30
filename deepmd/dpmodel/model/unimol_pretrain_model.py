# SPDX-License-Identifier: LGPL-3.0-or-later
"""Model wrapper for Uni-Mol v1 self-supervised pretraining."""

import array_api_compat

from deepmd.dpmodel.array_api import (
    Array,
)
from deepmd.dpmodel.atomic_model import (
    DPUniMolAtomicModel,
)
from deepmd.dpmodel.model.base_model import (
    BaseModel,
)

from .dp_model import (
    DPModel,
    DPModelCommon,
)


def _reject_periodic(box: Array | None) -> None:
    """Refuse a periodic cell, with an explanation rather than an allocation."""
    if box is None:
        return
    xp = array_api_compat.array_namespace(box)
    if bool(xp.any(box != 0)):
        raise ValueError(
            "the unimol descriptor is molecular and does not support periodic "
            "boundaries; pass box=None"
        )


@BaseModel.register("unimol_pretrain")
class UniMolPretrainModel(DPModel):
    r"""Uni-Mol v1 molecular pretraining.

    Predicts the element of every corrupted atom, denoises the coordinates and
    predicts the clean pairwise distances, and reports the two norm
    regularisers of the backbone. Nothing here reduces to a frame total and
    nothing is differentiated with respect to the coordinates: this is
    representation learning, not a potential energy surface.
    """

    output_kind = "unimol_pretrain"
    atomic_model_cls = DPUniMolAtomicModel

    def call(
        self,
        coord: Array,
        atype: Array,
        box: Array | None = None,
        fparam: Array | None = None,
        aparam: Array | None = None,
        do_atomic_virial: bool = False,
        charge_spin: Array | None = None,
        *,
        request: frozenset[str] | None = None,
    ) -> dict[str, Array]:
        """Evaluate the pretraining heads on a frame.

        Raises
        ------
        ValueError
            If a periodic cell is supplied. Uni-Mol is molecular: it has no
            cut-off, so a cell would ask the neighbour-list builder for an
            astronomical number of images before any other check could fire.
        """
        _reject_periodic(box)
        return DPModelCommon.call(
            self,
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            do_atomic_virial=do_atomic_virial,
            charge_spin=charge_spin,
            request=request,
        )
