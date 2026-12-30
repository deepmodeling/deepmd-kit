# SPDX-License-Identifier: LGPL-3.0-or-later
from deepmd.dpmodel.long_range import BaseLongRange as BaseLongRangeDP
from deepmd.dpmodel.long_range import LatentChargeLongRange as LatentChargeLongRangeDP
from deepmd.model.module import (
    Module,
)


class BaseLongRange(Module, BaseLongRangeDP, registry=BaseLongRangeDP):
    """Differentiable long-range contribution to the atomic energy."""

    @classmethod
    def _implementation(cls, definition: type) -> type["BaseLongRange"] | None:
        from .latent_charge import (
            LatentChargeLongRange,
        )

        return LatentChargeLongRange if definition is LatentChargeLongRangeDP else None
