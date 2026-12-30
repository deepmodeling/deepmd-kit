# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
    ClassVar,
)

from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DescrptHybridDP
from deepmd.execution.descriptors.base_descriptor import (
    BaseDescriptor,
    DescriptorModule,
)
from deepmd.execution.runtime.precision import (
    descriptor_amp_context,
)


class DescrptHybrid(DescriptorModule, DescrptHybridDP):
    """Select the precision of each child independently."""

    _descriptor_base = BaseDescriptor
    manages_amp: ClassVar[bool] = True
    _descriptor_amp_context = staticmethod(descriptor_amp_context)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share all child parameters in descriptor order."""
        if type(self) is not type(base_class):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if shared_level != 0:
            raise NotImplementedError(
                f"Hybrid descriptors support only shared_level=0, got {shared_level}."
            )
        for child, base in zip(self.descrpt_list, base_class.descrpt_list, strict=True):
            child.share_params(base, shared_level, model_prob=model_prob, resume=resume)
