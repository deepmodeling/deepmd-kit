# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Iterator,
)
from typing import (
    Any,
    ClassVar,
)

import torch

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

    @property
    def finetune_constants(self) -> tuple[str, ...]:
        """Slot indices follow the target descriptor's ordered quotas."""
        if self.nlist_cut_idx is None:
            return ()
        return tuple(f"nlist_cut_idx.{i}" for i in range(len(self.nlist_cut_idx)))

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Equal table lengths do not imply equal per-species slot assignments.
        for name in self.finetune_constants:
            saved = state_dict.get(prefix + name)
            if saved is None:
                continue
            indices = self.get_buffer(name)
            if (
                not isinstance(saved, torch.Tensor)
                or saved.dtype != indices.dtype
                or not torch.equal(saved, indices.to(saved.device))
            ):
                raise ValueError(
                    f"Checkpoint indices at {prefix + name!r} disagree with the "
                    "hybrid descriptor's neighbor quotas."
                )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _shared_children(
        self, source: "DescrptHybrid", level: int
    ) -> Iterator[tuple[DescriptorModule, DescriptorModule]]:
        """Pair child descriptors at corresponding positions in the hierarchy."""
        if type(self) is not type(source):
            raise TypeError("Only descriptors of the same type can share parameters.")
        if level != 0:
            raise NotImplementedError(
                f"Hybrid descriptors support only shared_level=0, got {level}."
            )
        if len(self.descrpt_list) != len(source.descrpt_list):
            raise ValueError(
                "Shared hybrids require the same number of descriptors, "
                f"got {len(self.descrpt_list)} and {len(source.descrpt_list)}."
            )
        return zip(self.descrpt_list, source.descrpt_list, strict=True)

    def validate_sharing(self, source: "DescrptHybrid", level: int) -> None:
        """Validate each child before sampling any task statistics."""
        for child, base in self._shared_children(source, level):
            validate = getattr(child, "validate_sharing", None)
            if validate is not None:
                validate(base, level)

    def bind_calibration_parameters(self, source: "DescrptHybrid") -> None:
        """Use each shared feature map for the corresponding child's calibration."""
        for child, base in self._shared_children(source, 0):
            child.bind_calibration_parameters(base)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share all child parameters in descriptor order."""
        for child, base in self._shared_children(base_class, shared_level):
            child.share_params(base, shared_level, model_prob=model_prob, resume=resume)
