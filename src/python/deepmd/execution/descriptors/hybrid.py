# SPDX-License-Identifier: LGPL-3.0-or-later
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

    finetune_constants = ("_child_cutoffs",)

    def _save_to_state_dict(
        self, destination: dict, prefix: str, keep_vars: bool
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self._child_cutoffs:
            destination[prefix + "_child_cutoffs"] = torch.tensor(
                True, dtype=torch.bool, device="cpu"
            )

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Every bounded hybrid stores one index table per child. A partial
        # weight update without that layout leaves the slot policy intact.
        if self.nlist_cut_idx is not None and all(
            f"{prefix}nlist_cut_idx.{i}" in state_dict
            for i in range(len(self.nlist_cut_idx))
        ):
            self._child_cutoffs = bool(state_dict.pop(prefix + "_child_cutoffs", False))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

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
