# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.unimol import DescrptUniMol as DescrptUniMolDP
from deepmd.dpmodel.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.dpmodel.fitting.unimol_pretrain import (
    UniMolPretrainFitting,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
    check_saved_indices,
    has_trainable_parameters,
)
from deepmd.execution.layers.module import (
    matching_weights,
    share_parameters,
)
from deepmd.execution.layers.unimol import (
    GaussianLayer,
    NonLinearHead,
    TransformerEncoderWithPair,
)


class DescrptUniMol(DescriptorModule, DescrptUniMolDP):
    """Uni-Mol v1 backbone with shared PyTorch parameters."""

    _gaussian_cls = GaussianLayer
    _projection_cls = NonLinearHead
    _encoder_cls = TransformerEncoderWithPair
    finetune_constants = ("type_to_token",)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        # Element remapping rebuilds this table, so the source has to agree
        # with the saved vocabulary before any change of type map.
        check_saved_indices(
            state_dict,
            prefix + "type_to_token",
            self.type_to_token,
            "Uni-Mol type map and token vocabulary",
        )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _shared_modules(
        self, base_class: "DescrptUniMol", level: int
    ) -> tuple[torch.nn.Module, torch.nn.Module]:
        if type(self) is not type(base_class):
            raise TypeError("Only Uni-Mol descriptors can share these parameters.")
        if self.vocabulary != base_class.vocabulary:
            raise ValueError("Shared Uni-Mol embeddings require the same token order.")
        if level == 0:
            return self, base_class
        if level == 1:
            return self.embed_tokens, base_class.embed_tokens
        raise NotImplementedError("Uni-Mol supports sharing levels 0 and 1.")

    def validate_sharing(self, source: "DescrptUniMol", level: int) -> None:
        """Check the vocabulary and the selected weight slots."""
        matching_weights(*self._shared_modules(source, level))

    def may_have_unused_parameters(self, fitting: BaseFitting) -> bool:
        # Only the coordinate head reads normalized pair differences. With no
        # attention blocks the pair bias cannot reach the token readout.
        pretrain = isinstance(fitting, UniMolPretrainFitting)
        if pretrain and fitting.pair2coord_proj is not None:
            return False
        return has_trainable_parameters(self.encoder.final_head_layer_norm) or (
            not self.encoder.layers
            and (not pretrain or fitting.dist_head is None)
            and has_trainable_parameters(self.gbf, self.gbf_proj)
        )

    def share_params(
        self,
        base_class: "DescrptUniMol",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share token or backbone weights while preserving task dropout rates."""
        del model_prob, resume
        share_parameters(*self._shared_modules(base_class, shared_level))
