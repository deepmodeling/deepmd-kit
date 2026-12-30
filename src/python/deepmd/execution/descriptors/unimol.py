# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.descriptor.unimol import DescrptUniMol as DescrptUniMolDP
from deepmd.execution.bindings.state import (
    share_parameters,
)
from deepmd.execution.descriptors.base_descriptor import (
    DescriptorModule,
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

    def share_params(
        self,
        base_class: "DescrptUniMol",
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share token or backbone weights while preserving task dropout rates."""
        del model_prob, resume
        if type(self) is not type(base_class):
            raise TypeError("Only Uni-Mol descriptors can share these parameters.")
        if self.vocabulary != base_class.vocabulary:
            raise ValueError("Shared Uni-Mol embeddings require the same token order.")
        if shared_level == 0:
            share_parameters(self, base_class)
        elif shared_level == 1:
            share_parameters(self.embed_tokens, base_class.embed_tokens)
        else:
            raise NotImplementedError("Uni-Mol supports sharing levels 0 and 1.")
