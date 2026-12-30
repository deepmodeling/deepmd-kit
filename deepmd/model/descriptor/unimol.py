# SPDX-License-Identifier: LGPL-3.0-or-later

from deepmd.dpmodel.descriptor.unimol import DescrptUniMol as DescrptUniMolDP
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)
from deepmd.model.descriptor.unimol_nn import (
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
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share parameters with ``base_class`` for multi-task training.

        Level 0 shares the whole backbone, level 1 only the token embedding.
        There are no environment statistics to merge, so ``model_prob`` and
        ``resume`` play no part.
        """
        del model_prob, resume
        assert self.__class__ == base_class.__class__, (
            "Only descriptors of the same type can share params!"
        )
        if shared_level == 0:
            self.gbf = base_class.gbf
            self.gbf_proj = base_class.gbf_proj
            self.encoder = base_class.encoder
        elif shared_level != 1:
            raise NotImplementedError
        self.embed_tokens = base_class.embed_tokens
