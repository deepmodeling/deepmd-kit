# SPDX-License-Identifier: LGPL-3.0-or-later

import torch

from deepmd.dpmodel.descriptor.dpa3 import DescrptDPA3 as DescrptDPA3DP
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.execution.neighbor.selection import (
    UpdateSel,
)
from deepmd.model.descriptor.base_descriptor import (
    DescriptorModule,
)
from deepmd.model.descriptor.repflows import (
    DescrptBlockRepflows,
)
from deepmd.model.nn.type_embed import (
    TypeEmbedNet,
)


class DescrptDPA3(DescriptorModule, DescrptDPA3DP):
    _repflows_cls = DescrptBlockRepflows
    _type_embedding_cls = TypeEmbedNet
    _update_sel_cls = UpdateSel

    @torch.autocast("cuda", enabled=False)
    def _charge_spin_embedding(self, charge_spin: torch.Tensor) -> torch.Tensor:
        """Keep electronic conditioning in the descriptor precision."""
        return super()._charge_spin_embedding(charge_spin)

    def share_params(
        self,
        base_class: "DescrptDPA3",
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share parameters with base_class for multi-task training.

        Level 0: share type_embedding and repflows.
        Level 1: share type_embedding only.
        """
        assert self.__class__ == base_class.__class__, (
            "Only descriptors of the same type can share params!"
        )
        if shared_level not in (0, 1):
            raise NotImplementedError
        self.type_embedding = base_class.type_embedding
        if shared_level == 1:
            return

        if not resume:
            merge_env_stat(base_class.repflows, self.repflows, model_prob)
        self.repflows = base_class.repflows
        if self.add_chg_spin_ebd and base_class.add_chg_spin_ebd:
            self.chg_embedding = base_class.chg_embedding
            self.spin_embedding = base_class.spin_embedding
            self.mix_cs_mlp = base_class.mix_cs_mlp
