# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.descriptor.se_r import DescrptSeR as DescrptSeRDP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
    SECommon,
)


@BaseDescriptor.register("se_e2_r")
@BaseDescriptor.register("se_r")
@torch_module
class DescrptSeR(SECommon, DescrptSeRDP):
    def _compressed_features(
        self,
        rr: torch.Tensor,
        centers: torch.Tensor,
        info: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, None]:
        nf, nloc = centers.shape
        sec = self.sel_cumsum
        ng = self.neuron[-1]
        embeddings = []
        for index, table in enumerate(self.compress_data):
            values = rr[:, sec[index] : sec[index + 1], 0]
            if table.numel() == 0:
                # Excluded type blocks retain their slots in the mean.
                embeddings.append(rr.new_zeros((*values.shape, ng)))
                continue
            embeddings.append(
                torch.ops.deepmd.tabulate_fusion_se_r(
                    table.contiguous(), info[index], values.contiguous(), ng
                )[0]
            )
        result = torch.cat(embeddings, dim=1).mean(dim=1) * self._rescale
        return result.view(nf, nloc, ng), None
