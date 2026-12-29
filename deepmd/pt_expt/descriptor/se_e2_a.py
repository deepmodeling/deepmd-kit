# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DescrptSeADP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
    SECommon,
)


@BaseDescriptor.register("se_e2_a")
@BaseDescriptor.register("se_a")
@torch_module
class DescrptSeA(SECommon, DescrptSeADP):
    # The native sorted reduction repeats the first padding sentinel.
    _fold_sorted_tail = True

    def _compressed_features(
        self,
        rr: torch.Tensor,
        centers: torch.Tensor,
        info: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nf, nloc = centers.shape
        sec = self.sel_cumsum
        ng = self.neuron[-1]
        moment = rr.new_zeros((nf * nloc, 4, ng))
        for index, table in enumerate(self.compress_data):
            # Portable tables can omit an excluded type pair.
            if table.numel() == 0:
                continue
            if self.type_one_side:
                neighbor = index
                rows = slice(None)
            else:
                neighbor, center = divmod(index, self.ntypes)
                rows = centers.reshape(-1) == center
            block = rr[rows, sec[neighbor] : sec[neighbor + 1], :].contiguous()
            moment[rows] += torch.ops.deepmd.tabulate_fusion_se_a(
                table.contiguous(),
                info[index],
                block[:, :, :1].reshape(-1, 1).contiguous(),
                block,
                ng,
            )[0]

        moment /= self.nnei
        gr = moment.permute(0, 2, 1)
        result = torch.matmul(gr, moment[:, :, : self.axis_neuron])
        return result.view(nf, nloc, ng * self.axis_neuron), gr[:, :, 1:].view(
            nf, nloc, ng, 3
        )
