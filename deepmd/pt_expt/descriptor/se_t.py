# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.descriptor.se_t import DescrptSeT as DescrptSeTDP
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
    SECommon,
)


@BaseDescriptor.register("se_e3")
@BaseDescriptor.register("se_at")
@BaseDescriptor.register("se_a_3be")
@torch_module
class DescrptSeT(SECommon, DescrptSeTDP):
    def _compressed_features(
        self,
        rr: torch.Tensor,
        centers: torch.Tensor,
        info: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, None]:
        nf, nloc = centers.shape
        sec = self.sel_cumsum
        ng = self.neuron[-1]
        result = rr.new_zeros((nf * nloc, ng))
        for index, table in enumerate(self.compress_data):
            ti, tj = index % self.ntypes, index // self.ntypes
            if ti > tj or not self.sel[ti] or not self.sel[tj]:
                continue
            left = rr[:, sec[ti] : sec[ti + 1], 1:]
            right = rr[:, sec[tj] : sec[tj + 1], 1:]
            angles = torch.einsum("ijm,ikm->ijk", left, right).contiguous()
            values = torch.ops.deepmd.tabulate_fusion_se_t(
                table.contiguous(), info[index], angles.view(-1, 1), angles, ng
            )[0]
            result += values * self._pair_scale(ti, tj)
        return result.view(nf, nloc, ng), None
