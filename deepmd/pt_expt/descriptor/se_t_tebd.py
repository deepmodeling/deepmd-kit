# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.common import (
    cast_precision,
)
from deepmd.dpmodel.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdDP
from deepmd.dpmodel.nn.type_embed import (
    remap_atype_to_padding,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.pt_expt.common import (
    register_buffer_replacing_slot,
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
    TabulatedSE,
)
from deepmd.pt_expt.kernels.tabulate_ops import (
    host_table_info,
)


@BaseDescriptor.register("se_e3_tebd")
@torch_module
class DescrptSeTTebd(TabulatedSE, DescrptSeTTebdDP):
    def share_params(
        self,
        base_class: "DescrptSeTTebd",
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share parameters with base_class for multi-task training.

        Level 0: share type_embedding and se_ttebd.
        Level 1: share type_embedding only.
        """
        assert self.__class__ == base_class.__class__, (
            "Only descriptors of the same type can share params!"
        )
        if shared_level == 0:
            self._modules["type_embedding"] = base_class._modules["type_embedding"]
            if not resume:
                merge_env_stat(base_class.se_ttebd, self.se_ttebd, model_prob)
            self._modules["se_ttebd"] = base_class._modules["se_ttebd"]
        elif shared_level == 1:
            self._modules["type_embedding"] = base_class._modules["type_embedding"]
        else:
            raise NotImplementedError

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Enable compression for the SE_T_TEBD descriptor.

        Parameters
        ----------
        min_nbor_dist
            The nearest distance between atoms
        table_extrapolate
            The scale of model extrapolation
        table_stride_1
            The uniform stride of the first table
        table_stride_2
            The uniform stride of the second table
        check_frequency
            The overflow check frequency
        """
        from deepmd.pt_expt.export.tabulate import (
            DPTabulate,
        )

        if self.compress:
            raise ValueError("Compression is already enabled.")
        if self.se_ttebd.tebd_input_mode != "strip":
            raise RuntimeError("Cannot compress model when tebd_input_mode != 'strip'")

        table = DPTabulate(
            self,
            self.se_ttebd.neuron,
            exclude_types=self.se_ttebd.exclude_types,
            activation_fn_name=self.se_ttebd.activation_function,
        )
        self.compress_data, self.compress_info = table.build_parameters(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            dtype=self.se_ttebd.mean.dtype,
            training=self.training,
        )
        with torch.no_grad():
            embd_tensor = self.se_ttebd.type_pair_embedding(self.type_embedding.call())
            register_buffer_replacing_slot(self, "type_embd_data", embd_tensor)
        self.compress = True

    @cast_precision
    def _call_compressed(
        self,
        coord_ext: torch.Tensor,
        atype_ext: torch.Tensor,
        nlist: torch.Tensor,
    ) -> Any:
        """Compressed forward using tabulate_fusion_se_t_tebd custom op."""
        # env_mat: nf x nloc x nnei x 4
        atype_ext_for_env = atype_ext.clamp_min(0)
        rr, _diff, sw = self.se_ttebd.env_mat.call(
            coord_ext,
            atype_ext_for_env,
            nlist,
            self.se_ttebd.mean[...],
            self.se_ttebd.stddev[...],
        )
        nf, nloc, nnei, _ = rr.shape
        ng = self.se_ttebd.neuron[-1]
        nfnl = nf * nloc

        # Exclude mask and nlist processing
        exclude_mask = self.se_ttebd.emask.build_type_exclude_mask(nlist, atype_ext)
        exclude_mask = exclude_mask.view(nfnl, nnei)
        nlist = nlist.view(nfnl, nnei)
        exclude_mask = exclude_mask.to(torch.bool)
        nlist = torch.where(exclude_mask, nlist, torch.full_like(nlist, -1))
        nlist_mask = nlist != -1
        # nfnl x nnei x 1
        sw = torch.where(
            nlist_mask[:, :, None],
            sw.view(nfnl, nnei, 1),
            torch.zeros(nfnl, nnei, 1, dtype=sw.dtype, device=sw.device),
        )

        # nfnl x nnei x 4
        rr = rr.view(nfnl, nnei, 4)
        rr = rr * exclude_mask[:, :, None].to(rr.dtype)
        # nfnl x nnei x 3
        rr_i = rr[:, :, 1:]
        # nfnl x nnei x nnei
        env_ij = torch.einsum("ijm,ikm->ijk", rr_i, rr_i)

        # Geometric embedding via tabulation
        ebd_env_ij = env_ij.view(-1, 1)
        gg_s = torch.ops.deepmd.tabulate_fusion_se_t_tebd(
            self.compress_data[0].contiguous(),
            host_table_info(self.compress_info)[0],
            ebd_env_ij.contiguous(),
            env_ij.contiguous(),
            ng,
        )[0]
        # nfnl x nnei x nnei x ng
        gg_s = gg_s.view(nfnl, nnei, nnei, ng)

        # Type embedding lookup from precomputed buffer
        nlist_masked = torch.where(nlist_mask, nlist, torch.zeros_like(nlist))
        type_embedding = self.type_embedding.call()
        ntypes_with_padding = type_embedding.shape[0]
        # nf x (nloc x nnei)
        nlist_index = nlist_masked.view(nf, nloc * nnei)
        # nf x (nloc x nnei)
        nei_type = torch.gather(atype_ext, dim=1, index=nlist_index)
        # nfnl x nnei
        nei_type = remap_atype_to_padding(
            nei_type.view(nfnl, nnei), ntypes_with_padding
        )
        gg = self.se_ttebd._strip_embedding(
            gg_s,
            nei_type[:, :, None],
            nei_type[:, None, :],
            sw[:, :, None, :],
            sw[:, None, :, :],
            type_embedding,
            self.type_embd_data,
        )

        # Contract: nfnl x ng
        res_ij = torch.einsum("ijk,ijkm->im", env_ij, gg)
        res_ij = res_ij * (1.0 / float(nnei) / float(nnei))
        # nf x nloc x ng
        result = res_ij.view(nf, nloc, ng)

        # Concat type embedding at output if needed
        nall = coord_ext.view(nf, -1).shape[1] // 3
        if self.concat_output_tebd:
            atype_embd_ext = type_embedding[atype_ext.reshape(-1)].view(
                nf, nall, self.tebd_dim
            )
            atype_embd = atype_embd_ext[:, :nloc, :]
            result = torch.cat(
                [result, atype_embd.view(nf, nloc, self.tebd_dim)], dim=-1
            )

        return result, None, None, None, sw.view(nf, nloc, nnei, 1)
