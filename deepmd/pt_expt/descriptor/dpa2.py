# SPDX-License-Identifier: LGPL-3.0-or-later
import warnings

import torch

from deepmd.dpmodel.descriptor.dpa2 import DescrptDPA2 as DescrptDPA2DP
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.pt_expt.common import (
    torch_module,
)
from deepmd.pt_expt.descriptor.base_descriptor import (
    BaseDescriptor,
)
from deepmd.pt_expt.descriptor.dpa1 import (
    AttentionCompression,
    _env_mat,
    _grrg_from_moment,
)
from deepmd.pt_expt.neighbor.selection import (
    UpdateSel,
)


@BaseDescriptor.register("dpa2")
@torch_module
class DescrptDPA2(AttentionCompression, DescrptDPA2DP):
    _update_sel_cls = UpdateSel

    def supports_graph_export(self) -> bool:
        """Compressed DPA2 has no fused graph operator yet."""
        return not self.geo_compress

    def share_params(
        self,
        base_class: "DescrptDPA2",
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share parameters with base_class for multi-task training.

        Level 0: share type_embedding, repinit, repinit_three_body,
                 g1_shape_tranform, and repformers.
        Level 1: share type_embedding only.
        """
        assert self.__class__ == base_class.__class__, (
            "Only descriptors of the same type can share params!"
        )
        if shared_level == 0:
            self._modules["type_embedding"] = base_class._modules["type_embedding"]
            if not resume:
                merge_env_stat(base_class.repinit, self.repinit, model_prob)
                if self.use_three_body and "repinit_three_body" in base_class._modules:
                    merge_env_stat(
                        base_class.repinit_three_body,
                        self.repinit_three_body,
                        model_prob,
                    )
                merge_env_stat(base_class.repformers, self.repformers, model_prob)
            self._modules["repinit"] = base_class._modules["repinit"]
            if self.use_three_body and "repinit_three_body" in base_class._modules:
                self._modules["repinit_three_body"] = base_class._modules[
                    "repinit_three_body"
                ]
            self._modules["g1_shape_tranform"] = base_class._modules[
                "g1_shape_tranform"
            ]
            self._modules["repformers"] = base_class._modules["repformers"]
            if "tebd_transform" in base_class._modules:
                self._modules["tebd_transform"] = base_class._modules["tebd_transform"]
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
        """Enable compression for the DPA2 descriptor.

        Compression applies to the repinit block (DescrptBlockSeAtten).
        When attn_layer == 0, the geometric embedding is tabulated.
        Type embedding outputs are always precomputed.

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
        if self.compress:
            raise ValueError("Compression is already enabled.")
        if self.repinit.resnet_dt:
            raise RuntimeError(
                "Model compression error: repinit resnet_dt must be false!"
            )
        for tt in self.repinit.exclude_types:
            if (tt[0] not in range(self.repinit.ntypes)) or (
                tt[1] not in range(self.repinit.ntypes)
            ):
                raise RuntimeError(
                    "Repinit exclude types"
                    + str(tt)
                    + " must within the number of atomic types "
                    + str(self.repinit.ntypes)
                    + "!"
                )
        if (
            self.repinit.ntypes * self.repinit.ntypes - len(self.repinit.exclude_types)
            == 0
        ):
            raise RuntimeError(
                "Repinit empty embedding-nets are not supported in model compression!"
            )

        if self.repinit.tebd_input_mode != "strip":
            raise RuntimeError(
                "Cannot compress model when repinit tebd_input_mode != 'strip'"
            )

        if self.repinit.attn_layer != 0:
            warnings.warn(
                "Attention layer is not 0, only type embedding is compressed. "
                "Geometric part is not compressed.",
                UserWarning,
                stacklevel=2,
            )
        self._compress_attention(
            self.repinit,
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
        )

    def _repinit_forward(
        self,
        nlist: torch.Tensor,
        coord_ext: torch.Tensor,
        atype_ext: torch.Tensor,
        g1_ext: torch.Tensor,
        mapping: torch.Tensor | None,
        type_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Tabulate the two-body RepInit block within the shared DPA2 forward."""
        if not self.compress:
            return super()._repinit_forward(
                nlist, coord_ext, atype_ext, g1_ext, mapping, type_embedding
            )
        env = _env_mat(self.repinit, coord_ext, atype_ext, nlist, use_triton=False)
        # RepInit attention uses only occupied, non-excluded slots.
        moment = self._compressed_moment(
            self.repinit, env, atype_ext, type_embedding, env.occupied
        )
        result, _ = _grrg_from_moment(self.repinit, moment, nlist.shape[:2])
        return result
