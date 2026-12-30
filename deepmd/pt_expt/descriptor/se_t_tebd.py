# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.descriptor.se_t_tebd import DescrptSeTTebd as DescrptSeTTebdDP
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
            activation_fn=self.se_ttebd.activation_function,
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
