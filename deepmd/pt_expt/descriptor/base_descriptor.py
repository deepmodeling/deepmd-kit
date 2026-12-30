# SPDX-License-Identifier: LGPL-3.0-or-later

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor import (
    make_base_descriptor,
)
from deepmd.dpmodel.stats.env_mat import (
    merge_env_stat,
)
from deepmd.pt_expt.kernels.tabulate_ops import (
    tabulate_points,
)
from deepmd.pt_expt.neighbor.selection import (
    UpdateSel,
)

BaseDescriptor = make_base_descriptor(torch.Tensor, "forward")


class TabulatedSE:
    """Evaluate SE embeddings using frozen tables on graph edges or edge pairs."""

    _update_sel_cls = UpdateSel
    _tabulate_points = staticmethod(tabulate_points)

    def _load_compress_data(self, compress: dict) -> None:
        """Keep spline coefficients and grid bounds frozen on portable reload."""
        super()._load_compress_data(compress)
        self.compress_data.requires_grad_(False)
        self.compress_info.requires_grad_(False)


class SECommon(TabulatedSE):
    """Type-indexed embeddings and statistics shared by SE-A, SE-R and SE-T."""

    def share_params(
        self,
        base_class: "SECommon",
        shared_level: int,
        model_prob: float = 1.0,
        resume: bool = False,
    ) -> None:
        """Share the embedding networks and statistics for multi-task training."""
        assert type(self) is type(base_class), (
            "Only descriptors of the same type can share params!"
        )
        if shared_level != 0:
            raise NotImplementedError
        if not resume:
            merge_env_stat(base_class, self, model_prob)
        for name in self._modules:
            self._modules[name] = base_class._modules[name]
        for name in self._buffers:
            self._buffers[name] = base_class._buffers[name]

    def enable_compression(
        self,
        min_nbor_dist: float,
        table_extrapolate: float = 5,
        table_stride_1: float = 0.01,
        table_stride_2: float = 0.1,
        check_frequency: int = -1,
    ) -> None:
        """Replace geometric embedding evaluation with frozen spline tables."""
        from deepmd.pt_expt.export.tabulate import (
            DPTabulate,
        )

        if self.compress:
            raise ValueError("Compression is already enabled.")
        table = DPTabulate(
            self,
            self.neuron,
            type_one_side=self.embeddings.ndim == 1,
            activation_fn=self.activation_function,
        )
        self.compress_data, self.compress_info = table.build_parameters(
            min_nbor_dist,
            table_extrapolate,
            table_stride_1,
            table_stride_2,
            check_frequency,
            dtype=self.davg.dtype,
            training=self.training,
        )
        self.compress = True


class GraphLowerState:
    """Keep the task's selection of full or bounded neighbors in checkpoints.

    The device buffer follows the model. The plain flag makes the decision
    constant during tracing, including when the model tensors are fake.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.register_buffer(
            "graph_lower_disabled", torch.tensor(False, device="cpu", dtype=torch.bool)
        )

    def disable_graph_lower(self) -> None:
        super().disable_graph_lower()
        self.graph_lower_disabled.fill_(True)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        key = prefix + "graph_lower_disabled"
        if key not in state_dict:
            state_dict[key] = self.graph_lower_disabled.detach().clone()
        self._graph_lower_disabled = bool(state_dict[key])
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
