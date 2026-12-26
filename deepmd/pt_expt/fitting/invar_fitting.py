# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.fitting.invar_fitting import InvarFitting as InvarFittingDP
from deepmd.pt_expt.common import (
    promote_buffers,
    torch_module,
)
from deepmd.pt_expt.fitting.base_fitting import (
    BaseFitting,
)
from deepmd.pt_expt.utils.expert_route import (  # noqa: F401
    ConditionRouter,
)
from deepmd.pt_expt.utils.network import (
    NativeLayer,
)


class ExpertFittingParameters:
    """Trainable MoE state of a fitting network.

    The task increments, the task embedding and the router of an MoE fitting
    are parameters, which follow the trainability of the fitting network.
    """

    def _init_experts(self, seed: Any) -> None:
        super()._init_experts(seed)
        self._promote_expert_parameters()

    def _load_task_and_router(self, variables: dict[str, Any]) -> dict[str, Any]:
        variables = super()._load_task_and_router(variables)
        self._promote_expert_parameters()
        return variables

    def _promote_expert_parameters(self) -> None:
        """Register the expert state as parameters of the fitting."""
        trainable = all(self.trainable)
        promote_buffers(self, ("adam_task_embedding",), trainable)
        for parameter in self.branch_local_parameters():
            parameter.requires_grad_(trainable)


class SharesInvarParams:
    """Share a compatible invariant network and its input statistics across tasks."""

    def _check_shared_fitting(self, base: Any) -> None:
        """Check the input partition and the realized network before any mutation."""
        if type(self) is not type(base):
            raise TypeError("Parameter sharing requires fitting nets of the same type.")
        # Equal total input widths can hide incompatible feature boundaries.
        for name in (
            "dim_descrpt",
            "numb_fparam",
            "numb_aparam",
            "use_aparam_as_mask",
            "dim_case_embd",
            "mixed_types",
            "ntypes",
            "type_map",
            "activation_function",
            "moe",
        ):
            value, expected = getattr(self, name), getattr(base, name)
            if value != expected:
                raise ValueError(
                    f"Shared fitting networks require matching {name}, "
                    f"got {value!r} and {expected!r}."
                )

        def layout(net: torch.nn.Module) -> tuple:
            layers = tuple(
                (layer.activation_function, layer.resnet)
                for layer in net.modules()
                if isinstance(layer, NativeLayer)
            )
            weights = {
                name: (p.shape, p.dtype, p.requires_grad)
                for name, p in net.state_dict(keep_vars=True).items()
            }
            return layers, weights

        if layout(self.nets) != layout(base.nets):
            raise ValueError(
                "Shared fitting networks require matching layer operations, "
                "parameter names, shapes, precisions and trainability."
            )

    def _share_input_stats(
        self, base: Any, name: str, model_prob: float, protection: float, resume: bool
    ) -> None:
        """Merge one family of input statistics and bind its shared buffers."""
        avg = getattr(base, f"{name}_avg")
        if avg is None:
            return
        inv_std = getattr(base, f"{name}_inv_std")
        if not resume:
            base_stats = base.get_param_stats().get(name)
            local_stats = self.get_param_stats().get(name)
            if base_stats and local_stats:
                merged = [
                    global_stat + local_stat * model_prob
                    for global_stat, local_stat in zip(
                        base_stats, local_stats, strict=True
                    )
                ]
                mean = [s.compute_avg() for s in merged]
                std = np.array(
                    [s.compute_std(protection=protection) for s in merged],
                    dtype=np.float64,
                )
                avg.copy_(avg.new_tensor(mean))
                inv_std.copy_(inv_std.new_tensor(1.0 / std))
                base._param_stats[name] = merged
        setattr(self, f"{name}_avg", avg)
        setattr(self, f"{name}_inv_std", inv_std)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float = 1.0,
        protection: float = 1e-2,
        resume: bool = False,
    ) -> None:
        """Share fitting maps, the expert router and input statistics.

        Each task retains its biases, case code, exclusions, default conditions
        and expert increments. A restart reuses the merged statistics.
        """
        if shared_level != 0:
            raise NotImplementedError("Invariant fitting supports only shared_level=0.")
        self._check_shared_fitting(base_class)
        for name in ("fparam", "aparam"):
            self._share_input_stats(base_class, name, model_prob, protection, resume)
        self.nets = base_class.nets
        if self.has_expert_router():
            self.expert_router = base_class.expert_router


@BaseFitting.register("invar")
@torch_module
class InvarFitting(SharesInvarParams, ExpertFittingParameters, InvarFittingDP):
    pass
