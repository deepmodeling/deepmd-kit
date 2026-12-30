# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.fitting.invar_fitting import InvarFitting as InvarFittingDP
from deepmd.execution.neighbor.exclude_mask import (
    AtomExcludeMask,
)
from deepmd.model.module import (
    Module,
)
from deepmd.model.nn.expert_route import (
    ConditionRouter,
    expert_parameter_roles,
)
from deepmd.model.nn.network import (
    NativeLayer,
    NetworkCollection,
)


class FittingModule(Module):
    """Bind the network, type mask and optional routing state of a readout."""

    _network_collection = NetworkCollection
    _atom_exclude_mask_cls = AtomExcludeMask
    router_cls = ConditionRouter
    parameter_roles = expert_parameter_roles


class InvariantFittingModule(FittingModule):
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


class InvarFitting(InvariantFittingModule, InvarFittingDP):
    """Invariant readout with task-local conditioning and shareable layers."""
