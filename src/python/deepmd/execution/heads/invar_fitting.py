# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch

from deepmd.dpmodel.fitting.general_fitting import (
    resolve_default_fparam,
)
from deepmd.dpmodel.fitting.invar_fitting import InvarFitting as InvarFittingDP
from deepmd.dpmodel.stats.parameters import (
    merge_parameter_moments,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.bindings.state import (
    share_parameters,
)
from deepmd.execution.layers.expert_route import (
    ConditionRouter,
    expert_parameter_roles,
)
from deepmd.execution.layers.network import (
    NativeLayer,
    NetworkCollection,
)
from deepmd.execution.neighbor.exclude_mask import (
    AtomExcludeMask,
)


class FittingModule(Module):
    """Bind the network, type mask and optional routing state of a readout."""

    finetune_constants = ("default_fparam_tensor",)
    _network_collection = NetworkCollection
    _atom_exclude_mask_cls = AtomExcludeMask
    router_cls = ConditionRouter
    parameter_roles = expert_parameter_roles

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Bind the host default once when restoring the fitting buffer."""
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if prefix + "default_fparam_tensor" in state_dict:
            self.default_fparam = resolve_default_fparam(
                self.default_fparam, self.default_fparam_tensor
            )


class InvariantFittingModule(FittingModule):
    """Share a compatible invariant network and its input statistics across tasks."""

    def input_projection(self, index: int) -> NativeLayer:
        """Return the affine map that reads the descriptor and its conditions."""
        return self.nets[index].layers[0]

    def input_weights(self, index: int) -> dict[str, torch.Tensor]:
        """Matrices with the fitting input on the penultimate axis."""
        layer = self.input_projection(index)
        weights = {"w": layer.w}
        if self.has_experts():
            # A fitting with experts owns one mixed-type network. Its first
            # task increment acts on the same features as the shared map.
            weights["task_weight"] = self.task_weight[0]
            if layer.element_weight is not None:
                weights["element_weight"] = layer.element_weight
            if layer.expert_weight is not None:
                weights["expert_weight"] = layer.expert_weight
        return weights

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

        def operations(net: torch.nn.Module) -> tuple:
            return tuple(
                (layer.activation_function, layer.resnet)
                for layer in net.modules()
                if isinstance(layer, NativeLayer)
            )

        if operations(self.nets) != operations(base.nets):
            raise ValueError(
                "Shared fitting networks require matching layer operations."
            )

    def _share_input_stats(
        self,
        base: Any,
        name: str,
        model_prob: float | None,
        resume: bool,
    ) -> None:
        """Merge one family of input statistics and bind its shared buffers."""
        avg = getattr(base, f"{name}_avg")
        if avg is None:
            return
        inv_std = getattr(base, f"{name}_inv_std")
        if not resume:
            base_stats = base.get_param_stats().get(name)
            local_stats = self.get_param_stats().get(name)
            if base_stats is not None and local_stats is not None:
                merged = merge_parameter_moments(base_stats, local_stats, model_prob)
                base._set_input_stats(name, merged)
        setattr(self, f"{name}_avg", avg)
        setattr(self, f"{name}_inv_std", inv_std)

    def share_params(
        self,
        base_class: Any,
        shared_level: int,
        model_prob: float | None = 1.0,
        resume: bool = False,
    ) -> None:
        """Share fitting maps, the expert router and input statistics.

        Each task retains its biases, case code, exclusions, default conditions
        and expert increments. A restart reuses the merged statistics.
        """
        if shared_level != 0:
            raise NotImplementedError("Invariant fitting supports only shared_level=0.")
        self._check_shared_fitting(base_class)
        if (
            not resume
            and self.get_param_stats()
            and base_class.get_param_stats()
            and self._stat_protection != base_class._stat_protection
        ):
            raise ValueError(
                "Shared input statistics require the same data_stat_protect, "
                f"got {base_class._stat_protection} and {self._stat_protection}."
            )
        share_parameters(self.nets, base_class.nets)
        if self.has_expert_router():
            share_parameters(self.expert_router, base_class.expert_router)
        for name in ("fparam", "aparam"):
            self._share_input_stats(base_class, name, model_prob, resume)


class InvarFitting(InvariantFittingModule, InvarFittingDP):
    """Invariant readout with task-local conditioning and shareable layers."""
