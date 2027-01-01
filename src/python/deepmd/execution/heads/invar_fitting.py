# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import torch
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.fitting.general_fitting import (
    ElementRows,
    resolve_default_fparam,
)
from deepmd.dpmodel.fitting.invar_fitting import InvarFitting as InvarFittingDP
from deepmd.dpmodel.stats.parameters import (
    merge_parameter_moments,
)
from deepmd.execution.layers.expert_route import (
    ConditionRouter,
    expert_parameter_roles,
)
from deepmd.execution.layers.module import (
    Module,
    matching_weights,
    share_parameters,
)
from deepmd.execution.layers.network import (
    NativeLayer,
    NetworkCollection,
    layer_operations,
)
from deepmd.execution.neighbor.exclusions import (
    AtomExclusions,
)


class FittingModule(Module):
    """Bind the network, type mask and optional routing state of a readout."""

    calibration_buffers = (
        "fparam_avg",
        "fparam_inv_std",
        "aparam_avg",
        "aparam_inv_std",
    )
    finetune_constants = ("default_fparam_tensor",)
    _network_collection = NetworkCollection
    _atom_exclusions_cls = AtomExclusions
    router_cls = ConditionRouter
    parameter_roles = expert_parameter_roles

    def _element_rows(self, atype: torch.Tensor, width: int) -> ElementRows:
        """Avoid sorting short GPU batches when the expanded product is small."""
        # A dense projection trades routing launches for extra columns. Bound
        # both the expanded input and the work of the widest square layer.
        # Traced programs must accept different row counts without shape guards.
        expand = False
        if (
            atype.is_cuda
            and not torch.compiler.is_compiling()
            and get_proxy_mode() is None
        ):
            width = max(width, *self.neuron, self._net_out_dim())
            entries = atype.numel() * self.ntypes * width
            expand = entries <= 2**20 and entries * width <= 2**26
        return ElementRows(atype, self.ntypes, expand=expand)

    def _load_from_state_dict(
        self, state_dict: dict, prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        """Bind the host default once when restoring the fitting buffer."""
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if prefix + "default_fparam_tensor" in state_dict:
            self.default_fparam = resolve_default_fparam(
                self.default_fparam, self.default_fparam_tensor
            )

    def structure_signature(self) -> dict[str, Any]:
        """Identify the input partition and realized operations of the readout."""
        # Equal total widths can hide incompatible feature boundaries.
        return {
            "dim_descrpt": self.dim_descrpt,
            "numb_fparam": self.numb_fparam,
            "numb_aparam": self.numb_aparam,
            "use_aparam_as_mask": self.use_aparam_as_mask,
            "dim_case_embd": self.dim_case_embd,
            "mixed_types": self.mixed_types,
            "ntypes": self.ntypes,
            "type_map": self.type_map,
            "activation_function": self.activation_function,
            "moe": self.moe,
            "embedding_width": getattr(self, "embedding_width", None),
            "fit_diag": getattr(self, "fit_diag", None),
            "layer operations": layer_operations(self.nets),
        }

    def _shared_layers(
        self, base: Any, level: int
    ) -> list[tuple[torch.nn.Module, torch.nn.Module]]:
        """Match the shared maps and their feature axes before binding."""
        if level != 0:
            raise NotImplementedError("Fitting networks support only shared_level=0.")
        if type(self) is not type(base):
            raise TypeError("Parameter sharing requires fitting nets of the same type.")
        reference = base.structure_signature()
        for name, value in self.structure_signature().items():
            if value != reference[name]:
                raise ValueError(
                    f"Shared fitting networks require matching {name}, "
                    f"got {value!r} and {reference[name]!r}."
                )

        layers = [(self.nets, base.nets)]
        if self.has_expert_router():
            layers.append((self.expert_router, base.expert_router))
        return layers

    def validate_sharing(self, source: Any, level: int) -> None:
        """Check actual shared weights without attaching task statistics."""
        for target, base in self._shared_layers(source, level):
            matching_weights(target, base)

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
        layers = self._shared_layers(base_class, shared_level)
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
        for target, base in layers:
            share_parameters(target, base)
        for name in ("fparam", "aparam"):
            self._share_input_stats(base_class, name, model_prob, resume)


class InvariantFittingModule(FittingModule):
    """Expose the descriptor input axes for invariant-head transfer."""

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


class InvarFitting(InvariantFittingModule, InvarFittingDP):
    """Invariant readout with task-local conditioning and shareable layers."""
