# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

import logging
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_available,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.execution.kernels.device.nv.optimizer.multi_tensor import (
        ConditionalAverage,
    )

log = logging.getLogger(__name__)

EMA_DECAY_KEY = "decay"
EMA_MODEL_STATE_KEY = "model"


def _foreach_compatible(shadow: torch.Tensor, param: torch.Tensor) -> bool:
    """Match the foreach fast path, including transposed/channels-last pairs.

    Only non-overlapping dense strided tensors with corresponding strides can
    share a fast-path group. Other supported strided pairs use scalar lerp.
    """
    return (
        shadow.layout == param.layout == torch.strided
        and torch.ops.aten.is_non_overlapping_and_dense(shadow)
        and torch.ops.aten.is_non_overlapping_and_dense(param)
        and all(
            size == 1 or shadow_stride == param_stride
            for size, shadow_stride, param_stride in zip(
                param.shape, shadow.stride(), param.stride(), strict=True
            )
        )
    )


def _conditional_weight(
    param: torch.Tensor, weight: float, skip: torch.Tensor
) -> torch.Tensor:
    """Select the interpolation coefficient in the parameter's precision."""
    return torch.where(
        skip.to(device=param.device), param.new_zeros(()), param.new_full((), weight)
    )


def _check_layout(name: str, tensor: torch.Tensor) -> None:
    """Reject unsupported layouts before cloning or building the update plan."""
    if tensor.layout != torch.strided:
        raise ValueError(
            f"EMA parameter {name!r} requires torch.strided layout, got {tensor.layout}."
        )


class ModelEMA:
    """Maintain an exponential moving average of model parameters.

    Each distinct floating-point parameter has one shadow, including a
    parameter shared by several tasks. Its checkpoint retains all task names.
    Each rank holds a complete replica of the online and averaged weights.

    The update plan groups strided tensors by device and precision after
    parameter sharing and distribution. In-place state loads preserve the
    parameter identities and the update plan.
    """

    def __init__(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
        decay: float,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.decay = float(decay)
        self.shadow_params: dict[str, torch.Tensor] = {}
        self._aliases: dict[str, str] = {}
        self._owners: dict[torch.nn.Parameter, str] = {}
        grouped: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        self._update_fallback: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, param in self._named_model_parameters(model):
            if name in self.shadow_params:
                raise ValueError(f"Ambiguous EMA parameter name {name!r}.")
            owner = self._owners.setdefault(param, name)
            if owner != name:
                self._aliases[name] = owner
                self.shadow_params[name] = self.shadow_params[owner]
                continue
            _check_layout(name, param)
            shadow = self.shadow_params[name] = param.detach().clone()
            if not _foreach_compatible(shadow, param):
                self._update_fallback.append((shadow, param))
                continue
            key = (param.device, param.dtype)
            shadows, params = grouped.setdefault(key, ([], []))
            shadows.append(shadow)
            params.append(param)

        if state is not None:
            self.load_state_dict(state)
        self._update_groups = list(grouped.values())
        conditional: dict[torch.device, ConditionalAverage] = {}
        for (device, dtype), (_, params) in grouped.items():
            # Raw addresses cannot represent tensor subclasses or lazy negation.
            if (
                dtype == torch.float32
                and triton_available(device)
                and all(
                    type(p) is torch.nn.Parameter and not p.is_neg() for p in params
                )
            ):
                from deepmd.execution.kernels.device.nv.optimizer.multi_tensor import (
                    ConditionalAverage,
                )

                conditional[device] = ConditionalAverage()
        self._conditional = conditional

    @classmethod
    def bind(
        cls,
        branches: torch.nn.Module | dict[str, torch.nn.Module],
        training: dict[str, Any],
        *,
        restart: bool,
        state: dict[str, Any] | None,
    ) -> ModelEMA | None:
        """Bind the unique online parameters after sharing and distribution."""
        enabled = bool(training.get("enable_ema"))
        if restart and enabled != (state is not None):
            raise ValueError(
                "EMA state in the restart checkpoint does not match training.enable_ema."
            )
        if not enabled:
            return None
        return cls(branches, decay=float(training.get("ema_decay", 0.999)), state=state)

    @staticmethod
    def _named_model_parameters(
        model: torch.nn.Module | dict[str, torch.nn.Module],
    ) -> Iterator[tuple[str, torch.nn.Parameter]]:
        """Yield floating-point parameters in deterministic task order."""
        if isinstance(model, dict):
            branches = ((key + ".", model[key]) for key in sorted(model))
        else:
            branches = (("", model),)
        for prefix, branch in branches:
            for name, param in branch.named_parameters():
                if param.is_floating_point():
                    yield prefix + name, param

    @torch.no_grad()
    def update(self, skip: torch.Tensor | None = None) -> None:
        """Update shadows from bound parameters without walking model names."""
        weight = 1.0 - self.decay
        for shadows, params in self._update_groups:
            if skip is None:
                torch._foreach_lerp_(shadows, params, weight)
            elif (
                params[0].dtype == torch.float32
                and params[0].device == skip.device
                and skip.device in self._conditional
            ):
                self._conditional[skip.device].update(shadows, params, skip, weight)
            else:
                t = _conditional_weight(params[0], weight, skip)
                torch._foreach_lerp_(shadows, params, [t] * len(params))
        for shadow, param in self._update_fallback:
            t = weight if skip is None else _conditional_weight(param, weight, skip)
            shadow.lerp_(param.detach(), weight=t)

    def averaged_state(
        self, module: torch.nn.Module, snapshot: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Use one shadow for all names of each parameter in a model state.

        Keep the module's own buffer layout, metadata and alias names. A
        periodic save already holds a host snapshot of the same shadows.
        """
        weights = (
            self.shadow_params if snapshot is None else snapshot[EMA_MODEL_STATE_KEY]
        )
        state = module.state_dict(keep_vars=True)
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                owner = self._owners.get(value)
                state[key] = weights[owner] if owner is not None else value.detach()
        return state

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA state for restart."""
        weights = {}
        for name, tensor in self.shadow_params.items():
            owner = self._aliases.get(name)
            weights[name] = (
                tensor.detach().to(device="cpu", copy=True)
                if owner is None
                else weights[owner]
            )
        return {
            EMA_DECAY_KEY: self.decay,
            EMA_MODEL_STATE_KEY: weights,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA shadow parameters.

        Restoring the values in place preserves the captured shadow addresses.
        """
        if EMA_DECAY_KEY in state:
            checkpoint_decay = float(state[EMA_DECAY_KEY])
            if checkpoint_decay != self.decay:
                log.warning(
                    "Ignoring EMA checkpoint decay=%s because training.ema_decay=%s "
                    "is configured.",
                    checkpoint_decay,
                    self.decay,
                )
        model_state = state.get(EMA_MODEL_STATE_KEY, {})
        if not isinstance(model_state, dict):
            raise TypeError("EMA checkpoint field `model` must be a dict.")

        current_keys = set(self.shadow_params)
        loaded_keys = set(model_state)
        missing_keys = sorted(current_keys - loaded_keys)
        unexpected_keys = sorted(loaded_keys - current_keys)
        if missing_keys or unexpected_keys:
            raise KeyError(
                "EMA checkpoint parameter keys do not match the current model. "
                f"Missing keys: {missing_keys[:5]}, unexpected keys: {unexpected_keys[:5]}."
            )

        # Archives may store a copy for each task. All copies of a shared
        # parameter must agree before any live shadow is overwritten.
        for name, shadow in self.shadow_params.items():
            loaded = model_state[name]
            if not isinstance(loaded, torch.Tensor):
                raise TypeError(
                    f"EMA checkpoint tensor for {name!r} must be a torch.Tensor."
                )
            _check_layout(name, loaded)
            if loaded.shape != shadow.shape:
                raise ValueError(
                    f"EMA checkpoint shape mismatch for {name!r}: expected "
                    f"{tuple(shadow.shape)}, got {tuple(loaded.shape)}."
                )
            owner = self._aliases.get(name)
            if owner is None:
                continue
            source = model_state[owner]
            if not loaded.is_set_to(source) and not torch.equal(loaded, source):
                raise ValueError(
                    f"Conflicting EMA weights for shared parameters {owner!r} and {name!r}."
                )

        with torch.no_grad():
            for name, shadow in self.shadow_params.items():
                if name not in self._aliases:
                    shadow.copy_(model_state[name])

    def model_for_validation(self, module: torch.nn.Module) -> torch.nn.Module:
        """Bind an evaluation view to the shadows and the live physical buffers.

        Each distinct parameter maps to one reference sharing its shadow's
        storage. Buffer dictionaries remain live so replacing a calibrated
        bias is visible alongside in-place updates to contact history. The
        module hierarchy owns its evaluation mode and derived weight caches.
        """
        memo: dict[int, Any] = {
            id(param): torch.nn.Parameter(
                self.shadow_params[owner], requires_grad=False
            )
            for param, owner in self._owners.items()
        }
        for layer in module.modules():
            memo[id(layer._buffers)] = layer._buffers
        return deepcopy(module, memo).eval()
