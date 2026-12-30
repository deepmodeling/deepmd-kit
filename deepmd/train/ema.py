# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

import logging
from collections import (
    Counter,
)
from contextlib import (
    contextmanager,
)
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.train.ema_paths import (
    EMA_DECAY_KEY,
    EMA_MODEL_STATE_KEY,
    EMA_VALIDATION_STATE_KEY,
)
from deepmd.train.triton_runtime import (
    TRITON_AVAILABLE,
    device_table,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from deepmd.train.triton_runtime import (
        lerp,
        tile_owner,
    )

    @triton.jit
    def _conditional_average(
        table: tl.tensor,
        count: tl.tensor,
        skip: tl.tensor,
        weight: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        if tl.load(skip):
            return
        tile = tl.program_id(0)
        row = tile_owner(table, tile, count, 4)
        shadow = tl.load(row).to(tl.pointer_type(tl.float32))
        param = tl.load(row + 1).to(tl.pointer_type(tl.float32))
        i = (tile - tl.load(row + 3)) * BLOCK + tl.arange(0, BLOCK)
        valid = i < tl.load(row + 2)
        value = lerp(
            tl.load(shadow + i, valid, 0.0), tl.load(param + i, valid, 0.0), weight
        )
        tl.store(shadow + i, value, valid)


if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

log = logging.getLogger(__name__)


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
    DDP and ZeRO-1 replicate the complete parameters on each rank.

    The update plan groups strided tensors by device and precision. Call
    ``update()`` after each optimizer step and ``rebind(model)`` after replacing
    parameter objects. In-place state loads preserve the binding.
    """

    def __init__(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
        decay: float,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.decay = float(decay)
        named = self._named_model_parameters(model)
        self._aliases = self._shared_names(named)
        self.shadow_params: dict[str, torch.Tensor] = {}
        for name, param in named:
            _check_layout(name, param)
            owner = self._aliases.get(name)
            self.shadow_params[name] = (
                param.detach().clone() if owner is None else self.shadow_params[owner]
            )
        self.validation_state: dict[str, Any] = {}
        self._update_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._update_fallback: list[tuple[torch.Tensor, torch.Tensor]] = []
        if state is not None:
            self.load_state_dict(state)
        self._rebuild_update_plan(named)

    @staticmethod
    def _named_model_parameters(
        model: torch.nn.Module | dict[str, torch.nn.Module],
    ) -> list[tuple[str, torch.nn.Parameter]]:
        """Collect all floating-point model parameters in a deterministic order."""
        if isinstance(model, dict):
            named_parameters = []
            for model_key in sorted(model):
                named_parameters.extend(
                    [
                        (f"{model_key}.{name}", param)
                        for name, param in model[model_key].named_parameters()
                        if torch.is_floating_point(param)
                    ]
                )
            return named_parameters
        return [
            (name, param)
            for name, param in model.named_parameters()
            if torch.is_floating_point(param)
        ]

    @staticmethod
    def _shared_names(named: list[tuple[str, torch.nn.Parameter]]) -> dict[str, str]:
        """Map each unambiguous task alias to the first name of its parameter.

        A flattened name collision describes several ordered contributions
        to one shadow. It cannot identify a parameter shared across tasks.
        """
        counts = Counter(name for name, _ in named)
        owners: dict[torch.nn.Parameter, str] = {}
        aliases = {}
        for name, param in named:
            if counts[name] != 1:
                continue
            owner = owners.setdefault(param, name)
            if owner != name:
                aliases[name] = owner
        return aliases

    def _rebuild_update_plan(
        self, named_parameters: list[tuple[str, torch.nn.Parameter]]
    ) -> None:
        """Bind live parameters once, after validating the entire update plan."""
        names = Counter(name for name, _ in named_parameters)
        current_keys = set(self.shadow_params)
        model_keys = set(names)
        if current_keys != model_keys:
            missing = sorted(current_keys - model_keys)
            unexpected = sorted(model_keys - current_keys)
            raise KeyError(
                "EMA update plan parameter keys do not match shadow state. "
                f"Missing keys: {missing[:5]}, unexpected keys: {unexpected[:5]}."
            )

        grouped: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        fallback: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, param in named_parameters:
            if name in self._aliases:
                continue
            shadow = self.shadow_params[name]
            _check_layout(name, param)
            _check_layout(name, shadow)
            if param.shape != shadow.shape:
                raise ValueError(
                    f"EMA parameter {name!r} shape mismatch: expected "
                    f"{tuple(shadow.shape)}, got {tuple(param.shape)}."
                )
            if param.device != shadow.device or param.dtype != shadow.dtype:
                raise ValueError(
                    f"EMA parameter {name!r} device/dtype mismatch: expected "
                    f"{shadow.device}/{shadow.dtype}, got {param.device}/{param.dtype}."
                )
            # A flattened name collision requires ordered scalar updates
            # to avoid racing writes to the same shadow on CUDA.
            if names[name] > 1 or not _foreach_compatible(shadow, param):
                fallback.append((shadow, param))
                continue
            key = (param.device, param.dtype)
            shadows, params = grouped.setdefault(key, ([], []))
            shadows.append(shadow)
            params.append(param)

        self._average_tables: dict[
            torch.device, tuple[list[int], torch.Tensor, int]
        ] = {}
        self._update_groups = list(grouped.values())
        self._update_fallback = fallback

    def rebind(self, model: torch.nn.Module | dict[str, torch.nn.Module]) -> None:
        """Rebind matching parameters while preserving EMA history and sharing.

        A failed validation leaves the current binding intact.
        """
        named = self._named_model_parameters(model)
        if self._shared_names(named) != self._aliases:
            raise ValueError("EMA parameter sharing differs from the original binding.")
        self._rebuild_update_plan(named)

    def _conditional_update(
        self,
        shadows: list[torch.Tensor],
        params: list[torch.Tensor],
        skip: torch.Tensor,
    ) -> None:
        """A single device predicate protects the shadow tensors on overflow."""
        block = 4096
        device = skip.device
        # ZeRO can change parameter backing storage on a bucket rebuild.
        pointers = [p.data_ptr() for p in params]
        plan = self._average_tables.get(device)
        if plan is None or plan[0] != pointers:
            rows = []
            tiles = 0
            for shadow, ptr in zip(shadows, pointers, strict=True):
                rows.extend((shadow.data_ptr(), ptr, shadow.numel(), tiles))
                tiles += triton.cdiv(shadow.numel(), block)
            plan = pointers, device_table(rows, device), tiles
            self._average_tables[device] = plan
        _, table, tiles = plan
        if tiles:
            with torch.cuda.device(device):
                _conditional_average[(tiles,)](
                    table,
                    len(params),
                    skip,
                    1.0 - self.decay,
                    block,
                    enable_fp_fusion=False,
                )
            torch.autograd.graph.increment_version(shadows)

    @torch.no_grad()
    def update(self, skip: torch.Tensor | None = None) -> None:
        """Update shadows from bound parameters without walking model names."""
        weight = 1.0 - self.decay
        for shadows, params in self._update_groups:
            if skip is None:
                torch._foreach_lerp_(shadows, params, weight)
            elif (
                TRITON_AVAILABLE
                and params[0].is_cuda
                and params[0].dtype == torch.float32
                and params[0].device == skip.device
            ):
                self._conditional_update(shadows, params, skip)
            else:
                t = _conditional_weight(params[0], weight, skip)
                torch._foreach_lerp_(shadows, params, [t] * len(params))
        for shadow, param in self._update_fallback:
            t = weight if skip is None else _conditional_weight(param, weight, skip)
            shadow.lerp_(param.detach(), weight=t)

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
            EMA_VALIDATION_STATE_KEY: deepcopy(self.validation_state),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA shadow parameters and validator state.

        Shadow tensor objects are preserved (values are ``copy_``'d), so an
        existing update plan remains valid. Rebind only if the model's Parameter
        objects themselves have been replaced.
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

        validation_state = state.get(EMA_VALIDATION_STATE_KEY, {})
        if validation_state is None:
            validation_state = {}
        if not isinstance(validation_state, dict):
            raise TypeError("EMA checkpoint field `validation_state` must be a dict.")
        with torch.no_grad():
            for name, shadow in self.shadow_params.items():
                if name not in self._aliases:
                    shadow.copy_(model_state[name])
        self.validation_state = deepcopy(validation_state)

    @contextmanager
    def apply_shadow(
        self,
        model: torch.nn.Module | dict[str, torch.nn.Module],
    ) -> Iterator[None]:
        """Temporarily replace model parameters with the EMA shadow state."""
        shadows = {
            param: self.shadow_params[name]
            for name, param in self._named_model_parameters(model)
        }
        with torch.no_grad():
            backups = [(param, param.detach().clone()) for param in shadows]
        try:
            with torch.no_grad():
                for param, shadow in shadows.items():
                    param.copy_(shadow)
            yield
        finally:
            with torch.no_grad():
                for param, backup in backups:
                    param.copy_(backup)
