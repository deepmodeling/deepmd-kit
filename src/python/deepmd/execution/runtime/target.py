# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execution targets for live parameters, host traces and device kernels."""

from __future__ import (
    annotations,
)

import os
from contextlib import (
    contextmanager,
    nullcontext,
)
from contextvars import (
    ContextVar,
)
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import torch

from deepmd.dpmodel.nn.state.parameters import (
    parameter_placement,
)
from deepmd.tensors.device import (
    default_device,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from contextlib import (
        AbstractContextManager,
    )

BOOL_ENV_VALUES = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
}


def parse_boolean(name: str, raw: str) -> bool:
    """Parse a runtime or deployment setting with explicit Boolean aliases."""
    value = raw.strip().lower()
    if value not in BOOL_ENV_VALUES:
        choices = "/".join(BOOL_ENV_VALUES)
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return BOOL_ENV_VALUES[value]


class _Target(NamedTuple):
    device: torch.device
    # A deployment traces host examples under the target kernel policy.
    trace_levels: dict[str, str] | None


_target: ContextVar[_Target | None] = ContextVar("kernel_target", default=None)


def is_nvidia(device: torch.device | str) -> bool:
    """Identify an NVIDIA target without probing a GPU during tracing.

    PyTorch uses the CUDA device type and dispatch key for ROCm as well.
    The target and PyTorch build identify the vendor independently of the
    example tensors, visible devices and registered operators.
    """
    if isinstance(device, str):
        device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.version.hip is None
    )


def backend_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve the execution device independently of CPU tracing tensors."""
    if device is None:
        active = _target.get()
        device = default_device() if active is None else active.device
    elif isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


@torch.compiler.assume_constant_result
def tuning_device(device: torch.device | None = None) -> int | None:
    """Return the CUDA index for an eager kernel or a deployment trace."""
    if not torch.cuda.is_available():
        return None
    target = _target.get()
    if target is not None and (device is None or target.trace_levels is not None):
        device = target.device
    if device is not None:
        if device.type != "cuda":
            return None
        if device.index is not None:
            return device.index
    return torch.cuda.current_device()


def cuda_device(device: torch.device | None) -> AbstractContextManager[None]:
    """Bind an indexed GPU only when the calling thread needs to switch."""
    if device is not None and device.type == "cuda" and device.index is not None:
        if torch.cuda.is_initialized():
            if torch.cuda.current_device() != device.index:
                return torch.cuda.device(device)
        elif torch.cuda.is_available():
            return torch.cuda.device(device)
    return nullcontext()


@contextmanager
def kernel_target(
    device: torch.device, *, trace_levels: dict[str, str] | None = None
) -> Iterator[None]:
    """Bind device and optional export settings to the current execution context."""
    active = _target.get()
    if trace_levels is None and active is not None:
        trace_levels = active.trace_levels
        if device == active.device and trace_levels is None:
            with cuda_device(device):
                yield
            return
    bind_cuda = trace_levels is None or (
        device.type == "cuda"
        and device.index is not None
        and 0 <= device.index < torch.cuda.device_count()
    )
    placement = device if trace_levels is None else torch.device("cpu")
    token = _target.set(_Target(device, trace_levels))
    try:
        with cuda_device(device if bind_cuda else None), parameter_placement(placement):
            yield
    finally:
        _target.reset(token)


@torch.compiler.assume_constant_result
def kernel_setting(name: str) -> str:
    """Read an operator policy without mutating the process environment."""
    active = _target.get()
    if name in (
        "DP_CUDA_INFER",
        "DP_CUDA_TRAIN",
        "DP_TRITON_INFER",
        "DP_TRITON_TRAIN",
        "DP_CUTE_INFER",
        "DP_CUTILE_INFER",
    ):
        # Without a bound target the levels also configure CPU reference
        # wrappers. A bound session always follows its deployment device.
        if active is not None and not is_nvidia(active.device):
            return "0"
        if active is None and not is_nvidia("cuda") and backend_device_type() == "cuda":
            return "0"
    if (
        active is not None
        and active.trace_levels is not None
        and name in active.trace_levels
    ):
        return active.trace_levels[name]
    return os.environ.get(name, "0")


@torch.compiler.assume_constant_result
def backend_device_type() -> str:
    """Return the execution device type for operator selection."""
    return backend_device().type


def tracing_target() -> bool:
    """Return whether kernel settings belong to a deployment trace."""
    active = _target.get()
    return active is not None and active.trace_levels is not None
