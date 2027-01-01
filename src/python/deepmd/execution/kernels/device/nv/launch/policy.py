# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVIDIA kernel levels, driver availability and optional backends."""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)

import torch

from deepmd.execution.runtime.policy import (
    BOOL_ENV_VALUES,
    parse_boolean,
)
from deepmd.execution.runtime.target import (
    backend_device,
    backend_device_type,
    is_nvidia,
    kernel_setting,
)
from deepmd.tensors.device import (
    resolve_device,
)


@cache
def _triton_device(index: int) -> bool:
    """Check the driver against the requested GPU without changing the binding."""
    try:
        import triton
    except ImportError:
        return False
    try:
        device = resolve_device(torch.device("cuda", index))
    except RuntimeError:
        return False
    if torch.cuda.get_device_capability(device)[0] < 7:
        return False
    with torch.cuda.device(device):
        try:
            target = triton.runtime.driver.active.get_current_target()
        except RuntimeError:
            return False
    return target.backend == "cuda"


@torch.compiler.assume_constant_result
def triton_available(device: torch.device) -> bool:
    """Check that Triton can execute the NVIDIA kernels on a live device."""
    if not is_nvidia(device):
        return False
    index = device.index
    if index is None:
        if not torch.cuda.is_available():
            return False
        index = torch.cuda.current_device()
    return _triton_device(index)


def _kernel_level(name: str, levels: tuple[int, ...]) -> int:
    """Parse a numeric level from the active deployment or runtime policy."""
    raw = kernel_setting(name).strip()
    try:
        level = int(raw)
    except ValueError:
        raise ValueError(
            f"{name} must be an integer in {levels}, got {raw!r}"
        ) from None
    if level not in levels:
        raise ValueError(f"{name} must be one of {levels}, got {level}")
    return level


@torch.compiler.assume_constant_result
def _triton_level(name: str, levels: tuple[int, ...]) -> int:
    level = _kernel_level(name, levels)
    if level:
        target = backend_device()
        if target.type == "cuda" and not triton_available(target):
            return 0
    return level


def triton_infer_level() -> int:
    """Select Triton inference kernels for the supported graph layouts.

    Level one permits convolution kernels, rotations, radial mixing and
    force assembly. Level two uses tuned launch tables and the fused DPA4
    value path. Level three also permits validated DPA4 split-compensated
    fp16x3 stacks.
    """
    return _triton_level("DP_TRITON_INFER", (0, 1, 2, 3))


def triton_train_level() -> int:
    """Enable Triton operators with a differentiable parameter pullback.

    Training and inference are independent. Force losses need a second
    derivative through each enabled rotation, mixer and aggregation.
    """
    return _triton_level("DP_TRITON_TRAIN", (0, 1))


def cuda_train_level() -> int:
    """Return the CUDA training level selected by ``DP_CUDA_TRAIN``.

    Level zero disables CUDA training kernels. Level one enables supported
    operators. Level two also permits a whole-model kernel covering all
    requested outputs and derivatives. Built-in models use the same
    operators at both levels. Boolean values select level zero or one.
    """
    raw = kernel_setting("DP_CUDA_TRAIN").strip().lower()
    if raw in BOOL_ENV_VALUES:
        return int(BOOL_ENV_VALUES[raw])
    if raw == "2":
        return 2
    raise ValueError(
        f"DP_CUDA_TRAIN must be one of (0, 1, 2) or a Boolean, got {raw!r}"
    )


def cuda_train_enabled() -> bool:
    """Return whether CUDA training operators are enabled."""
    return cuda_train_level() >= 1


def cuda_infer_level() -> int:
    """Select CUDA inference kernels independently of the Triton policy.

    Level one permits individual descriptor, fitting and force operators.
    Level two also permits compact energy-force evaluators and the fused
    DPA4 SO(2) convolution. The fused convolution covers both the Triton
    value path and the flash aggregation. Its arithmetic budget depends
    on the target GPU and the channel layout.
    """
    return _kernel_level("DP_CUDA_INFER", (0, 1, 2))


def use_cute_infer() -> bool:
    """Select the optional CUTLASS CuTe-DSL value path for eager inference."""
    if not parse_boolean("DP_CUTE_INFER", kernel_setting("DP_CUTE_INFER")):
        return False
    if not is_nvidia(backend_device_type()):
        return False
    from deepmd.execution.kernels.device.nv.dpa4.cute.program import (
        SEZM_CUTE_AVAILABLE,
    )

    if not SEZM_CUTE_AVAILABLE:
        raise RuntimeError("DP_CUTE_INFER requires CUTLASS CuTe-DSL and CUDA bindings.")
    return True


def use_cutile_infer() -> bool:
    """Select the optional cuTile inference path for DPA4 and graph assembly."""
    if not parse_boolean("DP_CUTILE_INFER", kernel_setting("DP_CUTILE_INFER")):
        return False
    if not is_nvidia(backend_device_type()):
        return False
    from deepmd.execution.kernels.device.nv.launch.cutile_configs import (
        CUTILE_AVAILABLE,
    )

    if not CUTILE_AVAILABLE:
        raise RuntimeError("DP_CUTILE_INFER requires the cuda.tile Python package.")
    return True
