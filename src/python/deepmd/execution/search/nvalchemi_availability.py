# SPDX-License-Identifier: LGPL-3.0-or-later
"""Availability of NVALCHEMI Toolkit-Ops and Warp on a target device."""

from __future__ import (
    annotations,
)

import contextlib
import importlib
import importlib.util
import logging
import sys
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.runtime.target import (
    is_nvidia,
)
from deepmd.tensors.device import (
    resolve_device,
)

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


_CUDA12_WARP_REMEDIATION = (
    "On CUDA 12 drivers (R525-R575), use "
    '`uv pip install --torch-backend=cu126 deepmd-kit "warp-lang<1.18"`, '
    "or a +cu12 wheel from NVIDIA Warp GitHub Releases, "
    "or upgrade the NVIDIA driver to R580+."
)
_WARP_LOCK = threading.Lock()
# Only resolved devices are cache keys. The current CUDA device can change.
_NV_PROBE_CACHE: dict[torch.device, tuple[bool, str, str]] = {}


@contextlib.contextmanager
def input_device_context(device: torch.device) -> Iterator[None]:
    """Run third-party kernels with both default and current devices pinned."""
    if device.type == "cuda":
        with torch.device(device), torch.cuda.device(device):
            yield
    else:
        with torch.device(device):
            yield


def configure_warp_quiet() -> None:
    """Configure NVIDIA Warp log level before initialization to prevent stdout banners."""
    if "warp" not in sys.modules and importlib.util.find_spec("warp") is None:
        return
    try:
        wp = importlib.import_module("warp")
    except (ImportError, OSError, RuntimeError):
        return
    config = getattr(wp, "config", None)
    if config is None:
        return
    log_warning = getattr(wp, "LOG_WARNING", None)
    if log_warning is not None and hasattr(config, "log_level"):
        if config.log_level < log_warning:
            config.log_level = log_warning
    elif hasattr(config, "quiet"):
        config.quiet = True


def _format_warp_version(raw: Any) -> str:
    if isinstance(raw, tuple) and len(raw) >= 2:
        return f"{raw[0]}.{raw[1]}"
    if isinstance(raw, int) and raw > 0:
        return f"{raw // 1000}.{(raw % 1000) // 10}"
    return "unknown"


def _import_nv_warp() -> tuple[Any | None, tuple[bool, str, str] | None]:
    """Import ``nvalchemiops`` and ``warp``, returning ``(warp_mod, error_status)``."""
    configure_warp_quiet()
    try:
        importlib.import_module("nvalchemiops.torch.neighbors")
    except ImportError as err:
        if isinstance(err, ModuleNotFoundError) and err.name == "nvalchemiops":
            return None, (
                False,
                "missing",
                "nvalchemi-toolkit-ops is not installed. "
                "Install it with `pip install nvalchemi-toolkit-ops`.",
            )
        return None, (
            False,
            "import_error",
            f"Could not load NVALCHEMI neighbor search ({err}).",
        )
    except (OSError, RuntimeError) as err:
        log.debug("nvalchemiops Toolkit-Ops initialization failed: %s", err)
        return None, (
            False,
            "load_error",
            f"Failed to initialize nvalchemi-toolkit-ops/Warp: {err}",
        )

    try:
        return importlib.import_module("warp"), None
    except (ImportError, OSError, RuntimeError) as err:
        return None, (
            False,
            "load_error",
            f"NVIDIA Warp is unavailable after importing nvalchemiops: {err}",
        )


def _probe_warp_device(wp: Any, target: torch.device) -> tuple[bool, str, str]:
    """Query Warp readiness on ``target`` while guarding lazy ``wp.init()`` failures."""
    try:
        if target.type == "cpu":
            is_cpu = getattr(wp, "is_cpu_available", None)
            if callable(is_cpu) and not is_cpu():
                return (False, "load_error", "NVIDIA Warp CPU backend is unavailable.")
            return (True, "ok", "")

        is_cuda = getattr(wp, "is_cuda_available", None)
        get_count = getattr(wp, "get_cuda_device_count", None)
        cuda_ok = bool(is_cuda()) if callable(is_cuda) else False
        count = int(get_count()) if callable(get_count) else (1 if cuda_ok else 0)
        if cuda_ok and count > 0:
            if target.index is None or (0 <= target.index < count):
                return (True, "ok", "")
            return (
                False,
                "unsupported_device",
                f"NVIDIA Warp sees {count} CUDA device(s); cannot target {target!s}.",
            )

        wp_ver = getattr(wp, "__version__", "unknown")
        get_ctk = getattr(wp, "get_cuda_toolkit_version", None)
        get_drv = getattr(wp, "get_cuda_driver_version", None)
        ctk = _format_warp_version(get_ctk()) if callable(get_ctk) else "unknown"
        drv = _format_warp_version(get_drv()) if callable(get_drv) else "unknown"
    except (OSError, RuntimeError) as err:
        return (False, "load_error", f"NVIDIA Warp initialization failed: {err}")

    return (
        False,
        "driver_mismatch",
        f"NVIDIA Warp {wp_ver} (CUDA Toolkit {ctk}) detected no usable CUDA "
        f"device (host CUDA driver {drv}) while PyTorch CUDA is available. "
        f"{_CUDA12_WARP_REMEDIATION}",
    )


def _probe_nv_device(device: str | torch.device | None) -> tuple[bool, str, str]:
    """Probe whether ``nvalchemiops`` and Warp can execute on ``device``."""
    # Live tensors already supply an indexed device. A bare CUDA request
    # follows the current device, including changes between calls.
    if isinstance(device, torch.device) and (device.type == "cpu" or is_nvidia(device)):
        cached = _NV_PROBE_CACHE.get(device)
        if cached is not None:
            return cached
    try:
        target = resolve_device(device)
    except (ValueError, RuntimeError) as error:
        return (False, "unsupported_device", str(error))
    if target.type != "cpu" and not is_nvidia(target):
        return (
            False,
            "unsupported_device",
            "nvalchemi-toolkit-ops requires CPU or NVIDIA CUDA tensors. "
            f"The PyTorch build does not support NVIDIA CUDA on {target}.",
        )

    with _WARP_LOCK:
        cached = _NV_PROBE_CACHE.get(target)
        if cached is not None:
            return cached
        wp, error = _import_nv_warp()
        result = error if error is not None else _probe_warp_device(wp, target)
        _NV_PROBE_CACHE[target] = result
        return result


def is_nv_available(device: str | torch.device | None = None) -> bool:
    """Whether the ``nvalchemiops`` Toolkit-Ops neighbor list is usable on ``device``."""
    return _probe_nv_device(device)[0]


def nv_unavailable_reason(device: str | torch.device | None = None) -> str | None:
    """Return a diagnostic explaining why ``nvalchemiops`` cannot run on ``device``."""
    ok, _, reason = _probe_nv_device(device)
    return None if ok else reason


def require_nv_available(
    device: str | torch.device, context: str = "NV neighbor search"
) -> None:
    """Raise an informative error if ``nvalchemiops``/Warp cannot execute on ``device``."""
    ok, kind, reason = _probe_nv_device(device)
    if ok:
        return
    message = f"{context}: {reason}"
    if kind in ("missing", "import_error"):
        raise ImportError(message)
    if kind == "unsupported_device":
        raise ValueError(message)
    raise RuntimeError(message)
