# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeePMD-kit potentials for NVIDIA ALCHEMI Toolkit."""

import importlib
import importlib.util
import sys
from importlib.metadata import (
    PackageNotFoundError,
    version,
)

from packaging.version import (
    Version,
)

_MIN_VERSIONS = (
    ("nvalchemi-toolkit", "0.3.0"),
    ("nvalchemi-toolkit-ops", "0.6.0"),
)


def _check_dependencies() -> None:
    for package, minimum in _MIN_VERSIONS:
        try:
            installed = version(package)
        except PackageNotFoundError as exc:
            raise ImportError(
                f"Install deepmd-kit[nvalchemi] to use {package}."
            ) from exc
        if Version(installed) < Version(minimum):
            raise ImportError(f"Required {package}>={minimum}, found {installed}.")


def _configure_warp_quiet() -> None:
    """Prevent Warp >= 1.18 stdout banners when nvalchemi initializes Warp."""
    if "warp" not in sys.modules and importlib.util.find_spec("warp") is None:
        return
    try:
        wp = importlib.import_module("warp")
    except (ImportError, OSError, RuntimeError):
        return
    config = getattr(wp, "config", None)
    log_warning = getattr(wp, "LOG_WARNING", None)
    if config is not None and log_warning is not None and hasattr(config, "log_level"):
        if config.log_level < log_warning:
            config.log_level = log_warning


_check_dependencies()
_configure_warp_quiet()

from .adapter import (
    NValchemiAdapter,
)
from .wrapper import (
    DeePMDModelWrapper,
)

__all__ = ["DeePMDModelWrapper", "NValchemiAdapter"]
