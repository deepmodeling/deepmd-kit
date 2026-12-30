# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
import multiprocessing
import os
import sys

import torch

from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    precision_maps,
)
from deepmd.execution.runtime.device import (
    resolve_device,
)
from deepmd.execution.runtime.threads import (
    get_default_nthreads,
    set_default_nthreads,
)

log = logging.getLogger(__name__)

if sys.platform != "win32":
    try:
        multiprocessing.set_start_method("fork", force=True)
        log.debug("Successfully set multiprocessing start method to 'fork'.")
    except (RuntimeError, ValueError) as err:
        log.warning(f"Could not set multiprocessing start method: {err}")
else:
    log.debug("Skipping fork start method on Windows (not supported).")

try:
    # only linux
    ncpus = len(os.sched_getaffinity(0))
except AttributeError:
    ncpus = os.cpu_count() or 1
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", min(4, ncpus)))
if multiprocessing.get_start_method() != "fork":
    # spawn or forkserver does not support NUM_WORKERS > 0 for DataLoader
    log.warning(
        "NUM_WORKERS > 0 is not supported with spawn or forkserver start method. "
        "Setting NUM_WORKERS to 0."
    )
    NUM_WORKERS = 0


DEVICE: torch.device


def __getattr__(name: str) -> torch.device:
    """Bind the process default only when a caller requests it."""
    if name != "DEVICE":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global DEVICE
    DEVICE = resolve_device()
    return DEVICE


PRECISION_DICT, RESERVED_PRECISION_DICT = precision_maps(torch)
GLOBAL_PT_FLOAT_PRECISION = PRECISION_DICT["default"]
GLOBAL_PT_ENER_FLOAT_PRECISION = PRECISION_DICT[GLOBAL_ENER_FLOAT_PRECISION.__name__]

# throw warnings if threads not set
set_default_nthreads()
intra_nthreads, inter_nthreads = get_default_nthreads()
if inter_nthreads > 0:  # the behavior of 0 is not documented
    # torch.set_num_interop_threads can only be called once per process.
    # A host application may already have initialized its worker pool.
    try:
        if torch.get_num_interop_threads() != inter_nthreads:
            torch.set_num_interop_threads(inter_nthreads)
    except RuntimeError as err:
        log.warning(f"Could not set torch interop threads: {err}")
if intra_nthreads > 0:
    # torch.set_num_threads can also fail if called after threads are created.
    try:
        if torch.get_num_threads() != intra_nthreads:
            torch.set_num_threads(intra_nthreads)
    except RuntimeError as err:
        log.warning(f"Could not set torch intra threads: {err}")

__all__ = [
    "DEFAULT_PRECISION",
    "DEVICE",
    "GLOBAL_ENER_FLOAT_PRECISION",
    "GLOBAL_NP_FLOAT_PRECISION",
    "GLOBAL_PT_ENER_FLOAT_PRECISION",
    "GLOBAL_PT_FLOAT_PRECISION",
    "NUM_WORKERS",
    "PRECISION_DICT",
    "RESERVED_PRECISION_DICT",
]
