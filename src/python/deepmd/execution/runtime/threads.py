# SPDX-License-Identifier: LGPL-3.0-or-later
"""Process thread settings for execution and training reports."""

import logging
import os

log = logging.getLogger(__name__)


def configure_threads() -> None:
    """Apply explicit thread counts to PyTorch and set native runtime defaults."""
    import torch

    if any(
        key not in os.environ
        for key in (
            "OMP_NUM_THREADS",
            "DP_INTRA_OP_PARALLELISM_THREADS",
            "DP_INTER_OP_PARALLELISM_THREADS",
        )
    ):
        log.warning(
            "Set OMP_NUM_THREADS, DP_INTRA_OP_PARALLELISM_THREADS and "
            "DP_INTER_OP_PARALLELISM_THREADS to control CPU threads per process."
        )
    # Zero requests automatic sizing in the native runtime and preserves
    # PyTorch's current pools.
    os.environ.setdefault("DP_INTRA_OP_PARALLELISM_THREADS", "0")
    os.environ.setdefault("DP_INTER_OP_PARALLELISM_THREADS", "0")

    intra, inter = get_default_nthreads()
    # A host may already own either pool. In particular, PyTorch permits
    # only one call to set_num_interop_threads per process.
    for name, count, current, apply in (
        (
            "interop",
            inter,
            torch.get_num_interop_threads,
            torch.set_num_interop_threads,
        ),
        ("intra", intra, torch.get_num_threads, torch.set_num_threads),
    ):
        try:
            if count > 0 and current() != count:
                apply(count)
        except RuntimeError as error:
            log.warning("Could not set torch %s threads: %s", name, error)


def get_default_nthreads() -> tuple[int, int]:
    """Return intra-op and inter-op thread counts, with zero for automatic sizing."""
    return (
        int(os.environ.get("DP_INTRA_OP_PARALLELISM_THREADS", "0")),
        int(os.environ.get("DP_INTER_OP_PARALLELISM_THREADS", "0")),
    )
