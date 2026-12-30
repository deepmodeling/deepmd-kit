# SPDX-License-Identifier: LGPL-3.0-or-later
"""Process thread settings for execution and training reports."""

import logging
import os

log = logging.getLogger(__name__)


def set_default_nthreads() -> None:
    """Set internal number of threads to default=automatic selection.

    Notes
    -----
    `DP_INTRA_OP_PARALLELISM_THREADS` and `DP_INTER_OP_PARALLELISM_THREADS`
    control configuration of multithreading.
    """
    if any(
        key not in os.environ
        for key in (
            "OMP_NUM_THREADS",
            "DP_INTRA_OP_PARALLELISM_THREADS",
            "DP_INTER_OP_PARALLELISM_THREADS",
        )
    ):
        log.warning(
            "To get the best performance, it is recommended to adjust "
            "the number of threads by setting the environment variables "
            "OMP_NUM_THREADS, DP_INTRA_OP_PARALLELISM_THREADS, and "
            "DP_INTER_OP_PARALLELISM_THREADS. See "
            "https://deepmd.rtfd.io/parallelism/ for more information."
        )
    os.environ.setdefault("DP_INTRA_OP_PARALLELISM_THREADS", "0")
    os.environ.setdefault("DP_INTER_OP_PARALLELISM_THREADS", "0")


def get_default_nthreads() -> tuple[int, int]:
    """Return intra-op and inter-op thread counts, with zero for automatic sizing."""
    return (
        int(os.environ.get("DP_INTRA_OP_PARALLELISM_THREADS", "0")),
        int(os.environ.get("DP_INTER_OP_PARALLELISM_THREADS", "0")),
    )
