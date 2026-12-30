#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate ``deeppot_*_corrupt_with_comm.pt2`` fixtures.

Each archive declares a communication program but contains invalid bytes
in its nested ``forward_lower_with_comm.pt2``. The potential and virtual-spin
models can still run the ordinary program on one rank. Requests with
``nprocs > 1`` must reject the unavailable program, even on ranks without
local swaps. See ``tests/cpp/api_cc/graph/test_with_comm_load_failure.cc``.
"""

from ...paths import (
    model_dir,
)
from .gen_common import (
    rewrite_entries,
)

WITH_COMM_ENTRY = "model/data/deepmd/forward_lower_with_comm.pt2"
GARBAGE = b"NOT_A_VALID_AOTI_ARCHIVE_" * 32


def main() -> None:
    base_dir = model_dir(create=True)
    pairs = [
        ("deeppot_dpa3_mpi.pt2", "deeppot_dpa3_mpi_corrupt_with_comm.pt2"),
        (
            "deeppot_dpa3_spin_mpi.pt2",
            "deeppot_dpa3_spin_mpi_corrupt_with_comm.pt2",
        ),
    ]
    for src_name, dst_name in pairs:
        dst = base_dir / dst_name
        rewrite_entries(base_dir / src_name, dst, {WITH_COMM_ENTRY: lambda _: GARBAGE})
        print(f"Wrote {dst}")  # noqa: T201


if __name__ == "__main__":
    main()
