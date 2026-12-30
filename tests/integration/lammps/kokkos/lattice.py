# SPDX-License-Identifier: LGPL-3.0-or-later
"""Canonical lattice for MPI migration and halo exchange tests."""

from pathlib import (
    Path,
)

import numpy as np

from ....cases.deployment.expected import (
    read_expected_ref,
)
from ..systems import (
    write_lmp_data,
)


def write_migrating_lattice(
    path: Path, reference: Path, *, vacuum: float = 0.0, virtual: bool = False
) -> None:
    """Move atom 10 across the x-domain boundary at step two."""
    system = read_expected_ref(reference)["system"]
    lx, ly, lz = np.diag(system["box"].reshape(3, 3))
    box = [0, lx + vacuum, 0, ly, 0, lz, 0, 0, 0]
    coord = system["coord"].reshape(-1, 3)
    coord[9, 0] = lx / 2 - 0.1
    types = system["atype"].astype(int) + 1
    if virtual:
        # Interleave omitted owners and ghost images. Atom 10 remains real.
        types[::5] = 3
    spin = system["spin"].reshape(-1, 3) if "spin" in system else None
    write_lmp_data(box, coord, types, path, spin=spin, migrating_atom=10)
