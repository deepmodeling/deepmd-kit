# SPDX-License-Identifier: LGPL-3.0-or-later
"""MPI LAMMPS sessions, partition checks and ID-ordered snapshots."""

from __future__ import (
    annotations,
)

from contextlib import (
    AbstractContextManager,
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np
from lammps import (
    lammps,
)
from mpi4py import (
    MPI,
)

from tests.integration.lammps.fixtures.launch import (
    kokkos_devices,
    kokkos_options,
)
from tests.integration.lammps.fixtures.pair import (
    centroid_virials,
    gather,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


class LammpsRuntime(AbstractContextManager):
    """Finalize Kokkos once after the last instance closes and before MPI exits."""

    def __init__(self, *, kokkos: bool, suffix: bool = False) -> None:
        self.devices = kokkos_devices(MPI.COMM_WORLD.size) if kokkos else None
        self.suffix = suffix
        self.library = None

    @contextmanager
    def open(self, *, newton: bool = False) -> Iterator[lammps]:
        options = ["-log", "none"]
        if self.devices is not None:
            assert self.devices > 0
            options += kokkos_options(self.devices, suffix=self.suffix, newton=newton)
        with lammps(cmdargs=options, comm=MPI.COMM_WORLD) as lmp:
            if self.devices is not None:
                self.library = lmp.lib
                assert lmp.extract_setting("kokkos_active") == 1
                assert lmp.extract_setting("kokkos_ngpus") == self.devices
            yield lmp

    def __exit__(self, *exc: object) -> None:
        if self.library is not None:
            self.library.lammps_kokkos_finalize()


def snapshot(
    lmp: lammps, *, spin: bool = False, virial: bool = True
) -> dict[str, np.ndarray]:
    """Gather finite global and atomic outputs in atom ID order."""
    ids = np.array(lmp.gather_atoms("id", 0, 1))
    np.testing.assert_array_equal(ids, np.arange(1, lmp.get_natoms() + 1))
    fields = {
        "pe": np.asarray(lmp.get_thermo("pe")),
        "forces": np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3),
    }
    if virial:
        fields["virials"] = centroid_virials(lmp, "c_virial")
    if spin:
        fields["force_mag"] = gather(lmp, "c_fmprop", 3)
    for name, values in fields.items():
        assert np.isfinite(values).all(), name
    return fields


def check_partition(lmp: lammps, expected: str | None) -> None:
    """Distinguish empty domains from ranks holding ghosts or only NULL centers."""
    comm = MPI.COMM_WORLD
    if expected is None or comm.size == 1:
        return
    local = lmp.extract_setting("nlocal")
    ghosts = lmp.extract_setting("nghost")
    types = lmp.numpy.extract_atom("type")[:local]
    counts = comm.allgather((local, ghosts, np.count_nonzero(types != 3)))
    if expected == "balanced":
        assert all(n > 0 for n, _, _ in counts), counts
    elif expected == "unowned":
        assert any(n == 0 for n, _, _ in counts), counts
    elif expected == "excluded":
        assert any(n > 0 and active == 0 for n, _, active in counts), counts
    else:
        assert any(
            n == 0 and (g > 0) == (expected == "ghosts") for n, g, _ in counts
        ), counts
