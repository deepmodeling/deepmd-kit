# SPDX-License-Identifier: LGPL-3.0-or-later
"""Share one Kokkos runtime across a sequence of MPI LAMMPS instances."""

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

from lammps import (
    lammps,
)
from mpi4py import (
    MPI,
)

from ..launch import (
    kokkos_options,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )


class LammpsRuntime(AbstractContextManager):
    """Finalize Kokkos once after the last instance closes and before MPI exits."""

    def __init__(self, devices: int | None, *, suffix: bool = False) -> None:
        self.devices = devices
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
