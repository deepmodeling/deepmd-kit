# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run LAMMPS commands in an isolated interpreter using the installed binding."""

import os
import sys
from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)

from lammps import (
    lammps,
)


@contextmanager
def open_lammps() -> Iterator[lammps]:
    """Open a quiet host and load an explicitly selected plugin if provided."""
    with lammps(cmdargs=["-log", "none", "-screen", "none"]) as instance:
        if plugin := os.environ.get("DEEPMD_TEST_PLUGIN"):
            instance.command(f'plugin load "{plugin}"')
        yield instance


if __name__ == "__main__":
    with open_lammps() as lmp:
        for command in sys.argv[4:]:
            lmp.command(command)
        if sys.argv[1]:
            lmp.extract_compute(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
