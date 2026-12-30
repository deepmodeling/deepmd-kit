# SPDX-License-Identifier: LGPL-3.0-or-later
"""Use dp_ipi inside the Python package."""

import os
import subprocess
import sys
from typing import (
    NoReturn,
)

from deepmd.integrations.lammps import (
    get_op_dir,
)


def dp_ipi() -> NoReturn:
    """Run the installed i-PI driver and forward its exit status."""
    suffix = ".exe" if os.name == "nt" else ""
    executable = os.path.join(get_op_dir(), "dp_ipi" + suffix)
    raise SystemExit(subprocess.call([executable, *sys.argv[1:]], close_fds=False))
