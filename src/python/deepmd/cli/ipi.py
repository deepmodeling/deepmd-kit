# SPDX-License-Identifier: LGPL-3.0-or-later
"""Use dp_ipi inside the Python package."""

import os
import sys
from typing import (
    NoReturn,
)

from deepmd.integrations.runtime import (
    get_op_dir,
)


def dp_ipi() -> NoReturn:
    """Run the installed i-PI driver in this process."""
    executable = os.path.join(get_op_dir(), "dp_ipi")
    os.execv(executable, [executable, *sys.argv[1:]])
