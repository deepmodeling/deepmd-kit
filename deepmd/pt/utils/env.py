# SPDX-License-Identifier: LGPL-3.0-or-later
"""Public PyTorch environment shared with the export backend."""

import sys

from deepmd.pt_expt.runtime import (
    env,
)

sys.modules[__name__] = env
