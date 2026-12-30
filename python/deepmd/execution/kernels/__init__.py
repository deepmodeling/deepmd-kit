# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor operators for graph evaluation, training and deployment.

Native schemas load once before the corresponding modules bind tracing and
autograd rules. Python kernels live beside the algorithms they implement.
Device selection uses the execution target, including during a host trace.
"""

import deepmd.execution.runtime.cxx_op  # noqa: F401
