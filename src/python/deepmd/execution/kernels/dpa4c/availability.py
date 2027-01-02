# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device registrations for the compressed DPA4C graph and its readout."""

from deepmd.execution.kernels.matching.registration import (
    operator_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

GRAPH_OPERATORS = ("dpa4c_graph_compress", "dpa4c_graph_compress_backward")


def op_available(spin: bool = False) -> bool:
    """Return whether the backend device carries the DPA4C compressed operator.

    The CPU operator supports spin-free descriptors only.

    Parameters
    ----------
    spin
        Whether the caller needs the native-spin variant.

    Returns
    -------
    bool
        Whether the operator is registered for the backend device.
    """
    if spin and not is_nvidia(backend_device_type()):
        return False
    return all(operator_available(name) for name in GRAPH_OPERATORS)


def ef_op_available(spin: bool = False) -> bool:
    """Return whether the descriptor, fitting, and force operators are present.

    Parameters
    ----------
    spin
        Whether the caller needs the native-spin variant.

    Returns
    -------
    bool
        Whether every operator of the fused energy-force route is registered.
    """
    return (
        op_available(spin)
        and operator_available("graph_fitting_energy_gradient")
        and operator_available("edge_force_virial")
        and operator_available("frame_scalar_sum")
    )
