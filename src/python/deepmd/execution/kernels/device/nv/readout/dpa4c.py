# SPDX-License-Identifier: LGPL-3.0-or-later
"""NVIDIA DPA4C specialization queries and frame readout state."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.execution.kernels.dpa4c.availability import (
    op_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)

if TYPE_CHECKING:
    from deepmd.execution.kernels.matching.compact import (
        ModelParts,
    )
    from deepmd.execution.kernels.readout.fitting import (
        FittingArguments,
        FittingLayout,
    )


def all_shapes_available() -> bool:
    """Report whether the CUDA library includes extended DPA4C shapes.

    Build with ``-DDEEPMD_ENABLE_DPA4_ALL_SHAPES=ON`` to enable the full
    channel, degree and spin matrix.
    """
    if not is_nvidia(backend_device_type()) or not op_available():
        return False
    fn = getattr(torch.ops.deepmd, "dpa4c_all_shapes_available", None)
    return fn is not None and bool(fn())


def cuda_shape_available(
    descriptor: Any, *, device: torch.device | str | None = None
) -> bool:
    """Check the first block and any subsequent blocks in the installed library."""
    if not is_nvidia(backend_device_type() if device is None else device):
        return False
    compiled = getattr(torch.ops.deepmd, "dpa4c_shape_compiled", None)
    if compiled is None:
        return False
    spin = 0
    if descriptor.spin is not None:
        spin = {"orbit": 1, "exchange": 2}[descriptor.spin_mode]
    return bool(
        compiled(
            int(descriptor.channels),
            int(descriptor.lmax),
            descriptor.n_blocks > 1,
            spin,
        )
    )


def _projection(
    fitting: FittingArguments, bias: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Encode the weight count independently of the hidden layer count."""
    weights, biases, residuals, head, offset, bias, activation = fitting.canonical_head(
        bias
    )
    layout = torch.tensor(
        [activation, len(weights), *residuals], dtype=torch.int64, device="cpu"
    )
    return layout, *weights, *biases, head, offset, bias


def frame_readout(
    parts: ModelParts,
    fitting: FittingArguments,
    bias: torch.Tensor,
    charge: FittingLayout | None,
    *,
    prepack: bool,
) -> tuple[torch.Tensor, ...]:
    """Encode the energy, additional blocks and optional charge projection."""
    from deepmd.execution.kernels.readout.fitting import (
        node_tile,
    )
    from deepmd.execution.kernels.readout.long_range import (
        charge_constraint_arguments,
        interaction_parameters,
    )

    learned, pair = parts
    desc = learned.descriptor
    state = (
        torch.tensor([int(desc.lmax), node_tile()], dtype=torch.int64, device="cpu"),
        *_projection(fitting, bias),
        desc.compress_blocks,
        desc.compress_data.new_empty(0) if pair is None else pair.pair_table,
    )
    if charge is None:
        return state
    module = learned.long_range
    # The constraint supplies the same total charge for every frame.
    total, channel = charge_constraint_arguments(module, 1, desc.compress_data)
    kernel, coefficients, spacing, prefactor = interaction_parameters(module)
    return (
        *state,
        torch.tensor(
            [int(module.periodic), kernel, channel, module.pme_order],
            dtype=torch.int64,
            device="cpu",
        ),
        torch.tensor([prefactor, spacing], dtype=torch.float64, device="cpu"),
        total,
        coefficients,
        *_projection(charge.pack(prepack=prepack), module.charge_net.bias_atom_e[:, 0]),
    )
