# SPDX-License-Identifier: LGPL-3.0-or-later
"""A readout whose final operation requires its provider at runtime."""

import torch

from deepmd.dpmodel import (
    Component,
)

from .readout import (
    PairedReadout,
    fields,
)


@torch.library.custom_op("sample_model::double_value", mutates_args=())
def double_value(value: torch.Tensor) -> torch.Tensor:
    return value * 2


@double_value.register_fake
def double_value_fake(value: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(value)


class KernelReadout(PairedReadout):
    def calibrate_output(
        self,
        value: torch.Tensor,
        atype: torch.Tensor,
        bias: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        return double_value(super().calibrate_output(value, atype, bias, std))


declaration = Component("fitting", "paired_kernel", KernelReadout, fields)
