# SPDX-License-Identifier: LGPL-3.0-or-later
"""Seeded samples for residual projections in Torch model fixtures."""

import torch


def resample_zero_parameters(
    module: torch.nn.Module,
    *,
    seed: int,
    scale: float,
    sample_dtype: torch.dtype | None = None,
    scale_after_cast: bool = False,
) -> None:
    """Redraw only all-zero parameters, leaving persistent buffers unchanged."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            if not parameter.numel() or parameter.count_nonzero():
                continue
            values = torch.randn(
                parameter.shape,
                generator=generator,
                dtype=sample_dtype or parameter.dtype,
                device="cpu",
            )
            if scale_after_cast:
                values = values.to(parameter)
            parameter.copy_(values * scale)
