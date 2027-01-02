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


def perturb_weights(
    model: torch.nn.Module, *, seed: int = 11, scale: float = 0.3
) -> None:
    """Move the weights off their initialization so outputs depend on geometry."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point():
                noise = torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                    device="cpu",
                )
                parameter.add_(scale * noise.to(parameter.device))


@torch.no_grad()
def perturb_parameters(model: torch.nn.Module, seed: int) -> None:
    """Give every projection a nonzero response at the model's working precision."""
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(
        seed
    )
    for parameter in model.parameters():
        parameter.add_(
            0.05
            * torch.randn(
                parameter.shape,
                generator=generator,
                dtype=parameter.dtype,
                device=parameter.device,
            )
        )
