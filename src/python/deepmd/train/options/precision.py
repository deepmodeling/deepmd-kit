# SPDX-License-Identifier: LGPL-3.0-or-later
"""Mixed-precision training schedules on the resolved global step axis."""

from __future__ import (
    annotations,
)

import re
from dataclasses import (
    dataclass,
)
from fractions import (
    Fraction,
)

from dargs import (
    Argument,
)


@dataclass(frozen=True)
class AmpSchedule:
    """Training precision and the fraction of steps that use it."""

    mode: str | None = None
    ratio: Fraction = Fraction(1)

    @classmethod
    def parse(cls, spec: str | None) -> AmpSchedule:
        """Validate an optional precision and fractional cutoff before training."""
        if spec is None:
            return cls()
        match = (
            re.fullmatch(
                r"(bf16|fp16)(?::([0-9]+(?:\.[0-9]*)?|\.[0-9]+))?", spec.lower()
            )
            if isinstance(spec, str)
            else None
        )
        if match is None:
            raise ValueError(
                f"training.enable_amp expects 'bf16' or 'fp16' with an optional "
                f"ratio in [0, 1] (e.g. 'bf16:0.9'), got {spec!r}"
            )
        mode, fraction = match.groups()
        # Exact decimal ratios keep integral boundaries such as 0.57 * 10000.
        ratio = Fraction(fraction) if fraction is not None else Fraction(1)
        if not 0 <= ratio <= 1:
            raise ValueError(
                f"training.enable_amp ratio must be in [0, 1], got {fraction}"
            )
        return cls(mode, ratio)

    def cutoff_step(self, num_steps: int) -> int:
        """Return the first zero-based step outside mixed precision."""
        return 0 if self.mode is None else int(num_steps * self.ratio)


def _check_enable_amp(spec: str | None) -> bool:
    if spec is not None:
        AmpSchedule.parse(spec)
    return True


def amp_argument() -> Argument:
    """Declare the training autocast schedule."""
    return Argument(
        "enable_amp",
        [str, None],
        optional=True,
        default=None,
        extra_check=_check_enable_amp,
        doc="Use ``bf16`` or ``fp16`` for mixed-precision training on CUDA. "
        "Omit this field or set it to null to disable training autocast. "
        "DPA4 applies autocast to interaction blocks and spin-free DPA4C "
        "to edge features. Native-spin DPA4C and Hessian supervision "
        "use full precision. Append a fraction in [0, 1] (default 1) to "
        "specify how much of the run uses mixed precision. For example, "
        "``bf16:0.9`` uses BF16 for the first 90% of steps and disables AMP "
        "and TF32 for the rest. Restarts count completed steps.",
    )
