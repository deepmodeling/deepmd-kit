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


@dataclass(frozen=True)
class AmpSchedule:
    """Training precision and the fraction of steps that use it."""

    mode: str | None = None
    ratio: Fraction = Fraction(1)

    @classmethod
    def parse(cls, spec: str | None, *, backend: str | None = None) -> AmpSchedule:
        """Validate an optional precision and fractional cutoff before training."""
        if spec is None:
            return cls()
        if backend not in (None, "pt_expt"):
            raise ValueError(
                f"training.enable_amp is not supported by the {backend} backend. "
                "Use dp --pt-expt train or omit this option."
            )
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
