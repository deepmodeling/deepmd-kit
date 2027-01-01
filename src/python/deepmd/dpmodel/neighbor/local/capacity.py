# SPDX-License-Identifier: LGPL-3.0-or-later
"""Automatic neighbor capacity specifications."""

import math


def parse_auto_sel_ratio(sel: str) -> float:
    """Read the multiplier of an automatic selection specification."""
    message = (
        "Expected 'auto' or 'auto:<factor>' with a positive finite factor, "
        f"got {sel!r}."
    )
    parts = sel.split(":") if isinstance(sel, str) else []
    if not parts or parts[0] != "auto" or len(parts) > 2:
        raise RuntimeError(message)
    if len(parts) == 1:
        return 1.1
    try:
        ratio = float(parts[1])
    except ValueError:
        raise ValueError(message) from None
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(message)
    return ratio
