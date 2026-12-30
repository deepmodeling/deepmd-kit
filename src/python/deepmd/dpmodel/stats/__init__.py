# SPDX-License-Identifier: LGPL-3.0-or-later
"""Statistics shared by model components."""

import json
from hashlib import (
    sha1,
)
from typing import (
    Any,
)

DEFAULT_STAT_PROTECT = 1e-2


def get_hash(settings: dict[str, Any]) -> str:
    """Return the persistent statistics directory key for the given settings."""
    return sha1(json.dumps(settings).encode("utf-8")).hexdigest()
