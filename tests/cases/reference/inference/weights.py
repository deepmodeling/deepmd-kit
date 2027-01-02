# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


def read_weights(source: Path) -> dict:
    """Decode the numeric arrays of a fixed reference fixture."""

    def decode_array(record: dict) -> dict | np.ndarray:
        if record.get("@class") != "np.ndarray":
            return record
        array = np.asarray(record["value"], dtype=record["dtype"])
        return array.reshape(record.get("shape", array.shape))

    return json.loads(source.read_bytes(), object_hook=decode_array)
