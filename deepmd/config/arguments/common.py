# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared documentation conventions for input arguments."""

from collections.abc import (
    Iterable,
)
from typing import (
    Any,
)

from dargs import (
    dargs,
)

from deepmd.common import (
    VALID_ACTIVATION,
    VALID_PRECISION,
)

ACTIVATION_FN_DICT = dict.fromkeys(sorted(VALID_ACTIVATION))
PRECISION_DICT = dict.fromkeys(sorted(VALID_PRECISION))


def list_to_doc(xx: Iterable[Any]) -> str:
    return ", ".join(f'"{item}"' for item in xx) + "."


def make_link(content: str, ref_key: str) -> str:
    return (
        f"`{content} <{ref_key}_>`_"
        if not dargs.RAW_ANCHOR
        else f"`{content} <#{ref_key}>`_"
    )
