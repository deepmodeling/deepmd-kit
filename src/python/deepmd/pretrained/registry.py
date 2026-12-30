# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verified sources for named pretrained models."""

from typing import (
    TypedDict,
)


class ModelSource(TypedDict):
    """A verified checkpoint release with a distinct cache filename."""

    filename: str
    sha256: str
    urls: list[str]


MODEL_REGISTRY: dict[str, ModelSource] = {}


def available_model_names() -> list[str]:
    """Return available model names from built-in registry."""
    return sorted(MODEL_REGISTRY)
