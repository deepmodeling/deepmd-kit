# SPDX-License-Identifier: LGPL-3.0-or-later
"""Registry of built-in pretrained model sources."""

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


def pretrained_name(model_file: str) -> str | None:
    """Match a complete built-in name case-insensitively, leaving paths alone."""
    alias = model_file.lower()
    return next((name for name in MODEL_REGISTRY if name.lower() == alias), None)


def resolve_model_source(model_file: str) -> str:
    """Return the verified local path for a built-in name or the supplied path."""
    name = pretrained_name(model_file)
    if name is None:
        return model_file

    from deepmd.pretrained.download import (
        download_model,
    )

    return str(download_model(name))
