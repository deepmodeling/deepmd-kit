# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze utilities for the TensorFlow 2 backend."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

from deepmd.backend.suffix import (
    format_model_suffix,
)
from deepmd.config.branches import (
    select_model_branch,
)
from deepmd.tf2.utils.serialization import (
    deserialize_to_file,
    serialize_from_file,
)
from deepmd.utils.bibliography import (
    log_citations,
)
from deepmd.utils.citation import (
    model_citation_keys,
)


def freeze(
    *,
    checkpoint_folder: str,
    output: str,
    head: str | None = None,
    **kwargs: Any,
) -> None:
    """Freeze a TF2 training checkpoint into a TensorFlow SavedModel."""
    del kwargs
    output = format_model_suffix(
        output,
        preferred_backend="tf2",
        strict_prefer=True,
    )
    data = serialize_from_file(checkpoint_folder)
    data = select_model_branch(data, head=head or None)
    deserialize_to_file(output, data)
    log_citations(model_citation_keys(data["model"]))
