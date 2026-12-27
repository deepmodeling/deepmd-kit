# SPDX-License-Identifier: LGPL-3.0-or-later
"""Freeze utilities for the JAX backend."""

from deepmd.backend.suffix import (
    format_model_suffix,
)
from deepmd.config.branches import (
    select_model_branch,
)
from deepmd.jax.utils.serialization import (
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
    hessian: bool = False,
    head: str | None = None,
    **kwargs: object,
) -> None:
    """Freeze a JAX checkpoint into a serialized model file.

    Parameters
    ----------
    checkpoint_folder : str
        Location of either the checkpoint directory or a folder containing the
        stable ``checkpoint`` pointer.
    output : str
        Output model filename or prefix. The JAX model suffix is added when the
        filename has no supported backend suffix.
    hessian : bool, default=False
        Whether to include the Hessian in the frozen model outputs.
    head : str, optional
        Task head to export from a multi-task checkpoint. Required for
        multi-task inputs and omitted for a single-task checkpoint.
    **kwargs
        Other CLI arguments accepted for backend entry-point compatibility.
    """
    del kwargs

    output = format_model_suffix(
        output,
        preferred_backend="jax",
        strict_prefer=True,
    )
    data = serialize_from_file(checkpoint_folder, training=False)
    tasks = data["model_def_script"].get("model_dict")
    if tasks is None and head is not None:
        raise ValueError("A single-task checkpoint does not accept --task.")
    if tasks is not None and head not in tasks:
        raise ValueError(
            "A multi-task checkpoint requires a valid --task. "
            f"Available tasks are {list(tasks)}. Got {head!r}."
        )
    data = select_model_branch(data, head)
    deserialize_to_file(output, data, hessian=hessian)
    log_citations(model_citation_keys(data["model"]))
