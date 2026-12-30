# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared documentation conventions for input arguments."""

from collections.abc import (
    Iterable,
)
from dataclasses import (
    dataclass,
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

ACTIVATION_FN_DICT = dict.fromkeys(VALID_ACTIVATION)
PRECISION_DICT = dict.fromkeys(VALID_PRECISION)


@dataclass(frozen=True)
class BackendDocumentation:
    """Display settings for one backend in generated argument documentation."""

    display_name: str
    visible: bool = True


# Keys deliberately match the backend package directories. To document a new
# backend, add it here and use the same key in ``supported_backends`` calls.
# ``visible`` is source configuration evaluated while this module is imported;
# changing the registry at runtime cannot update labels already attached to
# arguments. To retire a backend, set ``visible`` to ``False`` in this mapping
# and regenerate the documentation from a fresh process.
#
# Support means that a user can configure the documented feature on the named
# backend. Descriptor variants generally follow backend registration, while
# fitting, loss, and training options can be narrower when a backend registers
# a component for inference but cannot train or otherwise consume that option.
BACKEND_DOCUMENTATION: dict[str, BackendDocumentation] = {
    "tf": BackendDocumentation("TensorFlow"),
    "pt": BackendDocumentation("PyTorch"),
    "jax": BackendDocumentation("JAX"),
    "pd": BackendDocumentation("PaddlePaddle"),
    "pt_expt": BackendDocumentation("PyTorch Exportable"),
    "tf2": BackendDocumentation("TensorFlow 2"),
}


def supported_backends(*backends: str) -> str:
    """Build the standard support label for visible backend directory keys.

    The registry order defines the stable display order, independently of the
    order or duplication of keys supplied by callers.
    """
    unknown_backends = set(backends).difference(BACKEND_DOCUMENTATION)
    if unknown_backends:
        unknown = ", ".join(sorted(unknown_backends))
        raise ValueError(f"Unknown backend documentation key(s): {unknown}")
    selected_backends = set(backends)
    display_names = [
        backend.display_name
        for key, backend in BACKEND_DOCUMENTATION.items()
        if key in selected_backends and backend.visible
    ]
    if not display_names:
        return ""
    return f"(Supported Backend: {', '.join(display_names)}) "


def list_to_doc(xx: Iterable[Any]) -> str:
    return ", ".join(f'"{item}"' for item in xx) + "."


def make_link(content: str, ref_key: str) -> str:
    return (
        f"`{content} <{ref_key}_>`_"
        if not dargs.RAW_ANCHOR
        else f"`{content} <#{ref_key}>`_"
    )
