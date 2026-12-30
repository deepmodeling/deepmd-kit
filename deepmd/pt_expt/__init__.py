# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch backend for exportable models."""


def _load_plugins() -> None:
    """Load plugins before training input validation or the first registry lookup.

    Python serializes imports and allows a plugin to query the registry
    during its own initialization without loading the entry points again.
    """
    from deepmd.pt_expt import registration as _plugins  # noqa: F401
