# SPDX-License-Identifier: LGPL-3.0-or-later

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)


class OptionalDependencyError(ModuleNotFoundError):
    """A requested operation needs an uninstalled application extra."""


@contextmanager
def require_dependency(module: str, operation: str) -> Iterator[None]:
    """Identify an absent top-level package without masking broken installations."""
    try:
        yield
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        extra = {"openpyxl": "xlsx", "sklearn": "dpa-adapt", "rdkit": "rdkit"}[module]
        raise OptionalDependencyError(
            f"Missing {module}. Install 'deepmd-kit[{extra}]' to {operation}.",
            name=module,
        ) from exc


class DPADataError(Exception):
    """Raised when data loading or format detection fails."""


class DPAConditionError(Exception):
    """Raised when measured frame conditions are missing or invalid."""
