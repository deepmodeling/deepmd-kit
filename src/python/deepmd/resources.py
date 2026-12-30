# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resources shared by the installed package and source builds."""

from pathlib import (
    Path,
)


def resource(name: str) -> Path:
    """Find a packaged resource or its source in an editable checkout."""
    package = Path(__file__).resolve().parent
    bundled = package / name
    if bundled.exists():
        return bundled.resolve()
    checkout = package.parents[2]
    source = checkout / name.removeprefix("_")
    if (checkout / "pyproject.toml").is_file() and source.exists():
        return source.resolve()
    raise ValueError(
        f"Bundled {name.lstrip('_')} are missing. Please reinstall the package."
    )
