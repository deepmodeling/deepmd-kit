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
    resource_name = name.removeprefix("_")
    source = checkout / resource_name
    if (checkout / "pyproject.toml").is_file() and source.exists():
        return source.resolve()
    raise ValueError(
        f"Could not find {resource_name} in the package or source tree. "
        "Check the installation or source checkout."
    )
