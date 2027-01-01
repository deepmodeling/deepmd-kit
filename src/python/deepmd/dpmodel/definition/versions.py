# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compatibility checks for versioned component records."""


def check_version_compatibility(
    current_version: int,
    maximum_supported_version: int,
    minimal_supported_version: int = 1,
) -> None:
    """Reject component records outside the reader's inclusive version range."""
    if not minimal_supported_version <= current_version <= maximum_supported_version:
        raise ValueError(
            f"Current version {current_version} is not compatible with supported versions "
            f"[{minimal_supported_version}, {maximum_supported_version}]."
        )
