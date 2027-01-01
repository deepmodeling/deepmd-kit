# SPDX-License-Identifier: LGPL-3.0-or-later


class DPADataError(Exception):
    """Raised when data loading or format detection fails."""


class DPAConditionError(Exception):
    """Raised when measured frame conditions are missing or invalid."""
