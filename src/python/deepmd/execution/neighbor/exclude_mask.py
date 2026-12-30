# SPDX-License-Identifier: LGPL-3.0-or-later
"""Device-resident exclusion tables for local models."""

from deepmd.dpmodel.neighbor.exclusions import AtomExcludeMask as AtomExcludeMaskDP
from deepmd.dpmodel.neighbor.exclusions import PairExcludeMask as PairExcludeMaskDP
from deepmd.execution.bindings.module import (
    Module,
)


class AtomExcludeMask(Module, AtomExcludeMaskDP):
    """Mask atoms by indexing the persistent type table."""


class PairExcludeMask(Module, PairExcludeMaskDP):
    """Use one symmetric table for neighbor rows and graph edges."""
