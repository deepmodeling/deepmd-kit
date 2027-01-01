# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge constraints, electrostatic defaults and analytical pair interactions."""

SUPPORTED_INNER_MODES = ("ZBL", "NLH")

CHARGE_TARGET_SOURCES = ("neutral", "charge_spin", "fparam")
"""Sources of the total charge a constrained channel sums to."""

CHARGE_NET_NEURON = (64, 64)
"""Default hidden widths of the charge network."""

PME_ORDER = 8
"""Default order of the B-splines that spread the charges to the mesh."""
