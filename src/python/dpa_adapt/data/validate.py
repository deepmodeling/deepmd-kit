# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate frame alignment, periodic cells and the magnitude of physical labels."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Literal,
    NamedTuple,
)

import numpy as np

from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.loader import (
    BOX_DET_TOLERANCE,
    _get_source,
    _set_nframes,
    cell_volumes,
)
from dpa_adapt.data.type_map import (
    system_types,
)

if TYPE_CHECKING:
    import dpdata

# Magnitude sanity thresholds — values past these are almost never real.
_ENERGY_MAX_EV_PER_ATOM = 1000.0
_FORCE_MAX_EV_PER_ANGSTROM = 100.0


class Issue(NamedTuple):
    """A single data-quality finding from check_data()."""

    severity: Literal["warning", "error"]
    system: str  # source path or system[i] for the input at index i
    set_dir: str  # set directory of the first affected frame when available
    file: str  # data key the issue concerns, e.g. "energies"
    description: str  # human-readable explanation


def _frame_set(system: dpdata.System, frame: int) -> str:
    """Locate an invalid frame in a file-backed system."""
    source = _get_source(system)
    if source:
        for path in sorted(Path(source).glob("set.*")):
            frame -= _set_nframes(path) or 0
            if frame < 0:
                return path.name
    return ""


def _check_system(
    system: dpdata.System,
    identifier: str,
    box_det_tol: float,
) -> list[Issue]:
    """Run all content checks on a single dpdata system."""
    issues: list[Issue] = []

    def report(severity: Literal["error", "warning"], key: str, message: str) -> None:
        issues.append(Issue(severity, identifier, "", key, message))

    data = system.data
    nframes = len(system)
    fields = {}
    for key in ("coords", "energies", "forces", "virials", "cells"):
        if data.get(key) is None:
            continue
        values = np.asarray(data[key])
        if len(values) != nframes:
            report(
                "error",
                key,
                f"{key} has {len(values)} frame(s) but coords has "
                f"{nframes} and frame counts must align.",
            )
            continue
        invalid = ~np.isfinite(values)
        if invalid.any():
            first = int(invalid.reshape(nframes, -1).any(axis=1).argmax())
            folder = _frame_set(system, first)
            message = f"{key} contains non-finite values (NaN or Inf) starting at frame {first}."
            issues.append(Issue("error", identifier, folder, key, message))
            continue
        fields[key] = values

    if "cells" in fields and not data.get("nopbc"):
        cells = fields["cells"]
        if cells.shape[1:] not in ((9,), (3, 3)):
            raise DPADataError(
                f"Unexpected cells shape {cells.shape!r}. "
                "Expected (n_frames, 9) or (n_frames, 3, 3)."
            )
        volumes = cell_volumes(cells)
        for frame in np.flatnonzero(volumes < box_det_tol):
            report(
                "error",
                "cells",
                f"cells: frame {frame} has |det| = {volumes[frame]:.2e} "
                f"(< tol {box_det_tol:.0e}), likely degenerate box.",
            )

    # Mixed systems store real species per frame and pad virtual sites with -1.
    try:
        species = system_types(system)
    except ValueError as exc:
        report("error", "atom_types", str(exc))
        return issues
    counts = np.count_nonzero(species >= 0, axis=-1)
    if species.ndim == 1:
        counts = np.full(nframes, counts, dtype=np.intp)
    for frame in np.flatnonzero(counts == 0):
        report("error", "atom_types", f"Frame {frame} has no real atoms.")
    if "energies" in fields:
        energy = np.abs(fields["energies"].reshape(nframes))
        suspicious = (counts > 0) & (energy > counts * _ENERGY_MAX_EV_PER_ATOM)
        for frame in np.flatnonzero(suspicious):
            report(
                "warning",
                "energies",
                f"energies: frame {frame} has |E/atom| = "
                f"{energy[frame] / counts[frame]:.1f} eV/atom "
                f"(> {_ENERGY_MAX_EV_PER_ATOM:.0f}), suspicious magnitude.",
            )

    if "forces" in fields:
        forces = np.abs(fields["forces"])
        maxima = forces.max(axis=tuple(range(1, forces.ndim)), initial=0)
        for frame in np.flatnonzero(maxima > _FORCE_MAX_EV_PER_ANGSTROM):
            report(
                "warning",
                "forces",
                f"forces: frame {frame} has a force component of "
                f"{maxima[frame]:.1f} eV/Ang "
                f"(> {_FORCE_MAX_EV_PER_ANGSTROM:.0f}), suspicious magnitude.",
            )
    return issues


def check_data(
    data: dpdata.System | list[dpdata.System],
    strict: bool = False,
    box_det_tol: float = BOX_DET_TOLERANCE,
) -> list[Issue]:
    """
    Content-level sanity check of one or more dpdata systems.

    Checks for NaN/Inf, degenerate (zero-volume) cells, misaligned frame
    counts, and coarse magnitude bounds.

    Parameters
    ----------
    data : dpdata.System | list[dpdata.System]
        Systems to check.
    strict : bool
        If True, raise ``DPADataError`` on the first issue.
    box_det_tol : float
        A cell matrix with ``|det|`` below this is reported as degenerate.

    Returns
    -------
    list[Issue]
    """
    import dpdata

    if isinstance(data, (dpdata.System, dpdata.LabeledSystem)):
        systems = [data]
    elif isinstance(data, (list, tuple)):
        systems = list(data)
    else:
        raise TypeError(
            f"check_data expects dpdata.System or list, got {type(data).__name__}"
        )

    issues: list[Issue] = []

    for i, system in enumerate(systems):
        source = _get_source(system)
        identifier = source if source else f"system[{i}]"
        for issue in _check_system(system, identifier, box_det_tol):
            if strict:
                raise DPADataError(
                    f"check_data (strict): {issue.system}/{issue.set_dir}: {issue.description}"
                )
            issues.append(issue)

    return issues
